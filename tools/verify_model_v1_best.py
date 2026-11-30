"""Check frozen weights against saved predictions and a physical two-day view."""
import argparse
from contextlib import contextmanager
import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
import model_v1_best as best
from common import load_clip, grid_points
from quality_scoring import score_day


@contextmanager
def two_days(root, day):
    previous = str(dt.date.fromisoformat(day)-dt.timedelta(days=1))
    with tempfile.TemporaryDirectory(prefix='model-v1-two-days-') as tmp:
        view = Path(tmp)
        for table in ('book', 'bbo', 'trades', 'stable'):
            source = root/table
            if not source.exists():
                continue
            for date in (previous, day):
                paths = [source/f'{date}.parquet']+[p/f'{date}.parquet' for p in source.iterdir() if p.is_dir()]
                for path in paths:
                    if path.is_file():
                        target = view/path.relative_to(root)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.symlink_to(path.resolve())
        (view/'meta').mkdir()
        for path in (root/'meta').glob('*.parquet'):
            if path.name == 'target_clip.parquet':
                continue
            if path.name == 'daily.parquet':
                pl.read_parquet(path).filter(pl.col('date').is_in([previous, day])).write_parquet(view/'meta'/path.name)
            else:
                (view/'meta'/path.name).symlink_to(path.resolve())
        yield view


def cached_frame(instrument, horizon, day, names):
    q3 = [n for n in names if n.startswith('q3_')]
    q4 = [n for n in names if n.startswith('q4_')]
    primary = [n for n in names if n not in q3 and n not in q4]
    aliases = {n: n+'__'+horizon if n in ('imbalance_residual', 'imbalance_kalman') or
               horizon != 'y_500ms' and n.startswith(('q2_move_probability_', 'q2_imbalance_x_probability_'))
               else n for n in primary}
    path = ROOT/'data/quality_research/9b216862fccc/observations'/instrument/f'{day}.parquet'
    frame = pl.read_parquet(path, columns=['ts', *aliases.values()]).rename({v: k for k, v in aliases.items()})
    for selected, folder in [(q3, 'peer-9b216862fccc-853f487531131734'),
                             (q4, 'adaptive-9b216862fccc-e92c7de7098de9f6')]:
        if selected:
            table = pl.read_parquet(ROOT/'data/quality_target'/folder/instrument/f'{day}.parquet',
                                    columns=['ts', *selected])
            frame = frame.join(table, on='ts', how='left', validate='1:1')
    return frame.select('ts', *names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day', default='2026-07-15')
    parser.add_argument('--skip-benchmark', action='store_true')
    args = parser.parse_args()
    plan = json.loads((best.DEFAULT_BUNDLE/'finalization_plan.json').read_text())
    settings = best.manifest()
    report = dict(day=args.day, raw_scope='current and preceding day; targets and target_clip absent', cells={})
    with two_days(ROOT/'data', args.day) as view:
        assert not (view/'targets').exists() and not (view/'meta/target_clip.parquet').exists()
        for instrument in best.TARGET_INSTRUMENTS:
            captured = {}
            original = best.build_frame
            def capture(*a, **kw):
                frame = original(*a, **kw)
                captured[a[5]['horizon']] = frame
                return frame
            with patch.object(best, 'build_frame', side_effect=capture):
                grid, predictions = best.predict_day(view, instrument, args.day)
            for h in best.HORIZONS:
                key = instrument+'/'+h
                raw = captured[h]
                names = settings['models'][instrument][h]['config']['features']
                reference = cached_frame(instrument, h, args.day, names)
                np.testing.assert_array_equal(raw['ts'], reference['ts'])
                np.testing.assert_array_equal(raw.select(names).to_numpy(), reference.select(names).to_numpy())
                saved = pl.read_parquet(Path(plan['cells'][key]['saved_predictions'])/f'{args.day}.parquet')
                expected = np.zeros(len(grid))
                expected[np.searchsorted(grid, saved['ts'].to_numpy())] = saved['prediction'].to_numpy()
                error = float(np.max(np.abs(predictions[h]-expected)))
                np.testing.assert_allclose(predictions[h], expected, rtol=1e-9, atol=1e-12)
                report['cells'][key] = dict(features_exact=True, max_prediction_error=error, grid_rows=len(grid))
                print('RAW PARITY', key, error, flush=True)
    if not args.skip_benchmark:
        limits = load_clip(ROOT/'data')
        means = []
        for key, entry in plan['cells'].items():
            instrument, horizon = key.split('/')
            actual = []
            for row in entry['result']['daily_scores']:
                day = row['date']
                saved = pl.read_parquet(Path(entry['saved_predictions'])/f'{day}.parquet')
                targets = pl.read_parquet(ROOT/'data/targets'/instrument/f'{day}.parquet', columns=['ts', horizon])
                value = score_day(day, targets, horizon, saved['ts'].to_numpy(), saved['prediction'].to_numpy(),
                                  limits[instrument, horizon])['correlation']
                np.testing.assert_allclose(value, row['correlation'], rtol=0, atol=1e-12)
                actual.append(value)
            means.append(float(np.mean(actual)))
            report['cells'][key]['rescored_days'] = len(actual)
            report['cells'][key]['score'] = means[-1]
            print('RESCORED', key, means[-1], flush=True)
        report['rescored_mean'] = float(np.mean(means))
        np.testing.assert_allclose(report['rescored_mean'], settings['score'], rtol=0, atol=1e-12)
    output = best.DEFAULT_BUNDLE/'verification.json'
    output.write_text(json.dumps(report, indent=2)+'\n')
    print('Verified:', output, flush=True)


if __name__ == '__main__':
    main()
