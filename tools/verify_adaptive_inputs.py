"""Check cached adaptive inputs against raw inference with a two-day directory."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from research_quality_target import TargetResearch, ROOT, core, original_config, adaptive_stack, ADAPTIVE_HASH
from multitable_features import _start
import model_v1


def difference(a, b, names):
    a, b = a.sort('ts'), b.sort('ts')
    np.testing.assert_array_equal(a['ts'].to_numpy(), b['ts'].to_numpy())
    x, y = (np.nan_to_num(v.select(names).to_numpy().astype(float), nan=0., posinf=0., neginf=0.)
            for v in (a, b))
    return {name: dict(max_abs=float(np.max(np.abs(x[:, j]-y[:, j]))),
                       differing_rows=int(np.count_nonzero(x[:, j] != y[:, j])))
            for j, name in enumerate(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instrument', default='1000PEPEUSDT_PERP')
    parser.add_argument('--day', default='2026-06-14')
    args = parser.parse_args()
    research = TargetResearch()
    data = ROOT/'data'
    days, names = adaptive_stack.history_days(args.day), adaptive_stack.input_names(args.instrument)
    def raw(folder, date, selected):
        return adaptive_stack.raw_input_frame(folder, args.instrument, date, selected)
    def cached(date, selected):
        return research.observations.frame(args.instrument, 'y_500ms', date, selected)
    with tempfile.TemporaryDirectory(prefix='adaptive-two-day-') as tmp:
        limited = Path(tmp)
        for table in ('book', 'bbo', 'trades', 'stable'):
            for day in days:
                for path in (data/table).rglob(f'{day}.parquet'):
                    link = limited/path.relative_to(data)
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(path)
        (limited/'meta').mkdir(exist_ok=True)
        for path in (data/'meta').glob('*.parquet'):
            out = limited/'meta'/path.name
            if path.name == 'daily.parquet':
                pl.read_parquet(path).filter(pl.col('date').cast(pl.String).is_in(days)).write_parquet(out)
            else:
                out.symlink_to(path)
        assert not (limited/'targets').exists()
        checks = {}
        for date in days[-1:]:
            lower = _start(args.day)-43_200_000
            a, b, c = (cached(date, names).filter(pl.col('ts') >= lower),
                       raw(data, date, names).filter(pl.col('ts') >= lower),
                       raw(limited, date, names).filter(pl.col('ts') >= lower))
            checks[date] = dict(cached_vs_raw=difference(a, b, names), restricted_vs_full=difference(b, c, names))
            print(date, 'raw vs cached', {k:v for k,v in checks[date]['cached_vs_raw'].items() if v['differing_rows']}, flush=True)
            print(date, 'two-day vs full raw', {k:v for k,v in checks[date]['restricted_vs_full'].items() if v['differing_rows']}, flush=True)
        previous_check = difference(adaptive_stack.previous_inputs(data, args.instrument, days[0], names),
            adaptive_stack.previous_inputs(limited, args.instrument, days[0], names), names)
        direct = adaptive_stack.build(limited, args.instrument, args.day)
        stored = pl.read_parquet(research.adaptive(args.instrument, args.day))
        result = dict(instrument=args.instrument, day=args.day, revision=ADAPTIVE_HASH,
                      input_checks=checks, previous_inputs_difference=previous_check,
                      q4_difference=difference(stored, direct.with_columns(pl.exclude('ts').cast(pl.Float32)), adaptive_stack.NAMES))
        result['exact'] = not any(v['differing_rows'] for v in result['q4_difference'].values())
        path = research.root/f'adaptive_input_equivalence_{args.instrument}_{args.day}.json'
        core.write_json(path, result)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
