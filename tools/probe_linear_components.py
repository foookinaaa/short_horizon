"""Score frozen linear/stack components on the exact development pilot rows."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import polars as pl

from research_quality_target import TargetResearch, ORIGINAL_FOLDS, ROOT, core
from model_checkpoint import report_checkpoint
from quality_scoring import correlation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('progress', type=Path)
    args = parser.parse_args()
    row = json.loads(args.progress.read_text())['trials'][-1]
    report = Path(row['result_report'])
    result = next(r for r in json.loads(report.read_text())['experiments']
                  if r['id'] == row['result_id'] and r['data_signature'] == row['data_signature'])
    with report_checkpoint(report, result).open('rb') as stream:
        model, _ = pickle.load(stream)
    research = TargetResearch()
    instrument, horizon, names = row['instrument'], row['horizon'], row['actual_features']
    fold = ORIGINAL_FOLDS[-1]
    bounds = research.scoring_bounds(instrument, horizon, fold['valid'][0], 'pilot')
    rng = np.random.default_rng(42+fold['fold'])
    daily = []
    for day in fold['valid']:
        frame = research.frame(instrument, horizon, day, names)
        target = pl.read_parquet(ROOT/'data/targets'/instrument/f'{day}.parquet', columns=['ts', horizon])
        frame = frame.join(target, on='ts', how='inner', validate='1:1')
        index = np.flatnonzero(np.isfinite(frame[horizon].to_numpy()))
        if len(index) > 10_000:
            index = np.sort(rng.choice(index, 10_000, replace=False))
        X = np.nan_to_num(frame.select(names).to_numpy()[index], nan=0., posinf=0., neginf=0.)
        y = np.clip(frame[horizon].to_numpy()[index], *bounds)
        daily.append(dict(date=day, prior=correlation(model.prior.predict(X), y),
                          stack=correlation(model.predict(X), y)))
    summary = dict(prior=float(np.mean([r['prior'] for r in daily])),
                   stack=float(np.mean([r['stack'] for r in daily])),
                   recorded_stack=row['score'], daily=daily, diagnostic_only=True)
    core.write_json(args.progress.parent/'component_probe.json', summary)
    print({k:v for k,v in summary.items() if k != 'daily'}, flush=True)


if __name__ == '__main__':
    main()
