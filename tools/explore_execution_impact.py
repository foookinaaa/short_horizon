"""Quarantined matched pilots for six independent walking-cost channels.

This namespace is deliberately outside automatic adoption until the feature
router is integrated. No claimed score is copied into the main report.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import polars as pl
import research_quality_target as policy
from prepare_execution_impact import CACHE, REVISION, prepare
import execution_impact_features as impact

EXPERIMENT_REVISION = hashlib.sha256(Path(__file__).read_bytes()+Path(impact.__file__).read_bytes()).hexdigest()[:16]


class ImpactResearch(policy.TargetResearch):
    def frame(self, instrument, horizon, day, names, allow_confirmation=False):
        impact_names = [n for n in names if n in impact.NAMES]
        primary = [n for n in names if n not in impact.NAMES]
        frame = super().frame(instrument, horizon, day, primary, allow_confirmation)
        if impact_names:
            prepare((instrument, day))
            table = pl.read_parquet(CACHE/instrument/f'{day}.parquet', columns=['ts', *impact_names])
            frame = frame.join(table, on='ts', how='left', validate='1:1')
        return frame.select('ts', *names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instruments', nargs='+', default=['BTCUSDT_PERP', '1000PEPEUSDT_PERP'])
    parser.add_argument('--horizons', nargs='+', default=['y_500ms'])
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if not set(args.instruments) <= set(policy.PRIORITY) or not set(args.horizons) <= set(policy.HORIZONS):
        parser.error('Select known instruments and horizons')
    research = ImpactResearch(args.threads)
    research.root = research.root/f'impact_exploration_{EXPERIMENT_REVISION}'
    research.root.mkdir(exist_ok=True)
    research.path = research.root/'progress.json'
    research.report = (json.loads(research.path.read_text()) if research.path.exists() else dict(
        trials=[], selected={}, policy_revisions={}, observation_cache=str(research.observations.cache)))
    policy.STATUS = research.root/'status.json'
    sources = research.root/'sources'
    sources.mkdir(exist_ok=True)
    for path in (Path(__file__), Path(impact.__file__)):
        destination = sources/(hashlib.sha256(path.read_bytes()).hexdigest()+'_'+path.name)
        if not destination.exists():
            destination.write_bytes(path.read_bytes())
    fold = policy.fold_window(policy.ORIGINAL_FOLDS[-1:], 180)[0]
    required_days = fold['train']+fold['valid']
    deadline = time.monotonic()+3600
    # Preparation runs separately. Wait until each asset is fully published,
    # so a pilot never races its preparer's temporary cache files.
    for instrument in args.instruments:
        while not all((CACHE/instrument/f'{day}.json').exists() and
                      (CACHE/instrument/f'{day}.parquet').exists() for day in required_days):
            if time.monotonic() > deadline:
                raise RuntimeError('Walking-cost observation preparation did not finish within one hour')
            print('Waiting for complete execution-impact cache:', instrument, flush=True)
            time.sleep(30)
        for horizon in args.horizons:
            names = policy.feature_set(instrument, horizon, 'combined')+list(impact.NAMES)
            spec = dict(name=f'execution_impact_combined_180d_{EXPERIMENT_REVISION}',
                features='combined', feature_names=names, variant='lightgbm', cap=2_000_000, window=180,
                feature_revision=policy.PEER_HASH, adaptive_revision=policy.ADAPTIVE_HASH,
                impact_revision=REVISION, model_revision=EXPERIMENT_REVISION,
                params=dict(iterations=1200, learning_rate=.035, depth=7,
                            min_data_in_leaf=400, l2_leaf_reg=5.))
            research.evaluate_pilot(instrument, horizon, spec)


if __name__ == '__main__':
    main()
