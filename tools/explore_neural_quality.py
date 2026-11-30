"""Isolated development experiments; never writes the main progress report."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

import research_quality_target as policy
from research_quality_target import TargetResearch, PRIORITY, HORIZONS, ROOT, core
from model_checkpoint import MODEL_FIELDS, report_checkpoint as checkpoint


def assemble_blend(main_root, row):
    """Reuse exactly matching native/NN fits; no validation values are read."""
    pure_report = Path(row['result_report'])
    pure = next(r for r in json.loads(pure_report.read_text())['experiments']
                if r['id'] == row['result_id'] and r['data_signature'] == row['data_signature'])
    if pure['variant'] != 'neural' or {d['fold'] for d in pure['daily_scores']} != {3}:
        return False
    native_report = Path(main_root)/'pilot_90/report.json'
    if not native_report.exists():
        return False
    matches = [r for r in json.loads(native_report.read_text())['experiments']
               if r['variant'] == 'rmse' and r['data_signature'] == pure['data_signature']
               and all(r[k] == pure[k] for k in MODEL_FIELDS if k != 'variant')]
    if not matches:
        return False
    native = matches[-1]
    native_path, pure_path = checkpoint(native_report, native), checkpoint(pure_report, pure)
    blend = dict(pure, variant='neural_blend')
    destination = checkpoint(pure_report, blend)
    if destination.exists():
        return True
    if not native_path.exists() or not pure_path.exists():
        return False
    with native_path.open('rb') as stream:
        tree, native_clip = pickle.load(stream)
    with pure_path.open('rb') as stream:
        neural, neural_clip = pickle.load(stream)
    np.testing.assert_array_equal(native_clip, neural_clip)
    native_estimator = getattr(tree, 'estimator', tree)
    if len(native_estimator.feature_names_) != neural.width or neural.width != len(pure['features']):
        raise ValueError('Cached base models differ in feature dimensions')
    from quality_models import BlendedModel
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix('.assembled.tmp')
    with pending.open('wb') as stream:
        pickle.dump((BlendedModel([tree, neural]), neural_clip), stream)
    pending.replace(destination)
    core.write_json(destination.with_suffix('.reuse.json'), dict(
        policy='identical features, data signature, parameters, seed, cap and clipping',
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (native_path, pure_path)},
        data_signature=pure['data_signature']))
    print('Reused exact native checkpoint for neural blend:', destination, flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instruments', nargs='+', default=PRIORITY)
    parser.add_argument('--horizons', nargs='+', default=HORIZONS)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    source = ROOT/'tools/neural_models.py'
    revision = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    research = TargetResearch(args.threads)
    main_root = research.root
    research.root = research.root/('neural_exploration_'+revision)
    research.root.mkdir(exist_ok=True)
    research.path = research.root/'progress.json'
    research.report = (json.loads(research.path.read_text()) if research.path.exists()
                       else dict(trials=[], selected={}, policy_revisions={},
                                 observation_cache=str(research.observations.cache)))
    (research.root/source.name).write_bytes(source.read_bytes())
    policy.STATUS = research.root/'status.json'
    for instrument in args.instruments:
        for horizon in args.horizons:
            for variant in ('neural', 'neural_blend'):
                specification = dict(name=f'{variant}_fast_2m_{revision}', features='fast',
                    variant=variant, cap=2_000_000, window=90, model_revision=revision)
                row = research.evaluate(instrument, horizon, specification)
                if variant == 'neural':
                    assemble_blend(main_root, row)


if __name__ == '__main__':
    main()
