"""Publish independently scoreable components of an exactly keyed fitted blend.

This observer never writes scores. It only materializes the identical component
weights at their normal evaluator checkpoint addresses, avoiding duplicate fits.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np

from research_quality_target import ROOT, TargetResearch, core
from model_checkpoint import report_checkpoint
from quality_models import BlendedModel, ScaledModel
from neural_models import NeuralReturnModel


def materialize(root, cap=8_000_000, threads=8):
    revision = hashlib.sha256((ROOT/'tools/neural_models.py').read_bytes()).hexdigest()[:16]
    rows = json.loads((root/'progress.json').read_text())['trials']
    created, seen = 0, set()
    for row in rows:
        spec = row['specification']
        if (row.get('stage') != 'pilot' or spec.get('variant') != 'neural_blend'
                or spec.get('model_revision') != revision or spec.get('features') != 'fast'
                or spec.get('window') != 90 or spec.get('cap', cap) >= cap):
            continue
        params = dict(row['parameters'], thread_count=threads, random_seed=row['seed'])
        result = dict(instrument=row['instrument'], horizon=row['horizon'], features=row['actual_features'],
            variant='neural_blend', cap=cap, seed=row['seed'], confirmation=False, params=params,
            data_signature=row['data_signature'])
        neural_report = root/f'pilot_90_model_{revision}'/'report.json'
        source = report_checkpoint(neural_report, result)
        if source in seen or not source.exists():
            continue
        seen.add(source)
        destinations = [report_checkpoint(root/'pilot_90/report.json', dict(result, variant='rmse')),
                        report_checkpoint(neural_report, dict(result, variant='neural'))]
        if all(p.exists() for p in destinations):
            continue
        with source.open('rb') as stream:
            blend, clip = pickle.load(stream)
        if not isinstance(blend, BlendedModel) or len(blend.models) != 2:
            raise ValueError('Expected the declared equal-weight two-model blend')
        tree, neural = blend.models
        if isinstance(tree, ScaledModel) and tree.scale != 1.:
            raise ValueError('Native RMSE component must use original return units')
        native = tree.estimator if isinstance(tree, ScaledModel) else tree
        if (not isinstance(neural, NeuralReturnModel) or neural.seed != row['seed']
                or neural.threads != threads or neural.width != len(result['features'])
                or len(native.feature_names_) != neural.width
                or any(native.get_params().get(k) != v for k, v in params.items())):
            raise ValueError('Fitted components differ from their declared experiment key')
        native_model = tree if isinstance(tree, ScaledModel) else ScaledModel(tree, 1.)
        check = np.vstack((np.zeros(neural.width), np.ones(neural.width))).astype(np.float32)
        np.testing.assert_allclose(blend.predict(check),
            (native_model.predict(check)+neural.predict(check))/2, rtol=1e-12, atol=1e-13)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        for path, model, kind in zip(destinations, (native_model, neural), ('tree', 'neural')):
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(f'.component.{os.getpid()}.tmp')
            with pending.open('wb') as stream:
                pickle.dump((model, clip), stream)
            pending.replace(path)
            core.write_json(path.with_suffix('.component_reuse.json'), dict(
                component=kind, source=str(source), source_sha256=source_hash,
                experiment=result, neural_code_revision=revision, scores_written=False))
            created += 1
            print('Reused fitted blend component:', kind, row['instrument'], row['horizon'], path, flush=True)
    return created


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cap', type=int, default=8_000_000)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--watch-pid', type=int)
    args = parser.parse_args()
    root = TargetResearch().root
    for _ in range(7200 if args.watch_pid is not None else 1):
        materialize(root, args.cap, args.threads)
        if args.watch_pid is None:
            return
        # This only scopes the cache observer to the requested stage. The
        # owning agent separately checks live execution handles; no process
        # signal or cross-sandbox process inspection is needed here.
        status = json.loads((ROOT/'data/quality_target/driver_status.json').read_text())
        if status.get('state') != 'running_scale' or status.get('pid') != args.watch_pid:
            return
        time.sleep(5)


if __name__ == '__main__':
    main()
