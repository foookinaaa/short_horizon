from pathlib import Path
import hashlib
import json
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import neural_models
from reuse_neural_components import materialize
from model_checkpoint import report_checkpoint
from quality_models import BlendedModel


class NeuralComponentTests(unittest.TestCase):
    def test_frozen_components_preserve_the_blend_and_are_not_overwritten(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(64, 3)).astype(np.float32)
        y = .0001*X[:, 0]
        params = dict(iterations=2, depth=2, learning_rate=.1, loss_function='RMSE',
                      thread_count=1, random_seed=42, verbose=False, allow_writing_files=False)
        tree = CatBoostRegressor(**params).fit(X, y)
        with patch.object(neural_models, 'EPOCHS', 1):
            neural = neural_models.NeuralReturnModel(42, 1).fit(X, y)
        blend = BlendedModel([tree, neural])
        revision = hashlib.sha256((ROOT/'tools/neural_models.py').read_bytes()).hexdigest()[:16]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(stage='pilot', seed=42, instrument='BTCUSDT_PERP', horizon='y_500ms',
                actual_features=['a', 'b', 'c'], parameters=params, data_signature='signature',
                specification=dict(variant='neural_blend', model_revision=revision,
                                   features='fast', window=90, cap=2_000_000))
            (root/'progress.json').write_text(json.dumps(dict(trials=[row])))
            result = dict(instrument=row['instrument'], horizon=row['horizon'], features=row['actual_features'],
                params=params, variant='neural_blend', cap=8_000_000, seed=42,
                confirmation=False, data_signature='signature')
            report = root/f'pilot_90_model_{revision}'/'report.json'
            source = report_checkpoint(report, result)
            source.parent.mkdir(parents=True)
            with source.open('wb') as stream:
                pickle.dump((blend, (-.001, .001)), stream)
            self.assertEqual(materialize(root, threads=1), 2)
            native_path = report_checkpoint(root/'pilot_90/report.json', dict(result, variant='rmse'))
            neural_path = report_checkpoint(report, dict(result, variant='neural'))
            with native_path.open('rb') as stream:
                native, _ = pickle.load(stream)
            with neural_path.open('rb') as stream:
                restored, _ = pickle.load(stream)
            np.testing.assert_allclose((native.predict(X)+restored.predict(X))/2, blend.predict(X),
                                       rtol=1e-12, atol=1e-13)
            self.assertEqual(materialize(root, threads=1), 0)
            # A differently keyed thread/seed configuration cannot reuse it.
            self.assertEqual(materialize(root, threads=2), 0)


if __name__ == '__main__':
    unittest.main()
