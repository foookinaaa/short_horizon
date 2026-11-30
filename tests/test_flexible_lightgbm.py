from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'tools'),
               str(Path(__file__).resolve().parents[1]/'src/short_horizon')]
import flexible_lightgbm as module
from day_normalized_model import normalize_days


class FlexibleLightGBMTests(unittest.TestCase):
    def parameters(self, **extra):
        return dict(iterations=30, learning_rate=.1, depth=3, num_leaves=7,
                    min_data_in_leaf=10, l2_leaf_reg=1., feature_fraction=.8,
                    thread_count=1, **extra)

    def test_daily_targets_and_geometry_reach_estimator_without_validation_labels(self):
        X = np.arange(48, dtype=np.float32).reshape(24, 2)
        y = np.r_[np.arange(12)*1e-5, np.arange(12)*4e-5]
        from unittest.mock import Mock
        estimator = Mock()
        with patch('correlation_boosting.sample_training_days', return_value=(X, y, [12, 12])) as sample, \
             patch('lightgbm.LGBMRegressor', return_value=estimator) as constructor:
            fitted, rows = module.fit([], 2, self.parameters(quality_objective='huber',
                                                           normalize_training_days=True), 100, 7)
        sample.assert_called_once_with([], 2, 100, 7)
        np.testing.assert_allclose(estimator.fit.call_args.args[1], normalize_days(y, [12, 12]))
        self.assertEqual(constructor.call_args.kwargs['objective'], 'huber')
        self.assertEqual(constructor.call_args.kwargs['num_leaves'], 7)
        self.assertEqual(constructor.call_args.kwargs['colsample_bytree'], .8)
        self.assertEqual(rows, 24)
        self.assertEqual(fitted.center, y.mean())
        self.assertEqual(fitted.scale, y.std())

    def test_both_losses_learn_serializable_batch_independent_returns(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(600, 3)).astype(np.float32)
        y = (X[:, 0]*1e-4+rng.normal(size=600)*1e-5)
        for objective in ('regression', 'huber'):
            with patch('correlation_boosting.sample_training_days', return_value=(X, y, [100]*6)):
                model, _ = module.fit([], 6, self.parameters(quality_objective=objective), 600, 42)
            prediction = model.predict(X)
            self.assertGreater(np.corrcoef(y, prediction)[0, 1], .9)
            self.assertLess(np.std(prediction), .001)
            np.testing.assert_array_equal(model.predict(X[:20]), prediction[:20])
            np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(X), prediction)


if __name__ == '__main__':
    unittest.main()
