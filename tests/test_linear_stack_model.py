from pathlib import Path
import pickle
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from linear_stack_model import RidgeReturn, prefix_predictions


class LinearStackTests(unittest.TestCase):
    def test_internal_prefixes_purge_a_full_day_and_ignore_future_labels(self):
        sizes = [8]*24
        X = np.column_stack((np.arange(sum(sizes)), np.ones(sum(sizes)))).astype(np.float32)
        y = np.sin(X[:, 0]/10)*.0001
        fits = []
        class Prior:
            def __init__(self, names, threads):
                pass
            def fit(self, values, labels, days):
                self.end = int(values[-1, 0])
                self.value = float(labels.mean())
                fits.append((self.end, len(days)))
                return self
            def predict(self, values):
                self.assert_gap = int(values[0, 0]) > self.end+8
                if not self.assert_gap:
                    raise AssertionError('Missing purge day')
                return np.full(len(values), self.value)
        first, start, lineage = prefix_predictions(X, y, sizes, ['a', 'b'], prior_factory=Prior)
        first_block_stop = lineage[0]['prediction_stop_day_exclusive']*8
        changed = y.copy()
        changed[start:] = 1000.
        second, _, _ = prefix_predictions(X, changed, sizes, ['a', 'b'], prior_factory=Prior)
        np.testing.assert_array_equal(first[start:first_block_stop], second[start:first_block_stop])
        self.assertTrue(np.isnan(first[:start]).all())
        self.assertTrue(np.isfinite(first[start:]).all())
        self.assertTrue(all(r['prediction_start_day']-r['train_stop_day_exclusive'] == 1 for r in lineage))

    def test_ridge_is_frozen_serializable_and_does_not_modify_training_arrays(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(200, 3)).astype(np.float32)
        y = (.0001*X[:, 0]+.00002*X[:, 1]**2).astype(float)
        saved_X, saved_y = X.copy(), y.copy()
        model = RidgeReturn(['a', 'volatility_60s_bps', 'b'], threads=1).fit(X, y, [20]*10)
        np.testing.assert_array_equal(X, saved_X)
        np.testing.assert_array_equal(y, saved_y)
        prediction = model.predict(X)
        np.testing.assert_allclose(model.predict(X[:15]), prediction[:15], rtol=1e-10, atol=1e-13)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(X), prediction)
        self.assertTrue(np.isfinite(prediction).all())


if __name__ == '__main__':
    unittest.main()
