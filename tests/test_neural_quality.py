from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import neural_models


class NeuralQualityTests(unittest.TestCase):
    def test_frozen_transform_predicts_independently_of_future_rows_and_serializes(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(128, 4)).astype(np.float32)
        original = X.copy()
        y = .0001*(X[:, 0]+.2*X[:, 1]**2)
        with patch.object(neural_models, 'EPOCHS', 2):
            model = neural_models.NeuralReturnModel(42, 1).fit(X, y)
        np.testing.assert_array_equal(X, original)
        prediction = model.predict(X)
        # Float32 BLAS kernels can round differently for different batch sizes.
        np.testing.assert_allclose(model.predict(X[:20]), prediction[:20], rtol=1e-5, atol=1e-11)
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(restored.predict(X), prediction)
        self.assertTrue(np.isfinite(prediction).all())

    def test_constant_target_is_preserved(self):
        X = np.ones((20, 3), np.float32)
        model = neural_models.NeuralReturnModel().fit(X, np.full(20, -.0001))
        np.testing.assert_array_equal(model.predict(X[:3]), -.0001)


if __name__ == '__main__':
    unittest.main()
