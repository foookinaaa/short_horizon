from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from lightgbm_hurdle import MoveHurdle


class MoveHurdleTests(unittest.TestCase):
    params = dict(iterations=10, learning_rate=.05, depth=3,
                  min_data_in_leaf=2, l2_leaf_reg=1., thread_count=1)

    def test_signed_conditional_mean_is_weighted_by_move_probability(self):
        X = np.arange(8).reshape(4, 2)
        y = np.array([0., -.01, 0., .02])
        classifier, regressor = Mock(), Mock()
        classifier.predict_proba.return_value = np.array([[.7, .3], [.2, .8]])
        regressor.predict.return_value = np.array([-.01, .02])
        with patch('lightgbm.LGBMClassifier', return_value=classifier), \
             patch('lightgbm.LGBMRegressor', return_value=regressor):
            model = MoveHurdle(self.params).fit(X, y)
        np.testing.assert_array_equal(classifier.fit.call_args.args[1], [0, 1, 0, 1])
        np.testing.assert_array_equal(regressor.fit.call_args.args[0], X[[1, 3]])
        np.testing.assert_array_equal(regressor.fit.call_args.args[1], y[[1, 3]])
        np.testing.assert_allclose(model.predict(X[:2]), [-.003, .016])

    def test_constant_and_zero_returns_do_not_require_conditional_trees(self):
        X = np.zeros((10, 2))
        for value in (0., -.01, .02):
            model = MoveHurdle(self.params).fit(X, np.full(10, value))
            self.assertIsNone(model.classifier)
            self.assertIsNone(model.regressor)
            np.testing.assert_allclose(model.predict(X[:3]), value)


if __name__ == '__main__':
    unittest.main()
