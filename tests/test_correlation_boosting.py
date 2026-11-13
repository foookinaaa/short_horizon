from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
from correlation_boosting import daily_objective, fit_correlation_model, sample_training_days
from experiments import DayBatch


class CorrelationBoostingTests(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        y = np.array([-.5, .1, 1., 2., -.2, .3, -.7])
        for p in [np.array([.1, -.2, .4, 1., -.4, .5, .2]), np.zeros(7)]:
            for target in [y, np.ones(7)]:
                _, gradient, _ = daily_objective(p, target, [3, 4], variance_epsilon=.01)
                numerical = []
                for j in range(len(p)):
                    delta = np.zeros_like(p)
                    delta[j] = 1e-6
                    upper = daily_objective(p + delta, target, [3, 4], variance_epsilon=.01)[0]
                    lower = daily_objective(p - delta, target, [3, 4], variance_epsilon=.01)[0]
                    numerical.append((upper - lower) / 2e-6)
                np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-8)

    def test_days_have_equal_weight_despite_different_sizes(self):
        p, y = np.array([.2, .9, -.4]), np.array([1., .3, -.5])
        first = daily_objective(p, y, [3])
        second = daily_objective(p[::-1], y, [3])
        mixed = daily_objective(np.r_[np.tile(p, 4), p[::-1]],
                                np.r_[np.tile(y, 4), y], [12, 3])
        self.assertAlmostEqual(mixed[0], (first[0] + second[0]) / 2)
        np.testing.assert_allclose(mixed[1][:12].reshape(4, 3).sum(axis=0), first[1] / 2)

    def test_smoothed_correlation_is_stable_and_close_to_pearson(self):
        p = np.array([-1., .2, .8, .3])
        loss, gradient, stats = daily_objective(p, 3 * p + 2, [4], mse_weight=0.)
        self.assertLess(loss, 1e-7)
        self.assertAlmostEqual(stats['daily_corr'], 1.)
        loss, gradient, stats = daily_objective(np.zeros(4), p, [4])
        self.assertTrue(np.isfinite(gradient).all())
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(stats['daily_corr'], 0.)

    def test_sampling_is_reproducible_and_retains_day_boundaries(self):
        batches = [DayBatch(str(i), np.arange(30), np.arange(30)[:, None], np.arange(30))
                   for i in range(3)]
        first = sample_training_days(iter(batches), 3, 24, 42)
        second = sample_training_days(iter(batches), 3, 24, 42)
        self.assertEqual(first[2], [8, 8, 8])
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_training_descends_and_combines_trees_in_return_units(self):
        rng = np.random.default_rng(42)
        batches = []
        for i in range(3):
            X = rng.normal(size=(200, 3))
            y = (X[:, 0] * .3 + np.sin(X[:, 1]) + rng.normal(size=200) * .1) * 1e-4
            batches.append(DayBatch(str(i), np.arange(200), X, y))
        params = dict(iterations=12, learning_rate=.05, depth=3,
                      grow_policy='Depthwise', min_data_in_leaf=10, l2_leaf_reg=1.,
                      random_seed=42, thread_count=2, verbose=False, allow_writing_files=False)
        model, rows, history, status = fit_correlation_model(
            iter(batches), 3, params, warmup_trees=3, max_fit_rows=600)
        self.assertEqual(rows, 600)
        self.assertGreater(len(history), 1)
        self.assertTrue(np.all(np.diff([r['loss'] for r in history]) < 0))
        self.assertEqual(model.tree_count_, history[-1]['trees'])
        self.assertIn(status, ['tree_budget_reached', 'no_decreasing_step'])
        self.assertTrue(np.isfinite(model.predict(batches[0].X)).all())
        self.assertLess(np.std(model.predict(batches[0].X)), .001)

    def test_invalid_inputs_are_rejected(self):
        for sizes in [[1, 2], [2], []]:
            with self.assertRaises(ValueError):
                daily_objective(np.zeros(3), np.ones(3), sizes)
        with self.assertRaises(ValueError):
            daily_objective(np.array([np.nan, 1]), np.ones(2), [2])

    def test_no_decreasing_step_keeps_only_warmup(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(120, 2))
        batch = DayBatch('day', np.arange(120), X, X[:, 0] * 1e-4)
        params = dict(iterations=5, depth=2, learning_rate=.05, verbose=False,
                      thread_count=2, allow_writing_files=False)
        # Too small to change any floating-point prediction: every trial fails.
        model, _, history, status = fit_correlation_model(
            iter([batch]), 1, params, warmup_trees=2,
            step_size=1e-300, max_halvings=2)
        self.assertEqual(status, 'no_decreasing_step')
        self.assertEqual(model.tree_count_, 2)
        self.assertEqual(len(history), 1)


if __name__ == '__main__':
    unittest.main()
