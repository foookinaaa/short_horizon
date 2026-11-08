from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
from experiments import (DayBatch, StreamingLinearRegression, estimate_clip, evaluate_model,
                         expanding_folds, fit_model, iter_batches,
                         target_stays_before)


class ExperimentTests(unittest.TestCase):
    def test_expanding_windows_are_chronological_and_disjoint(self):
        folds = expanding_folds("2025-09-15", "2026-07-14")
        self.assertEqual(len(folds), 3)
        seen_validation = set()
        for fold in folds:
            self.assertLess(fold["train"][-1], fold["valid"][0])
            self.assertFalse(seen_validation.intersection(fold["valid"]))
            seen_validation.update(fold["valid"])
            self.assertEqual(len(fold["valid"]), 30)
        self.assertEqual(folds[-1]["valid"][-1], "2026-07-14")

    def test_label_purge_depends_on_target(self):
        ts = np.array([89_990, 89_991, 97_990, 99_490])
        np.testing.assert_array_equal(target_stays_before(ts, "y_8s", 100_000), [True, True, False, False])
        np.testing.assert_array_equal(target_stays_before(ts, "y_500ms", 100_000), [True, True, True, False])

    def test_streamed_ols_matches_direct_fit(self):
        x = np.linspace(-1, 1, 1_000)
        X = np.column_stack((x, x**3, x**5))
        y = .01 + X @ np.array([.2, .3, -.1])
        batches = [DayBatch("day", np.arange(len(y))[s], X[s], y[s])
                   for s in [slice(0, 400), slice(400, None)]]
        model, n = fit_model(StreamingLinearRegression(), iter(batches), 2)
        expected = np.linalg.lstsq(np.column_stack((np.ones(len(y)), X)), y, rcond=None)[0]
        self.assertEqual(n, len(y))
        np.testing.assert_allclose(np.r_[model.intercept_, model.coef_], expected, atol=1e-11)

    def test_generic_estimator_training_is_bounded_and_reproducible(self):
        class Recorder:
            def fit(self, X, y):
                self.X, self.y = X, y
        batches = [DayBatch(str(i), np.arange(100), np.arange(100).reshape(-1, 1), np.arange(100)) for i in range(3)]
        first, n = fit_model(Recorder(), iter(batches), 3, max_fit_rows=30)
        second, _ = fit_model(Recorder(), iter(batches), 3, max_fit_rows=30)
        self.assertEqual(n, 30)
        np.testing.assert_array_equal(first.X, second.X)

    def test_selected_features_and_target_are_aligned_and_purged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for table in ("book", "targets"):
                (root / table / "BTCUSDT_PERP").mkdir(parents=True)
            ts = np.array([0, 500, 1_000, 86_399_500])
            pl.DataFrame({"ts": ts, "x": [1., 2., np.nan, 4.]}).write_parquet(root / "book/BTCUSDT_PERP/1970-01-01.parquet")
            pl.DataFrame({"ts": ts, "y_500ms": [1., 2., 3., 4.],
                          "y_8s": [4., 3., 2., 1.]}).write_parquet(root / "targets/BTCUSDT_PERP/1970-01-01.parquet")
            for target, expected in [("y_500ms", [1., 2.]), ("y_8s", [4., 3.])]:
                batches = list(iter_batches(root, "BTCUSDT_PERP", ["1970-01-01"], target,
                                            ["x"], lambda book: book, ["ts", "x"], (-10., 10.)))
                self.assertEqual(len(batches), 1)
                np.testing.assert_array_equal(batches[0].y, expected)
                np.testing.assert_array_equal(batches[0].X[:, 0], [1., 2.])
            # Quantiles use only these training days and exclude the boundary label.
            self.assertEqual(estimate_clip(root, "BTCUSDT_PERP", ["1970-01-01"],
                                           "y_500ms", quantiles=(0., 1.)), (1., 3.))

    def test_daily_scoring_keeps_cutoff_and_constant_handling(self):
        class FirstColumn:
            def predict(self, X):
                return X[:, 0]
        x = np.linspace(-1, 1, 10_000)
        batches = [DayBatch("first", np.arange(len(x)), x[:, None], x**3),
                   DayBatch("second", np.arange(len(x)), x[:, None], np.ones(len(x))),
                   DayBatch("third", np.arange(5), x[:5, None], x[:5])]
        result = evaluate_model(FirstColumn(), iter(batches))
        self.assertAlmostEqual(result["correlation"][0], np.corrcoef(x, x**3)[0, 1])
        self.assertEqual(result["correlation"][1], 0.)
        self.assertTrue(np.isnan(result["correlation"][2]))


if __name__ == "__main__":
    unittest.main()
