from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
from kalman import filter_imbalance


class KalmanTests(unittest.TestCase):
    def test_initialization_and_known_update(self):
        filtered, residual = filter_imbalance([0, 500], [0., 1.])
        gain = 1.1 / 2.1
        np.testing.assert_allclose(filtered, [0., gain])
        np.testing.assert_allclose(residual, [0., 1.-gain])

    def test_constant_input_and_state_reset(self):
        filtered, residual = filter_imbalance(np.arange(100)*500, np.full(100, .3))
        np.testing.assert_array_equal(filtered, np.full(100, .3))
        np.testing.assert_array_equal(residual, np.zeros(100))
        # A separate day is initialized from its own first observation.
        np.testing.assert_array_equal(filter_imbalance([0], [-.8])[0], [-.8])

    def test_gap_scales_process_variance(self):
        normal, _ = filter_imbalance([0, 500], [0., 1.])
        gap, _ = filter_imbalance([0, 5_000], [0., 1.])
        self.assertAlmostEqual(gap[-1], 2./3.)
        self.assertGreater(gap[-1], normal[-1])

    def test_missing_measurements_and_leading_missing_values(self):
        filtered, residual = filter_imbalance([0, 500, 1_000, 1_500], [np.nan, 0., np.inf, 1.])
        self.assertTrue(np.isnan(filtered[0]))
        np.testing.assert_array_equal(filtered[1:3], [0., 0.])
        self.assertTrue(np.isnan(residual[0]))
        self.assertTrue(np.isnan(residual[2]))
        self.assertAlmostEqual(filtered[3], 1.2/2.2)
        empty_state, empty_residual = filter_imbalance([0, 500], [np.nan, np.inf])
        self.assertTrue(np.isnan(empty_state).all())
        self.assertTrue(np.isnan(empty_residual).all())

    def test_zero_process_variance_and_empty_input(self):
        filtered, _ = filter_imbalance([0, 500, 1_000], [0., 1., 1.], q=0.)
        np.testing.assert_allclose(filtered, [0., .5, 2./3.])
        self.assertEqual(len(filter_imbalance([], [])[0]), 0)

    def test_prefixes_are_identical_and_outputs_bounded(self):
        rng = np.random.default_rng(42)
        ts = np.cumsum(rng.integers(1, 6, size=300))*500
        values = rng.uniform(-1, 1, len(ts))
        values[[0, 20, 30, 90]] = np.nan
        full, residual = filter_imbalance(ts, values)
        for stop in (1, 2, 20, 21, 100, 299):
            prefix, prefix_residual = filter_imbalance(ts[:stop], values[:stop])
            np.testing.assert_array_equal(prefix, full[:stop])
            np.testing.assert_array_equal(prefix_residual, residual[:stop])
        self.assertTrue((np.abs(full[np.isfinite(full)]) <= 1).all())
        self.assertTrue(np.isfinite(residual[np.isfinite(values)]).all())

    def test_invalid_parameters_and_timestamps(self):
        for kwargs in ({"q": -1}, {"q": np.nan}, {"r": 0}, {"r": np.inf},
                       {"initial_variance": -1}, {"step_ms": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                filter_imbalance([0, 500], [0., 1.], **kwargs)
        for ts, values in (([0, 0], [0., 1.]), ([500, 0], [0., 1.]),
                           ([np.nan], [0.]), ([0], [0., 1.]), ([[0]], [[1.]])):
            with self.subTest(ts=ts), self.assertRaises(ValueError):
                filter_imbalance(ts, values)


if __name__ == "__main__":
    unittest.main()
