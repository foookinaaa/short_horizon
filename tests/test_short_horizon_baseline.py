"""Run with python -m unittest discover -s tests -v."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
import baseline


class PolynomialBaselineTests(unittest.TestCase):
    period = ("2025-09-15", "2025-09-16")

    def test_streamed_fit_matches_direct_least_squares(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, 1_000)
        for degree in (3, 5):
            with self.subTest(degree=degree):
                features = np.column_stack([np.ones(len(x)), x, x**3] + ([x**5] if degree == 5 else []))
                truth = rng.normal(size=(features.shape[1], len(baseline.HORIZONS)))
                targets = features @ truth + rng.normal(0, .001, (len(x), 3))
                days = [(x[s], {h: targets[s, j] for j, h in enumerate(baseline.HORIZONS)})
                        for s in [slice(0, 400), slice(400, None)]]
                with patch.object(baseline, "imbalance_and_targets", side_effect=days):
                    fitted = baseline.fit("unused", "BTCUSDT_PERP", self.period, None, degree)
                expected = np.linalg.lstsq(features, targets, rcond=None)[0]
                for j, h in enumerate(baseline.HORIZONS):
                    np.testing.assert_allclose(fitted[h], expected[:, j], atol=1e-11)

    def test_nonfinite_rows_filtered_across_all_horizons(self):
        x = np.linspace(-1, 1, 100)
        targets = {h: 1+x+x**3+x**5 for h in baseline.HORIZONS}
        x[0] = np.nan
        targets[baseline.HORIZONS[0]][1] = np.inf
        targets[baseline.HORIZONS[1]][2] = np.nan
        for degree in (3, 5):
            with self.subTest(degree=degree):
                features = np.column_stack([np.ones(97), x[3:], x[3:]**3] + ([x[3:]**5] if degree == 5 else []))
                with patch.object(baseline, "imbalance_and_targets", side_effect=[None, (x, targets)]):
                    fitted = baseline.fit("unused", "BTCUSDT_PERP", self.period, None, degree)
                for h in baseline.HORIZONS:
                    expected = np.linalg.lstsq(features, targets[h][3:], rcond=None)[0]
                    np.testing.assert_allclose(fitted[h], expected, atol=1e-11)

    def test_no_usable_data(self):
        empty = (np.array([np.nan]), {h: np.array([1.]) for h in baseline.HORIZONS})
        for degree in (3, 5):
            for result in (None, empty):
                with self.subTest(degree=degree, missing=result is None):
                    with patch.object(baseline, "imbalance_and_targets", return_value=result):
                        self.assertIsNone(baseline.fit("unused", "BTCUSDT_PERP", self.period, None, degree))

    def test_constant_input_and_default_degree(self):
        x = np.full(100, .5)
        targets = {h: np.full(100, j+1.) for j, h in enumerate(baseline.HORIZONS)}
        for degree in (3, 5):
            with self.subTest(degree=degree):
                with patch.object(baseline, "imbalance_and_targets", return_value=(x, targets)):
                    # Omitting degree must select the fifth-power model.
                    kwargs = {} if degree == 5 else {"degree": degree}
                    fitted = baseline.fit("unused", "BTCUSDT_PERP", self.period, None, **kwargs)
                for j, h in enumerate(baseline.HORIZONS):
                    self.assertEqual(len(fitted[h]), 4 if degree == 5 else 3)
                    self.assertTrue(np.isfinite(fitted[h]).all())
                    features = np.column_stack([np.ones(len(x)), x, x**3] + ([x**5] if degree == 5 else []))
                    np.testing.assert_allclose(features @ fitted[h], j+1., atol=1e-12)

    def test_score_uses_both_polynomial_formats(self):
        x = np.linspace(-1, 1, 10_000)
        for degree in (3, 5):
            with self.subTest(degree=degree):
                targets = {h: x**degree for h in baseline.HORIZONS}
                coefficients = {h: (0., 0., 1.) if degree == 3 else (0., 0., 0., 1.) for h in baseline.HORIZONS}
                coefficients[baseline.HORIZONS[1]] = tuple(-v for v in coefficients[baseline.HORIZONS[1]])
                with patch.object(baseline, "imbalance_and_targets", side_effect=[None, (x, targets)]):
                    scored = baseline.score("unused", "BTCUSDT_PERP", self.period, None, coefficients)
                for j, h in enumerate(baseline.HORIZONS):
                    np.testing.assert_allclose(scored[h], [-1. if j == 1 else 1.], atol=1e-12)

    def test_score_finite_pair_cutoff_and_constant_predictions(self):
        x = np.linspace(-1, 1, 10_001)
        targets = {h: x.copy() for h in baseline.HORIZONS}
        targets[baseline.HORIZONS[0]][:2] = np.nan  # 9,999 pairs: excluded.
        targets[baseline.HORIZONS[1]][0] = np.inf  # 10,000 pairs: included.
        for degree in (3, 5):
            with self.subTest(degree=degree):
                coefficients = {h: (0., 1., 0.) if degree == 3 else (0., 1., 0., 0.) for h in baseline.HORIZONS}
                coefficients[baseline.HORIZONS[2]] = (0.,) * len(coefficients[baseline.HORIZONS[2]])
                with patch.object(baseline, "imbalance_and_targets", side_effect=[None, (x, targets)]):
                    scored = baseline.score("unused", "BTCUSDT_PERP", self.period, None, coefficients)
                self.assertEqual(scored[baseline.HORIZONS[0]], [])
                np.testing.assert_allclose(scored[baseline.HORIZONS[1]], [1.])
                self.assertEqual(scored[baseline.HORIZONS[2]], [0.])

    def test_invalid_degree_and_coefficient_count(self):
        with self.assertRaises(ValueError):
            baseline.fit("unused", "BTCUSDT_PERP", self.period, None, degree=4)
        with self.assertRaises(ValueError):
            baseline.score("unused", "BTCUSDT_PERP", self.period, None, {h: (0., 1.) for h in baseline.HORIZONS})


if __name__ == "__main__":
    unittest.main()
