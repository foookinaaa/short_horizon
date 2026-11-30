from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from day_normalized_model import normalize_days


class DayNormalizationTests(unittest.TestCase):
    def test_days_are_standardized_independently_and_input_is_preserved(self):
        y = np.array([-.001, 0., .001, .001, .002, .003, .004])
        original = y.copy()
        result = normalize_days(y, [3, 4])
        for values in (result[:3], result[3:]):
            self.assertAlmostEqual(values.mean(), 0.)
            self.assertAlmostEqual(values.std(), 1.)
        np.testing.assert_array_equal(y, original)
        # Scaling and shifting either day's labels preserves its standardized target.
        changed = np.r_[y[:3]*8+3, y[3:]*2-7]
        np.testing.assert_allclose(result, normalize_days(changed, [3, 4]), atol=1e-10)

    def test_constant_days_and_invalid_samples(self):
        np.testing.assert_array_equal(normalize_days(np.ones(6), [3, 3]), np.zeros(6))
        for y, sizes in [(np.arange(3.), []), (np.arange(3.), [3, 3]),
                         (np.arange(3.), [1, 2]), (np.array([np.nan, 1.]), [2])]:
            with self.assertRaises(ValueError):
                normalize_days(y, sizes)


if __name__ == '__main__':
    unittest.main()
