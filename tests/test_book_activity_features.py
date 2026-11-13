import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
from book_activity_features import build_activity_features, load_market_history
from test_regime_features import book_frame


class BookActivityTests(unittest.TestCase):
    def test_fraction_and_right_closed_windows(self):
        book = book_frame(np.arange(6)*500, [100, 100, 101, 101, 102, 102])
        book = book.with_columns(pl.Series('bid_qty', [1., 3., 1., 3., 1., 3.]))
        result = build_activity_features(book, activity_window_ms=1500, min_pairs=2,
                                          stability_window_ms=1500, min_observations=2)
        actual = result['mid_change_rate_60s'].to_numpy()
        self.assertTrue(np.isnan(actual[:2]).all())
        np.testing.assert_allclose(actual[2:], [.5, 1/3, 2/3, 1/3])
        self.assertAlmostEqual(result['imbalance_std_5s'][-1], np.std([.5, 0., .5], ddof=1))

    def test_gaps_and_invalid_prices_do_not_count_as_changes(self):
        book = book_frame([0, 500, 1500, 2000, 2500], [100, 100, 110, 110, 111])
        result = build_activity_features(book, activity_window_ms=3000, min_pairs=2)
        self.assertAlmostEqual(result['mid_change_rate_60s'][-1], 1/3)
        bad = book.with_columns(pl.when(pl.col('ts') == 2000).then(-1.)
                                .otherwise(pl.col('bid_px')).alias('bid_px'))
        self.assertTrue(np.isnan(build_activity_features(bad, min_pairs=2)['mid_change_rate_60s'].to_numpy()[-1]))

    def test_midnight_history_and_prefix_causality(self):
        ts = 86_400_000 + np.arange(-121, 30)*500
        book = book_frame(ts, 100+(np.arange(len(ts))//3)*.01)
        book = book.with_columns(pl.Series('bid_qty', 2+np.sin(np.arange(len(ts)))))
        history = book.filter(pl.col('ts') < 86_400_000)
        current = book.filter(pl.col('ts') >= 86_400_000)
        expected = build_activity_features(book).filter(pl.col('ts') >= 86_400_000)
        actual = build_activity_features(current.reverse(), history.reverse())
        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), equal_nan=True)
        self.assertTrue(np.isfinite(actual.select('mid_change_rate_60s', 'imbalance_std_5s').to_numpy()).all())
        prefix = build_activity_features(current.head(10), history)
        np.testing.assert_allclose(prefix.to_numpy(), actual.head(10).to_numpy(), equal_nan=True)
        with self.assertRaises(ValueError):
            build_activity_features(current, current)

    def test_zero_and_invalid_quantities_and_empty_book(self):
        book = book_frame(np.arange(12)*500, [100]*12).with_columns(
            pl.lit(0.).alias('bid_qty'), pl.lit(0.).alias('ask_qty'))
        result = build_activity_features(book, min_pairs=2)
        self.assertEqual(result['imbalance_std_5s'][-1], 0.)
        self.assertEqual(result['mid_change_rate_60s'][-1], 0.)
        bad = book.with_columns(pl.lit(-1.).alias('bid_qty'))
        self.assertTrue(np.isnan(build_activity_features(bad)['imbalance_std_5s'].to_numpy()).all())
        self.assertEqual(build_activity_features(book.head(0)).shape, (0, 3))

    def test_midnight_gap_still_requires_enough_stability_observations(self):
        start = 86_400_000
        history = book_frame(start + np.arange(-121, 0)*500, [100]*121)
        # Three absent grid observations at the start of the new UTC day.
        current = book_frame(start + np.arange(3, 15)*500, [100]*12)
        result = build_activity_features(current, history)
        stability = result['imbalance_std_5s'].to_numpy()
        self.assertTrue(np.isnan(stability[:7]).all())
        self.assertTrue(np.isfinite(stability[7:]).all())
        self.assertTrue(np.isfinite(result['mid_change_rate_60s'].to_numpy()).all())

    def test_history_loader_excludes_current_and_future_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'book'/'BTCUSDT_PERP'
            folder.mkdir(parents=True)
            self.assertIsNone(load_market_history(root, 'BTCUSDT_PERP', '1970-01-02'))
            start = 86_400_000
            book_frame([start-61_000, start-60_500, start-500, start, start+500],
                       [100]*5).write_parquet(folder/'1970-01-01.parquet')
            history = load_market_history(root, 'BTCUSDT_PERP', '1970-01-02')
            self.assertEqual(history['ts'].to_list(), [start-60_500, start-500])
            self.assertIn('bid_qty', history.columns)


if __name__ == '__main__':
    unittest.main()
