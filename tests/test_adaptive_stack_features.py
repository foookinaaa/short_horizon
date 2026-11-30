from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from adaptive_stack_features import adaptive_stack, standardized_design, build, NAMES
import adaptive_stack_features as adaptive
from test_model_v1 import write_market_fixture


class AdaptiveStackTests(unittest.TestCase):
    def test_previous_inputs_expose_only_the_previous_day_and_no_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            (root/'meta').mkdir(exist_ok=True)
            pl.DataFrame({'date': ['1969-12-31', '1970-01-01', '1970-01-02'],
                          'instrument': ['BTCUSDT_PERP']*3}).write_parquet(root/'meta/daily.parquet')
            old = root/'book/BTCUSDT_PERP/1969-12-31.parquet'
            old.write_bytes(b'older day must never be read')
            def inspect(view, instrument, day, names):
                self.assertFalse((view/'targets').exists())
                self.assertFalse((view/'book/BTCUSDT_PERP/1969-12-31.parquet').exists())
                self.assertFalse((view/'book/BTCUSDT_PERP/1970-01-02.parquet').exists())
                self.assertTrue((view/'book/BTCUSDT_PERP/1970-01-01.parquet').exists())
                dates = pl.read_parquet(view/'meta/daily.parquet')['date'].unique().to_list()
                self.assertEqual(dates, ['1970-01-01'])
                return 'restricted'
            with patch.object(adaptive, 'raw_input_frame', side_effect=inspect):
                self.assertEqual(adaptive.previous_inputs(root, 'BTCUSDT_PERP', '1970-01-01', ['a']), 'restricted')

    def test_raw_kalman_inputs_match_original_quantity_precision(self):
        from kalman import filter_imbalance
        from model_v1_config import model_config_for
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            path = root/'book/BTCUSDT_PERP/1970-01-02.parquet'
            frame = pl.read_parquet(path).with_columns(pl.col('bid_qty').cast(pl.Float32),
                                                       pl.col('ask_qty').cast(pl.Float32))
            frame.write_parquet(path)
            bid, ask = (frame[c].to_numpy() for c in ('bid_qty', 'ask_qty'))
            imbalance = np.divide(bid-ask, bid+ask, out=np.zeros(len(bid)), where=bid+ask > 0)
            _, expected = filter_imbalance(frame['ts'].to_numpy(), imbalance,
                **model_config_for('BTCUSDT_PERP', 'y_500ms')['kalman_params'])
            actual = adaptive.raw_input_frame(root, 'BTCUSDT_PERP', '1970-01-02', ['imbalance_residual'])
            np.testing.assert_array_equal(actual['imbalance_residual'].to_numpy(), expected.astype(np.float32))

    def test_builder_uses_only_available_observations_and_preserves_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = write_market_fixture(root)
            for path in (root/'targets').rglob('*.parquet'):
                path.unlink()
            def load(day, names):
                ts = pl.read_parquet(root/'book/BTCUSDT_PERP'/f'{day}.parquet')['ts'].to_numpy()
                return pl.DataFrame({'ts': ts, **{n: np.sin(ts/1000+j) for j, n in enumerate(names)}})
            full = build(root, 'BTCUSDT_PERP', '1970-01-02', load)
            cutoff = start+35_000
            for path in root.rglob('1970-01-02.parquet'):
                pl.read_parquet(path).filter(pl.col('ts') <= cutoff).write_parquet(path)
            prefix = build(root, 'BTCUSDT_PERP', '1970-01-02', load)
            np.testing.assert_allclose(prefix.select(NAMES),
                full.filter(pl.col('ts') <= cutoff).select(NAMES), rtol=1e-10, atol=1e-10)
            self.assertTrue(np.isfinite(full.select(NAMES).to_numpy()).all())

    def test_standardization_and_adaptation_are_prefix_invariant(self):
        ts = np.arange(300, dtype=np.int64)*500
        values = np.column_stack((np.sin(ts/1000), np.cos(ts/3000)))
        X = standardized_design(values)
        np.testing.assert_array_equal(standardized_design(values[:200]), X[:200])
        quote_ts = np.arange(1500, dtype=np.int64)*100
        mid = 100*np.exp(quote_ts*1e-7)
        full = adaptive_stack(ts, X, quote_ts, mid)
        prefix = adaptive_stack(ts[:200], X[:200], quote_ts[quote_ts <= ts[199]],
                                mid[quote_ts <= ts[199]])
        np.testing.assert_allclose(full[:200], prefix, atol=1e-12, rtol=1e-12)
        # The first joint target matures at 8010ms, after the 8000ms prediction.
        np.testing.assert_array_equal(full[:17], 0.)
        self.assertTrue((full[-1] > 0).all())
        self.assertGreater(full[-1, 2], full[-1, 0])

    def test_empty_inputs_and_invalid_order(self):
        self.assertEqual(adaptive_stack([], np.empty((0, 2)), [], []).shape, (0, 6))
        with self.assertRaises(ValueError):
            adaptive_stack([500, 0], np.ones((2, 2)), [0, 100], [100, 101])


if __name__ == '__main__':
    unittest.main()
