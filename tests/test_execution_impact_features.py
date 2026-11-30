from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'), str(ROOT/'src/short_horizon')]
from execution_impact_features import NAMES, build, impact_bounds
from test_multitable_features import book


class ExecutionImpactTests(unittest.TestCase):
    def sample(self, ts=(0, 500)):
        return book(ts).with_columns(pl.lit(99.999).alias('bid_px'), pl.lit(100.001).alias('ask_px'),
            *[pl.lit(100.).alias(f'{side}_v{k:02d}') for side in ('bid', 'ask') for k in range(1, 12)])

    def test_quote_currency_is_converted_to_base_at_each_bucket_price(self):
        edges = np.arange(1., 12.)
        buy, sell, bad = impact_bounds(self.sample(), edges, 150.)
        buy_average = 150/(100/100.01+50/100.02)
        sell_average = 150/(100/99.99+50/99.98)
        np.testing.assert_allclose(buy, 10_000*(buy_average/100.001-1))
        np.testing.assert_allclose(sell, 10_000*(99.999/sell_average-1))
        np.testing.assert_array_equal(bad, 0.)
        # Both channels retain liquidity cost even for symmetric depth.
        self.assertTrue((buy > 0).all() and (sell > 0).all())

    def test_missing_and_invalid_depth_do_not_invent_fills(self):
        own = self.sample()
        buy, sell, bad = impact_bounds(own, np.arange(1., 12.), 2000.)
        np.testing.assert_array_equal(buy, 0.)
        np.testing.assert_array_equal(sell, 0.)
        np.testing.assert_array_equal(bad, 1.)
        invalid = own.with_columns(pl.lit(-1.).alias('ask_v01'))
        buy, sell, bad = impact_bounds(invalid, np.arange(1., 12.), 150.)
        np.testing.assert_array_equal(buy, 0.)
        self.assertTrue((sell > 0).all())
        np.testing.assert_array_equal(bad, 1.)
        missing = build('/missing', 'BTCUSDT_PERP', '1970-01-01', own)
        for name in NAMES:
            np.testing.assert_array_equal(missing[name], float('incomplete' in name))

    def test_current_row_prefix_and_selection_are_independent_of_future_and_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'meta').mkdir()
            pl.DataFrame({'instrument': ['BTCUSDT_PERP'], 'date': ['1970-01-01'],
                'bucket_edges_bps': [','.join(map(str, range(1, 12)))]}).write_parquet(root/'meta/daily.parquet')
            own = self.sample((0, 500, 1000)).with_columns(*[
                pl.lit(100_000.).alias(f'{side}_v{k:02d}') for side in ('bid', 'ask') for k in range(1, 12)])
            full = build(root, 'BTCUSDT_PERP', '1970-01-01', own)
            selected = build(root, 'BTCUSDT_PERP', '1970-01-01', own, NAMES[::2])
            np.testing.assert_array_equal(selected.select(NAMES[::2]), full.select(NAMES[::2]))
            prefix = build(root, 'BTCUSDT_PERP', '1970-01-01', own.head(2))
            np.testing.assert_array_equal(prefix, full.head(2))
            self.assertTrue(np.isfinite(full.select(NAMES).to_numpy()).all())


if __name__ == '__main__':
    unittest.main()
