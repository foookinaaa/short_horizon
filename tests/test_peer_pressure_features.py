from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
sys.path.insert(0, str(ROOT/'tools'))
from peer_pressure_features import build_peer_pressure, names_for
from test_model_v1 import write_market_fixture
from test_multitable_features import book


class PeerPressureTests(unittest.TestCase):
    def test_prefix_invariance_without_targets_and_selection_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = write_market_fixture(root)
            own = pl.read_parquet(root/'book/BTCUSDT_PERP/1970-01-02.parquet')
            names = names_for('BTCUSDT_PERP')
            full = build_peer_pressure(root, 'BTCUSDT_PERP', '1970-01-02', own)
            selected = names[::3]
            subset = build_peer_pressure(root, 'BTCUSDT_PERP', '1970-01-02', own, selected)
            np.testing.assert_array_equal(subset.select(selected), full.select(selected))
            cutoff = start+35_000
            for path in root.rglob('1970-01-02.parquet'):
                if 'targets' in path.parts:
                    path.unlink()
                else:
                    pl.read_parquet(path).filter(pl.col('ts') <= cutoff).write_parquet(path)
            prefix = build_peer_pressure(root, 'BTCUSDT_PERP', '1970-01-02',
                                         own.filter(pl.col('ts') <= cutoff))
            np.testing.assert_allclose(prefix.select(names),
                full.filter(pl.col('ts') <= cutoff).select(names), atol=1e-10, rtol=1e-10)
            self.assertTrue(np.isfinite(full.select(names).to_numpy()).all())

    def test_missing_peers_are_flagged_and_consensus_is_neutral(self):
        result = build_peer_pressure('/missing', 'BTCUSDT_PERP', '1970-01-01', book([0, 500]))
        for name in names_for('BTCUSDT_PERP'):
            np.testing.assert_array_equal(result[name], 1. if 'missing_' in name or 'inactive_' in name else 0.)

    def test_executed_flow_uses_the_opposite_queue_and_right_closed_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'trades/BTCUSDT_PERP'
            folder.mkdir(parents=True)
            own = book([0, 500, 1000]).with_columns(pl.lit(2.).alias('bid_qty'), pl.lit(4.).alias('ask_qty'))
            pl.DataFrame({'ts': [0, 500, 1000], 'buy_qty': [100., 4., 0.],
                          'sell_qty': [0., 0., 2.]}).write_parquet(folder/'1970-01-01.parquet')
            out = build_peer_pressure(root, 'BTCUSDT_PERP', '1970-01-01', own,
                                      ['q3_executed_vs_queue_500ms'])
            np.testing.assert_allclose(out['q3_executed_vs_queue_500ms'],
                                       [np.arcsinh(25), np.arcsinh(1), -np.arcsinh(1)])


if __name__ == '__main__':
    unittest.main()
