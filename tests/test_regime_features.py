from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
from regime_features import build_regime_features, load_price_history


def book_frame(ts, mid):
    mid = np.asarray(mid, dtype=float)
    return pl.DataFrame({"ts": np.asarray(ts, dtype=np.int64),
                         "bid_px": mid-.5, "ask_px": mid+.5,
                         "bid_qty": np.full(len(mid), 3.), "ask_qty": np.ones(len(mid))})


class RegimeFeatureTests(unittest.TestCase):
    def test_formulas_and_right_closed_window(self):
        book = book_frame(np.arange(5)*500, 100*np.exp([0., .01, .03, .06, .10]))
        actual = build_regime_features(book, window_ms=1500, min_returns=2)
        np.testing.assert_allclose(actual["spread_bps"], 10_000/((book["bid_px"]+book["ask_px"])/2))
        np.testing.assert_allclose(actual["log_total_qty"], np.log(5))
        vol = actual["volatility_60s_bps"].to_numpy()
        self.assertTrue(np.isnan(vol[:2]).all())
        self.assertAlmostEqual(vol[2], np.std([.01,.02], ddof=1)*10_000, places=8)
        self.assertAlmostEqual(vol[3], 100., places=8)
        self.assertAlmostEqual(vol[4], 100., places=8)  # Return ending at 500 is excluded.

    def test_returns_across_gaps_are_excluded(self):
        book = book_frame([0,500,1500,2000],100*np.exp([0.,.01,.5,.52]))
        vol = build_regime_features(book, window_ms=2000, min_returns=2)["volatility_60s_bps"].to_numpy()
        self.assertTrue(np.isnan(vol[:3]).all())
        self.assertAlmostEqual(vol[-1], np.std([.01,.02], ddof=1)*10_000, places=8)

    def test_default_minimum_history(self):
        ts = np.arange(121)*500
        book = book_frame(ts,100*np.exp(np.arange(len(ts))*.0001))
        vol = build_regime_features(book)["volatility_60s_bps"].to_numpy()
        self.assertTrue(np.isnan(vol[:100]).all())
        self.assertTrue(np.isfinite(vol[100:]).all())

    def test_midnight_warmup_and_prefix_causality(self):
        rng = np.random.default_rng(42)
        ts = 86_400_000 + np.arange(-121,201)*500
        mid = 100*np.exp(np.cumsum(rng.normal(0,.0001,len(ts))))
        whole = book_frame(ts,mid)
        current = whole.filter(pl.col("ts") >= 86_400_000)
        history = whole.filter(pl.col("ts") < 86_400_000).select("ts","bid_px","ask_px")
        warmed = build_regime_features(current.reverse(),history)
        expected = build_regime_features(whole).filter(pl.col("ts") >= 86_400_000)
        np.testing.assert_allclose(warmed.to_numpy(),expected.to_numpy(),atol=1e-10,equal_nan=True)
        self.assertTrue(np.isfinite(warmed["volatility_60s_bps"][0]))
        cutoff=86_430_000
        prefix=build_regime_features(current.filter(pl.col("ts") <= cutoff).reverse(),history)
        np.testing.assert_allclose(prefix.to_numpy(),warmed.filter(pl.col("ts") <= cutoff).to_numpy(),
                                   atol=1e-12,equal_nan=True)

    def test_invalid_prices_and_quantities_are_missing(self):
        book = pl.DataFrame({"ts":[0,500,1000,1500],
                             "bid_px":[0.,100.,np.nan,100.], "ask_px":[1.,99.,101.,101.],
                             "bid_qty":[-1.,3.,np.inf,0.],"ask_qty":[1.,1.,1.,0.]})
        actual=build_regime_features(book,min_returns=2)
        self.assertTrue(np.isnan(actual["spread_bps"].to_numpy()[:3]).all())
        self.assertTrue(np.isnan(actual["log_total_qty"][0]))
        self.assertTrue(np.isnan(actual["log_total_qty"][2]))
        self.assertEqual(actual["log_total_qty"][3],0.)
        self.assertTrue(np.isnan(actual["volatility_60s_bps"].to_numpy()).all())

    def test_history_loader_does_not_read_current_or_future_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'book'/'BTCUSDT_PERP'; folder.mkdir(parents=True)
            self.assertIsNone(load_price_history(root,'BTCUSDT_PERP','1970-01-02'))
            start=86_400_000
            book_frame([start-61_000,start-60_500,start-500,start,start+500],[100]*5).write_parquet(
                folder/'1970-01-01.parquet')
            history=load_price_history(root,'BTCUSDT_PERP','1970-01-02')
            self.assertEqual(history.columns,['ts','bid_px','ask_px'])
            self.assertEqual(history['ts'].to_list(),[start-60_500,start-500])

    def test_empty_and_invalid_inputs(self):
        empty=book_frame([],[])
        self.assertEqual(build_regime_features(empty).shape,(0,4))
        book=book_frame([0,500],[100,101])
        for kwargs in ({'window_ms':0},{'min_returns':1},{'min_returns':121}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):build_regime_features(book,**kwargs)
        with self.assertRaises(ValueError):build_regime_features(pl.concat([book,book]))
        with self.assertRaises(ValueError):build_regime_features(book,history=book.select('ts','bid_px','ask_px'))


if __name__=='__main__':
    unittest.main()
