import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
from cross_asset_features import cross_feature_names, load_cross_imbalances, load_cross_features


class CrossAssetTests(unittest.TestCase):
    def test_exact_alignment_missingness_and_invalid_quantities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'book'/'ETHUSDT_PERP'
            folder.mkdir(parents=True)
            path = folder/'2026-06-01.parquet'
            book = pl.DataFrame({'ts':[0, 500, 1500, 2000, 2500, 3000],
                                 'bid_qty':[3., 0., -1., np.nan, np.inf, 1.],
                                 'ask_qty':[1., 0., 1., 1., 1., 3.]})
            book.reverse().write_parquet(path)
            coverage = []
            ts = np.arange(0, 3500, 500, dtype=np.int64)
            actual = load_cross_imbalances(root, ['ETHUSDT_PERP','SOLUSDT_PERP'],
                                          '2026-06-01', ts, coverage)
            self.assertEqual(actual.height, len(ts))
            np.testing.assert_array_equal(actual['imbalance_ETHUSDT_PERP'], [.5,0,0,0,0,0,-.5])
            np.testing.assert_array_equal(actual['missing_ETHUSDT_PERP'], [0,0,1,1,1,1,0])
            np.testing.assert_array_equal(actual['missing_SOLUSDT_PERP'], np.ones(len(ts)))
            self.assertEqual(coverage[0]['missing_rows'], 4)
            self.assertTrue(coverage[1]['absent_file'])
            self.assertEqual(actual.columns, ['ts']+cross_feature_names(['ETHUSDT_PERP','SOLUSDT_PERP']))
            # Removing future auxiliary observations cannot change earlier features.
            book.filter(pl.col('ts') <= 1500).write_parquet(path)
            prefix = load_cross_imbalances(root, ['ETHUSDT_PERP','SOLUSDT_PERP'],
                                          '2026-06-01', ts[:4])
            np.testing.assert_array_equal(prefix.to_numpy(), actual.head(4).to_numpy())

    def test_duplicates_are_rejected_and_empty_input_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_cross_imbalances(tmp,['ETH'],'day',np.array([],dtype=np.int64)).shape,(0,3))
            with self.assertRaises(ValueError):
                load_cross_imbalances(tmp,['ETH','ETH'],'day',np.array([0],dtype=np.int64))
            with self.assertRaises(ValueError):
                load_cross_imbalances(tmp,['ETH'],'day',np.array([0,0],dtype=np.int64))

    def test_dynamics_formulas_gaps_and_independent_endpoint_validity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'book'/'ETH'; folder.mkdir(parents=True)
            mid=np.array([100.,101.,102.,103.,0.,105.])
            pl.DataFrame({'ts':[0,500,1500,2000,2500,3000],
                          'bid_px':mid-.1,'ask_px':mid+.1,
                          'bid_qty':[3.,1.,3.,-1.,0.,1.],
                          'ask_qty':[1.,3.,1.,1.,0.,3.]}).write_parquet(folder/'1970-01-01.parquet')
            ts=np.arange(0,3500,500,dtype=np.int64)
            coverage=[]
            result=load_cross_features(root,['ETH'],'1970-01-01',ts,coverage)
            legacy=load_cross_imbalances(root,['ETH'],'1970-01-01',ts)
            np.testing.assert_array_equal(result['imbalance_ETH'],legacy['imbalance_ETH'])
            np.testing.assert_allclose(result['return_500ms_bps_ETH'],
                                       [0,10_000*np.log(101/100),0,0,10_000*np.log(103/102),0,0],atol=1e-10)
            np.testing.assert_allclose(result['imbalance_change_500ms_ETH'],[0,-1,0,0,0,0,-.5])
            self.assertEqual(coverage[0]['missing_return_rows'],5)
            self.assertEqual(coverage[0]['missing_change_rows'],5)
            self.assertFalse(any(c.startswith('missing_') for c in result.columns))

    def test_dynamics_midnight_history_and_prefix_causality(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'book'/'ETH'; folder.mkdir(parents=True)
            start=86_400_000
            def book(ts,mid,bid_qty,ask_qty):
                mid=np.asarray(mid,dtype=float)
                return pl.DataFrame({'ts':ts,'bid_px':mid-.1,'ask_px':mid+.1,
                                     'bid_qty':bid_qty,'ask_qty':ask_qty})
            # Stray previous-file rows at/after midnight must never enter history.
            book([start-1000,start-500,start,start+500],[90.,100.,999.,999.],
                 [3.,3.,9.,9.],[1.,1.,1.,1.]).write_parquet(folder/'1970-01-01.parquet')
            current=book([start,start+500,start+1000],[101.,102.,103.],
                         [1.,3.,1.],[3.,1.,3.])
            path=folder/'1970-01-02.parquet'; current.write_parquet(path)
            ts=np.array([start,start+500,start+1000],dtype=np.int64)
            result=load_cross_features(root,['ETH'],'1970-01-02',ts)
            self.assertAlmostEqual(result['return_500ms_bps_ETH'][0],10_000*np.log(101/100),places=9)
            np.testing.assert_array_equal(result['imbalance_change_500ms_ETH'],[-1.,1.,-1.])
            current.head(2).write_parquet(path)
            prefix=load_cross_features(root,['ETH'],'1970-01-02',ts[:2])
            np.testing.assert_array_equal(prefix.to_numpy(),result.head(2).to_numpy())

    def test_dynamics_missing_files_preserve_rows_and_are_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts=np.array([0,500],dtype=np.int64); coverage=[]
            result=load_cross_features(tmp,['ETH'],'1970-01-01',ts,coverage)
            np.testing.assert_array_equal(result.select(pl.exclude('ts')).to_numpy(),np.zeros((2,3)))
            self.assertEqual(result.height,2)
            self.assertEqual(coverage[0]['missing_return_rows'],2)
            self.assertTrue(coverage[0]['absent_file'])
            self.assertTrue(coverage[0]['absent_history_file'])
            self.assertEqual(load_cross_features(tmp,['ETH'],'1970-01-01',np.array([],dtype=np.int64)).shape,(0,4))
            with self.assertRaises(ValueError):
                load_cross_features(tmp,['ETH'],'1970-01-01',np.array([86_400_000],dtype=np.int64))


if __name__ == '__main__':
    unittest.main()
