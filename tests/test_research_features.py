import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from research_features import rolling_stats,rolling_correlation,load_research_pack,GROUPS
from multitable_features import load_extra_features
from test_multitable_features import book


class ResearchFeatureTests(unittest.TestCase):
    def test_rolling_variance_is_stable_for_large_offsets(self):
        ts=np.arange(100,dtype=np.int64)*500
        x=np.sin(np.arange(100)/5)*.001
        mean,std,_=rolling_stats(ts,x+10.,5000,2)
        _,reference,_=rolling_stats(ts,x,5000,2)
        np.testing.assert_allclose(std,reference,atol=1e-12,equal_nan=True)
        prefix=rolling_stats(ts[:60],x[:60]+10.,5000,2)
        np.testing.assert_allclose(prefix[1],std[:60],atol=1e-12,equal_nan=True)

    def test_timestamp_statistics_and_autocorrelation_match_numpy(self):
        ts=np.array([0,500,1000,2000,2500,3000],dtype=np.int64)
        x=np.array([1.,2.,np.nan,4.,2.,6.]);y=np.array([2.,-1.,3.,4.,-2.,5.])
        mean,std,count=rolling_stats(ts,x,2000,2)
        rho=rolling_correlation(ts,x,y,2000,2)
        for i,t in enumerate(ts):
            mask=(ts>t-2000)&(ts<=t)&np.isfinite(x)
            if mask.sum()<2:
                self.assertTrue(np.isnan(mean[i]));self.assertTrue(np.isnan(rho[i]));continue
            self.assertAlmostEqual(mean[i],x[mask].mean())
            self.assertAlmostEqual(std[i],x[mask].std(ddof=1))
            expected=np.corrcoef(x[mask],y[mask])[0,1] if x[mask].std()>0 and y[mask].std()>0 else 0.
            self.assertAlmostEqual(rho[i],expected)

    def test_missing_history_prefix_and_exact_lags(self):
        with tempfile.TemporaryDirectory() as tmp:
            ts=np.arange(150,dtype=np.int64)*500
            b=book(ts,100+np.sin(np.arange(150)/5)*.1).with_columns(
                pl.Series('bid_qty',2+np.sin(np.arange(150)/4)))
            selected=GROUPS['history']+GROUPS['return_statistics']+GROUPS['depth_shape']+GROUPS['interactions']
            extra=['depth_imbalance_1','microprice_offset_bps','sampled_ofi_1s','trade_vwap_gap_500ms_bps']
            full=load_research_pack(tmp,'BTCUSDT_PERP','1970-01-01',b,extra,selected)
            prefix=load_research_pack(tmp,'BTCUSDT_PERP','1970-01-01',b.head(90),extra,selected)
            np.testing.assert_allclose(prefix.to_numpy(),full.head(90).to_numpy(),atol=1e-10)
            base=load_extra_features(tmp,'BTCUSDT_PERP','1970-01-01',b,extra)
            np.testing.assert_array_equal(base.select(extra).to_numpy(),full.select(extra).to_numpy())
            imbalance=(b['bid_qty'].to_numpy()-1)/(b['bid_qty'].to_numpy()+1)
            np.testing.assert_allclose(full['lag_500ms__imbalance'].to_numpy()[1:],imbalance[:-1])
            self.assertTrue(np.isfinite(full.to_numpy()).all())

    def test_all_candidate_groups_with_missing_auxiliary_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            b=book(np.arange(100,dtype=np.int64)*500)
            selected=[n for group in GROUPS.values() for n in group]
            r=load_research_pack(tmp,'BTCUSDT_PERP','1970-01-01',b,[],selected)
            self.assertEqual(r.height,100)
            self.assertEqual(len(r.columns),len(selected)+1)
            self.assertTrue(np.isfinite(r.to_numpy()).all())
            r=load_research_pack(tmp,'BTCUSDT_PERP','1970-01-01',b.head(0),[],selected)
            self.assertEqual(r.shape,(0,len(selected)+1))

    def test_midnight_history_and_future_venue_rows_are_not_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'book/BTCUSDT_PERP';folder.mkdir(parents=True)
            start=86_400_000
            previous=book(start+np.arange(-121,0)*500)
            previous.write_parquet(folder/'1970-01-01.parquet')
            current=book(start+np.arange(30)*500).with_columns(pl.lit(1.).alias('bid_qty'))
            selected=['lag_500ms__imbalance','mean_5s__imbalance','venue_imbalance_BTCUSDC_SPOT']
            venue=root/'book/BTCUSDC_SPOT';venue.mkdir(parents=True)
            v=book(start+np.arange(30)*500)
            path=venue/'1970-01-02.parquet';v.write_parquet(path)
            full=load_research_pack(root,'BTCUSDT_PERP','1970-01-02',current,[],selected)
            self.assertEqual(full['lag_500ms__imbalance'][0],.5)
            self.assertGreater(full['mean_5s__imbalance'][0],0.)
            v.head(10).write_parquet(path)
            prefix=load_research_pack(root,'BTCUSDT_PERP','1970-01-02',current.head(10),[],selected)
            np.testing.assert_allclose(prefix.to_numpy(),full.head(10).to_numpy(),atol=1e-10)


if __name__=='__main__':unittest.main()
