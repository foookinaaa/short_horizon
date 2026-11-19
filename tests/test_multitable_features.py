import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from multitable_features import (depth_features, trade_features, quote_features,
                                 load_extra_features, EXTRA_FEATURE_METADATA)


def book(ts, mid=None):
    ts=np.asarray(ts,dtype=np.int64)
    mid=np.full(len(ts),100.) if mid is None else np.asarray(mid,dtype=float)
    data={'ts':ts,'bid_px':mid-.5,'ask_px':mid+.5,
          'bid_qty':np.full(len(ts),3.),'ask_qty':np.ones(len(ts))}
    for k in range(1,12):
        data[f'bid_v{k:02d}']=np.full(len(ts),3.*k)
        data[f'ask_v{k:02d}']=np.full(len(ts),float(k))
    return pl.DataFrame(data)


def trades(ts,buy,sell,buy_px,sell_px):
    return pl.DataFrame({'ts':np.asarray(ts,dtype=np.int64),'buy_qty':buy,'sell_qty':sell,
                         'buy_vwap':buy_px,'sell_vwap':sell_px})


class MultiTableTests(unittest.TestCase):
    def test_depth_and_microprice_formulas(self):
        result=depth_features(book([0,500]))
        for name in ['depth_imbalance_1','depth_imbalance_4','depth_imbalance_5']:
            np.testing.assert_allclose(result[name],.5)
        np.testing.assert_allclose(result['microprice_offset_bps'],25.)
        bad=book([0]).with_columns(pl.lit(-1.).alias('bid_v01'))
        self.assertTrue(np.isnan(depth_features(bad)['depth_imbalance_1'][0]))

    def test_microprice_without_depth_features_needs_only_basic_columns(self):
        basic=book([0,500]).select('ts','bid_px','ask_px','bid_qty','ask_qty')
        result=load_extra_features('missing','BTCUSDT_PERP','1970-01-01',basic,['microprice_offset_bps'])
        np.testing.assert_allclose(result['microprice_offset_bps'],25.)

    def test_trade_right_closed_windows_and_no_trade_zeros(self):
        frame=trades([0,100,500,600],[1.,2.,0.,3.],[0.,0.,1.,0.],
                     [100.,100.,np.nan,100.],[np.nan,np.nan,100.,np.nan])
        grid=np.array([500,600,1100,3000],dtype=np.int64)
        result=trade_features(frame,grid,np.full(4,100.),np.full(4,4.))
        np.testing.assert_allclose(result['trade_imbalance_500ms'],[1/3,.5,0.,0.])
        np.testing.assert_allclose(result['trade_pressure_500ms'],[1/7,.25,0.,0.])
        np.testing.assert_allclose(result['trade_vwap_gap_500ms_bps'],0.,atol=1e-9)
        self.assertEqual(result['log_trade_notional_2s'][-1],0.)
        np.testing.assert_allclose(result['log_trade_notional_2s'][:2],np.log1p([400.,700.]))
        empty=frame.head(0)
        self.assertEqual(trade_features(empty,grid)['trade_imbalance_500ms'][0],0.)
        self.assertTrue(np.isnan(trade_features(None,grid)['trade_imbalance_500ms']).all())

    def test_quote_returns_and_sampled_ofi(self):
        current=book([500],[101.])
        history=book([-500,0],[100.,100.]).select('ts','bid_px','ask_px','bid_qty','ask_qty')
        bbo=book([400],[100.5]).select('ts','bid_px','ask_px','bid_qty','ask_qty')
        result=quote_features(current,history,bbo,np.array([500],dtype=np.int64))
        np.testing.assert_allclose(result['return_100ms_bps'],10_000*np.log(101/100.5),atol=1e-9)
        np.testing.assert_allclose(result['return_500ms_bps'],10_000*np.log(101/100),atol=1e-9)
        # Bid/ask both move up twice: each observed event contributes 3+1.
        np.testing.assert_allclose(result['sampled_ofi_1s'],2.)

    def test_stable_conversion_uses_only_previous_quotes_and_filters_stale_depeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'book'/'BTCUSDC_SPOT';folder.mkdir(parents=True)
            book([0,500,1000,1500,2500],[101.]*5).write_parquet(folder/'1970-01-01.parquet')
            (root/'stable').mkdir()
            pl.DataFrame({'ts':[0,1000,2000],'pair':['USDCUSDT']*3,
                          'bid_px':[1.0009,1.0019,1.0099],'ask_px':[1.0011,1.0021,1.0101],
                          'stale_ms':[0,0,0]}).write_parquet(root/'stable/1970-01-01.parquet')
            current=book([500,1500,2500]);records=[]
            result=load_extra_features(root,'BTCUSDT_PERP','1970-01-01',current,
                                       ['spot_basis_bps_BTCUSDC_SPOT'],coverage_records=records)
            np.testing.assert_allclose(result['spot_basis_bps_BTCUSDC_SPOT'],
                                       [10_000*np.log(101*1.001/100),10_000*np.log(101*1.002/100),0.],atol=1e-9)
            self.assertEqual(records[0]['missing_rows'],1)

    def test_midnight_trade_warmup_and_future_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'trades'/'BTCUSDT_PERP';folder.mkdir(parents=True)
            start=86_400_000
            previous=trades([start-100,start,start+100],[2.,99.,99.],[0.,0.,0.],
                            [100.,100.,100.],[np.nan]*3)
            previous.write_parquet(folder/'1970-01-01.parquet')
            current=trades([start+100,start+600],[0.,1.],[1.,0.],
                           [np.nan,100.],[100.,np.nan])
            path=folder/'1970-01-02.parquet';current.write_parquet(path)
            b=book([start,start+500,start+1000])
            names=['trade_imbalance_500ms','log_trade_notional_2s']
            full=load_extra_features(root,'BTCUSDT_PERP','1970-01-02',b,names)
            self.assertEqual(full['trade_imbalance_500ms'][0],1.)
            self.assertAlmostEqual(full['log_trade_notional_2s'][0],np.log1p(200.))
            current.head(1).write_parquet(path)
            prefix=load_extra_features(root,'BTCUSDT_PERP','1970-01-02',b.head(2),names)
            np.testing.assert_allclose(prefix.to_numpy(),full.head(2).to_numpy(),atol=1e-12)

    def test_empty_book_and_invalid_active_trade_price(self):
        result=load_extra_features('missing','BTCUSDT_PERP','1970-01-01',book([]),['depth_imbalance_1'])
        self.assertEqual(result.shape,(0,2))
        frame=trades([100],[1.],[0.],[np.nan],[np.nan])
        result=trade_features(frame,np.array([500],dtype=np.int64),np.array([100.]),np.array([4.]))
        self.assertEqual(result['trade_imbalance_500ms'][0],1.)
        self.assertTrue(np.isnan(result['log_trade_notional_2s'][0]))
        self.assertTrue(np.isnan(result['trade_vwap_gap_500ms_bps'][0]))


if __name__=='__main__':unittest.main()
