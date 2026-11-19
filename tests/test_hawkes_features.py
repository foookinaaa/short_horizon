import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from hawkes_features import excitation, load_hawkes_features, GROUPS, WARMUP_MS


def bars(ts, buy, sell):
    return pl.DataFrame({'ts':np.array(ts,dtype='int64'), 'buy_n':np.asarray(buy,dtype=float), 'sell_n':np.asarray(sell,dtype=float),
                         'buy_qty':np.asarray(buy,dtype=float)*2,
                         'sell_qty':np.asarray(sell,dtype=float)*3})


class HawkesFeatureTests(unittest.TestCase):
    def test_kernel_matches_event_sum_and_decay_at_irregular_queries(self):
        ts=np.array([0,100,400,1000],dtype=np.int64)
        marks=np.array([2.,0.,3.,4.]);grid=np.array([0,50,100,450,900,1000,1500])
        for tau in [100,500,10000]:
            expected=np.array([np.sum(marks[ts<=t]*np.exp(-(t-ts[ts<=t])/tau))*1000/tau for t in grid])
            result=excitation(ts,marks,grid,tau,0)
            np.testing.assert_allclose(result,expected,atol=1e-12)
            prefix=excitation(ts,marks,grid[:4],tau,0)
            np.testing.assert_array_equal(prefix,result[:4])

    def test_midnight_warmup_causality_and_no_trade_decay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'trades/BTCUSDT_PERP';folder.mkdir(parents=True)
            start=86_400_000
            bars([start-100],[2],[0]).write_parquet(folder/'1970-01-01.parquet')
            current=bars([start,start+100,start+1000],[0,3,1],[1,0,2])
            path=folder/'1970-01-02.parquet';current.write_parquet(path)
            book=pl.DataFrame({'ts':start+np.arange(10)*500})
            selected=[n for group in GROUPS.values() for n in group]
            records=[]
            full=load_hawkes_features(root,'BTCUSDT_PERP','1970-01-02',book,selected,records)
            prefix=load_hawkes_features(root,'BTCUSDT_PERP','1970-01-02',book.head(2),selected)
            np.testing.assert_allclose(prefix.to_numpy(),full.head(2).to_numpy(),atol=1e-12)
            current.head(2).write_parquet(path)
            truncated=load_hawkes_features(root,'BTCUSDT_PERP','1970-01-02',book.head(2),selected)
            np.testing.assert_allclose(prefix.to_numpy(),truncated.to_numpy(),atol=1e-12)
            # The prior-day buy count remains active, without including the future 100ms buy bar.
            self.assertAlmostEqual(full['hawkes_count_imbalance_100ms'][0],
                                   (2*np.exp(-1)-1)/(2*np.exp(-1)+1))
            self.assertTrue(np.isfinite(full.to_numpy()).all())
            self.assertEqual(len(records),len(selected))
            self.assertGreater(sum(r['missing_rows'] for r in records),0)  # Missing cross markets.

    def test_missing_file_empty_file_and_invalid_active_bars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'trades/BTCUSDT_PERP';folder.mkdir(parents=True)
            selected=GROUPS['btc_count']+GROUPS['btc_volume']
            book=pl.DataFrame({'ts':np.array([0,500,1000,120500],dtype=np.int64)})
            records=[]
            missing=load_hawkes_features(root,'BTCUSDT_PERP','1970-01-01',book,selected,records)
            self.assertEqual(sum(r['missing_rows'] for r in records),len(selected)*len(book))
            np.testing.assert_array_equal(missing.select(selected).to_numpy(),0.)
            path=folder/'1970-01-01.parquet'
            bars([],[],[]).write_parquet(path)
            records=[]
            empty=load_hawkes_features(root,'BTCUSDT_PERP','1970-01-01',book,selected,records)
            self.assertEqual(sum(r['missing_rows'] for r in records),0)
            self.assertTrue(empty.equals(missing))
            bars([0,500],[2,np.nan],[0,1]).write_parquet(path)
            records=[]
            invalid=load_hawkes_features(root,'BTCUSDT_PERP','1970-01-01',book,selected,records)
            self.assertTrue(np.isfinite(invalid.to_numpy()).all())
            self.assertEqual(records[0]['missing_rows'],3)  # Through and including the 120s cutoff.
            zero=load_hawkes_features(root,'BTCUSDT_PERP','1970-01-01',book.head(0),selected)
            self.assertEqual(zero.shape,(0,len(selected)+1))

    def test_invalid_grid_and_names(self):
        with self.assertRaises(ValueError):
            excitation(np.array([0,50]),np.ones(2),np.array([100]),500,0)
        with self.assertRaises(ValueError):
            excitation(np.array([0]),np.array([-1]),np.array([100]),500,0)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_hawkes_features(tmp,'BTCUSDT_PERP','1970-01-01',pl.DataFrame({'ts':[0]}),['unknown'])


if __name__=='__main__':unittest.main()
