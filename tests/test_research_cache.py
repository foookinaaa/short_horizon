from pathlib import Path
import argparse
import sys,tempfile,unittest
from unittest.mock import patch
import polars as pl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from run_quality_research import Research
from test_multitable_features import book


class ResearchCacheTests(unittest.TestCase):
    def test_observation_cache_hits_and_invalidates_without_caching_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);calls=[]
            def loader(root,instrument,day,book,features,config):
                calls.append(day)
                return pl.DataFrame({'ts':book['ts'], **{f: [1.]*book.height for f in features}})
            args=argparse.Namespace(data_dir=tmp,blocks=[])
            cached=Research(args)
            folder=root/'book/BTCUSDT_PERP';folder.mkdir(parents=True)
            source=folder/'1970-01-01.parquet'
            book([0,500]).write_parquet(source)
            with patch('run_quality_research.build_market_features',side_effect=loader):
                a=pl.read_parquet(cached.observe('BTCUSDT_PERP','1970-01-01'))
                b=pl.read_parquet(cached.observe('BTCUSDT_PERP','1970-01-01'))
                self.assertTrue(a.equals(b));self.assertEqual(len(calls),1)
                self.assertFalse(any(n.startswith('y_') for n in a.columns))
                book([0]).write_parquet(source)
                cached.observe('BTCUSDT_PERP','1970-01-01')
                self.assertEqual(len(calls),2)
                folder=root/'bbo/BTCUSDT_PERP';folder.mkdir(parents=True)
                (folder/'1970-01-01.parquet').write_text('changed source signature')
                cached.observe('BTCUSDT_PERP','1970-01-01')
                self.assertEqual(len(calls),3)


if __name__=='__main__':unittest.main()
