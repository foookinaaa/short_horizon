from pathlib import Path
import sys,tempfile,unittest
import polars as pl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from run_v10_validation import cached_loader


class ResearchCacheTests(unittest.TestCase):
    def test_observation_cache_hits_and_invalidates_without_caching_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);calls=[]
            def loader(root,instrument,day,book,extra,research,history,records):
                calls.append(day)
                records.append({'date':day,'feature':'f','rows':book.height,'missing_rows':0})
                return pl.DataFrame({'ts':book['ts'],'f':[1.]*book.height})
            cached=cached_loader(loader,root/'cache')
            book=pl.DataFrame({'ts':[0,500]});records=[]
            a=cached(root,'BTCUSDT_PERP','1970-01-01',book,[],['f'],coverage_records=records)
            b=cached(root,'BTCUSDT_PERP','1970-01-01',book,[],['f'],coverage_records=records)
            self.assertTrue(a.equals(b));self.assertEqual(len(calls),1);self.assertEqual(len(records),2)
            cached(root,'BTCUSDT_PERP','1970-01-01',book.head(1),[],['f'])
            self.assertEqual(len(calls),2)
            folder=root/'bbo/BTCUSDT_PERP';folder.mkdir(parents=True)
            (folder/'1970-01-01.parquet').write_text('changed source')
            cached(root,'BTCUSDT_PERP','1970-01-01',book,[],['f'])
            self.assertEqual(len(calls),3)
            cached(root,'BTCUSDT_PERP','1970-01-01',book,[],['g'])
            self.assertEqual(len(calls),4)


if __name__=='__main__':unittest.main()
