"""ETH semantics and causal source handling for notebook feature research."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import polars as pl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from eth_500ms_features import (build_feature_table,CANDIDATE_FEATURES,eth_features)
from eth_500ms_search import Search, source_signature
from test_model_v1 import write_market_fixture
from hawkes_features import load_hawkes_features


class EthFeaturesTests(unittest.TestCase):
    def test_eth_basis_uses_eth_prices_and_backward_valid_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            start=write_market_fixture(root)
            book=pl.read_parquet(root/'book/ETHUSDT_PERP/1970-01-02.parquet')
            for venue in ('ETHUSDT_SPOT','ETHUSDC_SPOT','ETHFDUSD_SPOT'):
                folder=root/'book'/venue
                folder.mkdir(exist_ok=True)
                book.with_columns((pl.col('bid_px')*1.001).alias('bid_px'),
                                  (pl.col('ask_px')*1.001).alias('ask_px')).write_parquet(folder/'1970-01-02.parquet')
            names=['spot_basis_bps_ETHUSDT_SPOT','spot_basis_bps_ETHUSDC_SPOT',
                   'spot_basis_bps_ETHFDUSD_SPOT']
            actual=build_feature_table(root,'1970-01-02',book,names)
            np.testing.assert_allclose(actual[names[0]],np.log(1.001)*1e4,atol=1e-10)
            np.testing.assert_allclose(actual[names[1]],np.log(1.001*1.0001)*1e4,atol=1e-10)
            np.testing.assert_allclose(actual[names[2]],np.log(1.001*.9999)*1e4,atol=1e-10)
            stable=root/'stable/1970-01-02.parquet'
            # A future rate must never be used for an earlier ETH quote.
            previous=root/'stable/1970-01-01.parquet'
            pl.read_parquet(previous).head(0).write_parquet(previous)
            pl.read_parquet(stable).filter(pl.col('ts')>start).write_parquet(stable)
            actual=build_feature_table(root,'1970-01-02',book.head(1),names)
            self.assertEqual(actual[names[1]][0],0.)
            self.assertEqual(actual[names[2]][0],0.)

    def test_all_candidates_are_causal_and_hawkes_use_eth_as_own_market(self):
        self.assertEqual(len(CANDIDATE_FEATURES),len(set(CANDIDATE_FEATURES)))
        self.assertFalse(any(n.endswith('_ETHUSDT_PERP') for n in CANDIDATE_FEATURES))
        self.assertNotIn('spot_basis_bps_BTCUSDC_SPOT',CANDIDATE_FEATURES)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            start=write_market_fixture(root)
            book=pl.read_parquet(root/'book/ETHUSDT_PERP/1970-01-02.parquet')
            full=build_feature_table(root,'1970-01-02',book.reverse(),CANDIDATE_FEATURES)
            name='hawkes_count_imbalance_100ms'
            expected=load_hawkes_features(root,'ETHUSDT_PERP','1970-01-02',book,[name])
            np.testing.assert_array_equal(full[name],expected[name])
            for table in ('book','bbo','trades'):
                for path in (root/table).glob('*/1970-01-02.parquet'):
                    pl.read_parquet(path).filter(pl.col('ts')<=start+39*500).write_parquet(path)
            stable=root/'stable/1970-01-02.parquet'
            pl.read_parquet(stable).filter(pl.col('ts')<=start+39*500).write_parquet(stable)
            prefix=build_feature_table(root,'1970-01-02',book.head(40),CANDIDATE_FEATURES)
            np.testing.assert_allclose(prefix.to_numpy(),full.head(40).to_numpy(),atol=1e-10)
            empty=build_feature_table(root,'1970-01-02',book.head(0),CANDIDATE_FEATURES)
            self.assertEqual(empty.shape,(0,len(CANDIDATE_FEATURES)+1))

    def test_research_refuses_test_sources(self):
        with self.assertRaises(ValueError):
            source_signature('2026-07-15')
        # The date guard runs before any files are loaded or a Search is initialized.
        with self.assertRaises(ValueError):
            Search.observations(None,'2026-07-15',['imbalance'])


if __name__=='__main__':
    unittest.main()
