"""SOL semantics and causal source handling for notebook feature research."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import polars as pl

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from sol_500ms_features import (build_feature_table,CANDIDATE_FEATURES,sol_features)
from sol_500ms_search import Search, source_signature
from test_model_v1 import write_market_fixture
from hawkes_features import load_hawkes_features


class SolFeaturesTests(unittest.TestCase):
    def test_sol_basis_uses_sol_prices_and_backward_valid_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            start=write_market_fixture(root)
            book=pl.read_parquet(root/'book/SOLUSDT_PERP/1970-01-02.parquet')
            for venue in ('SOLUSDT_SPOT','SOLUSDC_SPOT','SOLFDUSD_SPOT'):
                folder=root/'book'/venue
                folder.mkdir(exist_ok=True)
                book.with_columns((pl.col('bid_px')*1.001).alias('bid_px'),
                                  (pl.col('ask_px')*1.001).alias('ask_px')).write_parquet(folder/'1970-01-02.parquet')
            names=['spot_basis_bps_SOLUSDT_SPOT','spot_basis_bps_SOLUSDC_SPOT',
                   'spot_basis_bps_SOLFDUSD_SPOT']
            actual=build_feature_table(root,'1970-01-02',book,names)
            np.testing.assert_allclose(actual[names[0]],np.log(1.001)*1e4,atol=1e-10)
            np.testing.assert_allclose(actual[names[1]],np.log(1.001*1.0001)*1e4,atol=1e-10)
            np.testing.assert_allclose(actual[names[2]],np.log(1.001*.9999)*1e4,atol=1e-10)
            stable=root/'stable/1970-01-02.parquet'
            # A future rate must never be used for an earlier SOL quote.
            previous=root/'stable/1970-01-01.parquet'
            pl.read_parquet(previous).head(0).write_parquet(previous)
            pl.read_parquet(stable).filter(pl.col('ts')>start).write_parquet(stable)
            actual=build_feature_table(root,'1970-01-02',book.head(1),names)
            self.assertEqual(actual[names[1]][0],0.)
            self.assertEqual(actual[names[2]][0],0.)

    def test_all_candidates_are_causal_and_hawkes_use_sol_as_own_market(self):
        self.assertEqual(len(CANDIDATE_FEATURES),len(set(CANDIDATE_FEATURES)))
        self.assertFalse(any(n.endswith('_SOLUSDT_PERP') for n in CANDIDATE_FEATURES))
        self.assertNotIn('spot_basis_bps_BTCUSDC_SPOT',CANDIDATE_FEATURES)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            start=write_market_fixture(root)
            book=pl.read_parquet(root/'book/SOLUSDT_PERP/1970-01-02.parquet')
            full=build_feature_table(root,'1970-01-02',book.reverse(),CANDIDATE_FEATURES)
            name='hawkes_count_imbalance_100ms'
            expected=load_hawkes_features(root,'SOLUSDT_PERP','1970-01-02',book,[name])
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


    def test_relative_returns_use_btc_and_sol_prices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            book = pl.read_parquet(root/'book/SOLUSDT_PERP/1970-01-02.parquet')
            btc = pl.read_parquet(root/'book/BTCUSDT_PERP/1970-01-02.parquet')
            own = ((book['bid_px']+book['ask_px'])/2).to_numpy()
            other = ((btc['bid_px']+btc['ask_px'])/2).to_numpy()
            name = 'relative_return_btc_sol_2s_bps'
            actual = build_feature_table(root,'1970-01-02',book,[name])
            expected = 10_000*(np.log(other[4:]/other[:-4])-np.log(own[4:]/own[:-4]))
            np.testing.assert_allclose(actual[name].to_numpy()[4:],expected,atol=1e-10)

    def test_observation_cache_has_no_targets_and_checks_sources(self):
        from unittest.mock import patch
        import sol_500ms_search as research
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            search = object.__new__(Search)
            search.cache = root/'cache'
            search.cache.mkdir()
            with patch.object(research,'DATA',root):
                first = search.observations('1970-01-02',['imbalance','imbalance_residual'])
                cached = search.observations('1970-01-02',['imbalance','imbalance_residual'])
                self.assertTrue(first.equals(cached))
                columns = pl.read_parquet_schema(search.cache/'observations/1970-01-02.parquet')
                self.assertFalse(any(n.startswith('y_') for n in columns))
                path = root/'book/SOLUSDT_PERP/1970-01-02.parquet'
                pl.read_parquet(path).with_columns((pl.col('bid_qty')+1).alias('bid_qty')).write_parquet(path)
                changed = search.observations('1970-01-02',['imbalance','imbalance_residual'])
                self.assertNotEqual(first['imbalance'][0],changed['imbalance'][0])

    def test_only_500ms_target_is_read_and_boundary_is_purged(self):
        from unittest.mock import patch
        import sol_500ms_search as research
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'targets/SOLUSDT_PERP'
            folder.mkdir(parents=True)
            pl.DataFrame({'ts':[9000,9500,9750], 'y_500ms':[.01,.02,.03],
                          'y_2s':[-1.,-1.,-1.]}).write_parquet(folder/'1970-01-01.parquet')
            search = object.__new__(Search)
            search.observations = lambda *_: pl.DataFrame({'ts':[9000,9500,9750],'imbalance':[0.,.1,.2]})
            with patch.object(research,'DATA',root):
                ts, X, y = search.day('1970-01-01',['imbalance'],(-.5,.5),10000)
            np.testing.assert_array_equal(ts,[9000])
            np.testing.assert_allclose(y,[.01])


if __name__=='__main__':
    unittest.main()
