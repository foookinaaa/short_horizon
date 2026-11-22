import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from btc_2s_features import (BASELINE_FEATURES, CANDIDATE_FEATURES, KALMAN_PARAMS,
                             build_core_features, build_feature_table)
from book_activity_features import build_activity_features
from kalman import filter_imbalance
from regime_features import build_regime_features
from test_model_v1 import write_market_fixture
import run_btc_2s_feature_search as search
from btc_2s_interactions import INTERACTIONS, required_inputs, select_matrix, add_interactions


class Btc2sFeaturesTests(unittest.TestCase):
    def test_original_notebook_core_values_are_preserved(self):
        path=Path(__file__).resolve().parents[1]/'src/short_horizon/notebooks/btc/2s/btc_2_boost_v7.ipynb'
        notebook=json.loads(path.read_text())
        code=next(''.join(c['source']) for c in notebook['cells'] if 'def build_features(' in ''.join(c['source']))
        function=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='build_features')
        namespace=dict(np=np,pl=pl,filter_imbalance=filter_imbalance,
                       build_regime_features=build_regime_features,build_activity_features=build_activity_features,
                       KALMAN_PARAMS=KALMAN_PARAMS,REGIME_WINDOW_MS=60_000,REGIME_MIN_RETURNS=100,
                       GRID_STEP_MS=500,ACTIVITY_WINDOW_MS=60_000,ACTIVITY_MIN_PAIRS=100,
                       STABILITY_WINDOW_MS=5_000,STABILITY_MIN_OBSERVATIONS=8)
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(path),'exec'),namespace)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_market_fixture(root)
            book=pl.read_parquet(root/'book/BTCUSDT_PERP/1970-01-02.parquet')
            actual=build_core_features(book)
            expected=namespace['build_features'](book)
            self.assertEqual(actual.columns,expected.columns)
            np.testing.assert_array_equal(actual.to_numpy(),expected.to_numpy())

    def test_catalogue_is_causal_and_cannot_read_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);start=write_market_fixture(root)
            path=root/'book/BTCUSDT_PERP/1970-01-02.parquet'
            book=pl.read_parquet(path)
            full=build_feature_table(root,'1970-01-02',book,CANDIDATE_FEATURES)
            # Change both future source observations and targets. Earlier inputs must stay identical.
            for table in ('book','bbo','trades'):
                for file in (root/table).glob('*/1970-01-02.parquet'):
                    frame=pl.read_parquet(file)
                    frame.filter(pl.col('ts')<=start+9_500).write_parquet(file)
            target=root/'targets/BTCUSDT_PERP/1970-01-02.parquet'
            pl.DataFrame({'irrelevant':[999.]}).write_parquet(target)
            prefix=build_feature_table(root,'1970-01-02',book.head(20),CANDIDATE_FEATURES)
            np.testing.assert_allclose(prefix.to_numpy(),full.head(20).to_numpy(),atol=1e-10,equal_nan=True)
            baseline=build_feature_table(root,'1970-01-02',book.head(20),BASELINE_FEATURES)
            np.testing.assert_array_equal(baseline.to_numpy(),prefix.select('ts',*BASELINE_FEATURES).to_numpy())
            empty=build_feature_table(root,'1970-01-02',book.head(0),BASELINE_FEATURES)
            self.assertEqual(empty.shape,(0,len(BASELINE_FEATURES)+1))

    def test_cache_invalidates_changed_sources_and_never_returns_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_market_fixture(root)
            path=root/'book/BTCUSDT_PERP/1970-01-02.parquet'
            book=pl.read_parquet(path)
            with patch.object(search,'DATA',root), patch.object(search,'CACHE',root/'cache'):
                search.cache_day('1970-01-02')
                cached=search.cached_feature_table(root,'1970-01-02',book,BASELINE_FEATURES)
                self.assertEqual(cached.columns,['ts',*BASELINE_FEATURES])
                expected=build_feature_table(root,'1970-01-02',book,BASELINE_FEATURES)
                extended=search.cached_feature_table(root,'1970-01-02',book,
                                                     [*BASELINE_FEATURES,*INTERACTIONS])
                expected_inputs=build_feature_table(root,'1970-01-02',book,
                                                    required_inputs([*BASELINE_FEATURES,*INTERACTIONS]))
                expected_extended=add_interactions(expected_inputs,[*BASELINE_FEATURES,*INTERACTIONS])
                np.testing.assert_array_equal(extended.select(list(INTERACTIONS)).to_numpy(),
                                               expected_extended.select(list(INTERACTIONS)).to_numpy())
                np.testing.assert_array_equal(cached.select(BASELINE_FEATURES).to_numpy(),
                                               expected.select(BASELINE_FEATURES).to_numpy().astype(np.float32))
                # A different filter must not silently reuse the cached q=0.1 states.
                params={**KALMAN_PARAMS,'q':.3}
                changed=search.cached_feature_table(root,'1970-01-02',book,BASELINE_FEATURES,params)
                np.testing.assert_array_equal(changed.to_numpy(),build_feature_table(
                    root,'1970-01-02',book,BASELINE_FEATURES,params).to_numpy())
                book=book.with_columns((pl.col('bid_qty')*2).alias('bid_qty'))
                book.write_parquet(path)
                changed=search.cached_feature_table(root,'1970-01-02',book,BASELINE_FEATURES)
                expected=build_feature_table(root,'1970-01-02',book,BASELINE_FEATURES)
                np.testing.assert_array_equal(changed.to_numpy(),expected.to_numpy())
                self.assertNotEqual(changed['imbalance'][0],cached['imbalance'][0])

    def test_pressure_interactions_match_numpy_and_preserve_missing_values(self):
        names=required_inputs(INTERACTIONS)
        self.assertTrue(set(names)<=set(CANDIDATE_FEATURES))
        values=np.arange(1,1+3*len(names),dtype=np.float32).reshape(3,-1)/7
        values[1,names.index('volatility_60s_bps')]=np.nan
        frame=pl.DataFrame({'ts':[0,500,1000],**{f:values[:,i] for i,f in enumerate(names)}})
        selected=list(INTERACTIONS)
        actual=add_interactions(frame,selected).select(selected).to_numpy()
        matrix=select_matrix(values,names,selected)
        np.testing.assert_array_equal(actual,matrix)
        for i,(name,(a,b)) in enumerate(INTERACTIONS.items()):
            expected=(values[:,names.index(a)].astype(float)*values[:,names.index(b)].astype(float)).astype(np.float32)
            np.testing.assert_array_equal(actual[:,i],expected)

    def test_search_refuses_test_dates(self):
        with self.assertRaises(ValueError):
            search.cache_day('2026-07-15')

    def test_unknown_or_duplicate_selections_are_rejected(self):
        for selected in ([],['unknown'],['imbalance','imbalance']):
            with self.assertRaises(ValueError):
                build_feature_table('missing','1970-01-01',pl.DataFrame(),selected)


if __name__=='__main__':unittest.main()
