import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
from common import grid_points
from quality_features import (build_quality_features, ew_sum, feature_groups,
                              fill_cost, quote_path)
from quality_models import HurdleModel, day_weights, fit_variant
from quality_scoring import correlation, paired_summary, score_day
from adaptive_linear import adaptive_predictions
from test_model_v1 import write_market_fixture
from test_multitable_features import book
from run_quality_research import Research
from model_v1_config import model_config_for
import model_v1
from experiments import DayBatch


class QualityFeatureTests(unittest.TestCase):
    def test_dense_quotes_forward_fill_without_future_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'book/BTCUSDT_PERP').mkdir(parents=True)
            frame = book([0, 500, 1000], [100., 101., 103.])
            frame.write_parquet(root/'book/BTCUSDT_PERP/1970-01-01.parquet')
            result = quote_path(root, 'BTCUSDT_PERP', '1970-01-01', 1000, 0)
            np.testing.assert_allclose(result['mid'][:6], [100, 100, 100, 100, 100, 101])
            self.assertEqual(result['quote_age'][4], 400)
            self.assertEqual(result['quote_age'][5], 0)
            self.assertEqual(result['move_run'][-1], 2)

    def test_every_block_is_prefix_invariant_with_all_sources_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = write_market_fixture(root)
            own = pl.read_parquet(root/'book/BTCUSDT_PERP/1970-01-02.parquet')
            selected = [n for names in feature_groups('BTCUSDT_PERP').values() for n in names]
            full = build_quality_features(root, 'BTCUSDT_PERP', '1970-01-02', own, selected)
            cutoff = start+35_000
            for p in root.rglob('1970-01-02.parquet'):
                # Targets must not be needed, even during feature construction.
                if 'targets' in p.parts:
                    p.unlink()
                else:
                    pl.read_parquet(p).filter(pl.col('ts') <= cutoff).write_parquet(p)
            prefix = build_quality_features(root, 'BTCUSDT_PERP', '1970-01-02',
                                             own.filter(pl.col('ts') <= cutoff), selected)
            np.testing.assert_allclose(prefix.select(selected).to_numpy(),
                                       full.filter(pl.col('ts') <= cutoff).select(selected).to_numpy(),
                                       rtol=1e-10, atol=1e-10)
            self.assertTrue(np.isfinite(full.select(selected).to_numpy()).all())

    def test_all_instruments_and_horizons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            for instrument in ('BTCUSDT_PERP', 'ETHUSDT_PERP', 'SOLUSDT_PERP', '1000PEPEUSDT_PERP'):
                own = pl.read_parquet(root/'book'/instrument/'1970-01-02.parquet')
                groups = feature_groups(instrument)
                selected = [n for names in groups.values() for n in names]
                for horizon in (500, 2000, 8000):
                    result = build_quality_features(root, instrument, '1970-01-02', own,
                                                     selected, horizon_ms=horizon)
                    self.assertEqual(result.height, own.height)
                    self.assertEqual(result.columns, ['ts', *selected])
                    p = result['q2_move_probability_2s'].to_numpy()
                    self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_block_selection_does_not_change_feature_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            own = pl.read_parquet(root/'book/BTCUSDT_PERP/1970-01-02.parquet')
            groups = feature_groups('BTCUSDT_PERP')
            names = [n for group in groups.values() for n in group]
            full = build_quality_features(root, 'BTCUSDT_PERP', '1970-01-02', own, names)
            for group in groups.values():
                subset = build_quality_features(root, 'BTCUSDT_PERP', '1970-01-02', own, group)
                np.testing.assert_array_equal(subset.select(group).to_numpy(), full.select(group).to_numpy())

    def test_missing_sources_are_flagged_not_silently_active(self):
        own = book([0, 500])
        names = ['q2_missing_BTCUSD1_SPOT', 'q2_return_100ms_BTCUSD1_SPOT',
                 'q2_trade_missing', 'q2_trade_inactive_2s', 'q2_basis_missing',
                 'q2_fill_incomplete']
        out = build_quality_features('/does-not-exist', 'BTCUSDT_PERP', '1970-01-01', own, names)
        for name in names:
            np.testing.assert_equal(out[name].to_numpy(), 0. if 'return_' in name else 1.)

    def test_fill_cost_respects_actual_edges_and_insufficient_depth(self):
        own = book([0])
        costs, incomplete = fill_cost(own, np.arange(1, 12, dtype=float), 1.)
        np.testing.assert_allclose(costs, 0.)
        self.assertFalse(incomplete[0])
        costs, incomplete = fill_cost(own, np.arange(1, 12, dtype=float), 100_000)
        self.assertTrue(incomplete[0])
        self.assertTrue(np.isnan(costs[0]))

    def test_half_life_and_unknown_names(self):
        state = ew_sum(np.r_[1., np.zeros(10)], 500, 100)
        self.assertAlmostEqual(state[5], .5)
        with self.assertRaises(ValueError):
            build_quality_features('.', 'BTCUSDT_PERP', '1970-01-01', book([0]), ['unknown'])

    def test_adaptive_updates_wait_for_latency_and_match_prefix(self):
        ts = np.arange(30, dtype=np.int64)*500
        quote_ts = np.arange(150, dtype=np.int64)*100
        mid = 100*np.exp(quote_ts*1e-7)
        design = np.ones((len(ts), 1))
        full = adaptive_predictions(ts, design, quote_ts, mid, 500)
        np.testing.assert_equal(full[:2], 0.)  # label at t=0 matures at 510ms
        self.assertGreater(full[2], 0.)
        prefix = adaptive_predictions(ts[:10], design[:10], quote_ts[quote_ts <= ts[9]],
                                      mid[quote_ts <= ts[9]], 500)
        np.testing.assert_allclose(prefix, full[:10], rtol=0, atol=0)


class QualityScoringTests(unittest.TestCase):
    def test_official_grid_zero_fallback_clipping_and_last_row(self):
        grid = grid_points('1970-01-01')
        target = pl.DataFrame({'ts': [0, 500, int(grid[-1])], 'y_500ms': [1., -100., 2.]})
        result = score_day('1970-01-01', target, 'y_500ms', np.array([0, int(grid[-1])]),
                           np.array([1., 2.]), (-2., 2.))
        self.assertEqual(result['n_pairs'], 3)
        self.assertEqual(result['missing_predictions'], 1)
        self.assertAlmostEqual(result['correlation'], correlation([1, 0, 2], [1, -2, 2]))
        with self.assertRaises(ValueError):
            score_day('1970-01-01', target, 'y_500ms', np.array([100]), np.array([1]), (-2, 2))

    def test_nonfinite_prediction_is_zero_and_nan_label_excluded(self):
        target = pl.DataFrame({'ts': [0, 500, 1000], 'y_2s': [1., -1., np.nan]})
        out = score_day('1970-01-01', target, 'y_2s', np.array([0, 500]), np.array([1., np.nan]), (-2, 2))
        self.assertEqual(out['n_pairs'], 2)
        self.assertEqual(out['missing_predictions'], 1)
        self.assertAlmostEqual(out['correlation'], 1.)

    def test_block_bootstrap_is_paired_and_deterministic(self):
        a = [dict(date=f'2026-05-{i:02d}', fold=1, correlation=.3) for i in range(1, 25)]
        b = [dict(**{**r, 'correlation': .2}) for r in a]
        result = paired_summary(a, b)
        np.testing.assert_allclose(result['ci95'], [.1, .1])
        self.assertEqual(result['improved_days'], 24)
        self.assertEqual(result, paired_summary(a, b))
        with self.assertRaises(ValueError):
            paired_summary(a, b[:-1])

    def test_weighted_objective_and_hurdle_prediction(self):
        weights = day_weights(np.array([-1., 1., -2., 2.]), [2, 2])
        self.assertAlmostEqual(weights[0]/weights[2], 4.)
        self.assertAlmostEqual(weights.mean(), 1.)
        X = np.arange(90).reshape(-1, 1)
        y = np.tile([-1., 0., 1.], 30)
        model = HurdleModel(dict(iterations=5, depth=2, verbose=False, thread_count=1,
                                 allow_writing_files=False)).fit(X, y)
        self.assertTrue(np.isfinite(model.predict(X)).all())

    def test_training_variants_return_finite_log_return_units(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(120, 3))
        y = np.where(np.arange(120) % 3 == 0, 0., X[:, 0]*.0001)
        batches = [DayBatch(str(i), np.arange(60), X[i*60:(i+1)*60], y[i*60:(i+1)*60])
                   for i in range(2)]
        params = dict(iterations=5, depth=2, learning_rate=.1, verbose=False,
                      thread_count=1, allow_writing_files=False)
        for variant in ('rmse', 'weighted', 'huber', 'huber_weighted', 'hurdle'):
            model, rows = fit_variant(batches, 2, params, variant, 120, 42)
            prediction = model.predict(X)
            self.assertEqual(rows, 120)
            self.assertTrue(np.isfinite(prediction).all())
            self.assertLess(float(np.max(np.abs(prediction))), .001)


class ResearchIntegrationTests(unittest.TestCase):
    def test_raw_build_pool_fit_score_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            (root/'meta').mkdir()
            pl.DataFrame({'instrument': ['BTCUSDT_PERP']*3,
                          'horizon': ['y_500ms', 'y_2s', 'y_8s'],
                          'lo': [-.001]*3, 'hi': [.001]*3}).write_parquet(root/'meta/target_clip.parquet')
            args = argparse.Namespace(data_dir=tmp, blocks=['move_probability', 'fast_cross'],
                                       threads=1, screen_rows=40)
            original = model_config_for

            def small_config(instrument, horizon):
                config = original(instrument, horizon)
                config['features'] = ['imbalance', 'imbalance_residual']
                config['catboost_params'].update(iterations=4, depth=2, min_data_in_leaf=2)
                return config

            folds = [dict(fold=1, train=['1970-01-02'], valid=['1970-01-03'])]
            with patch('run_quality_research.model_config_for', side_effect=small_config), \
                 patch('run_quality_research.FOLDS', folds):
                research = Research(args)
                names = ['imbalance', 'imbalance_residual', 'q2_move_probability_2s']
                X, y, sizes = research.pool('BTCUSDT_PERP', 'y_2s', folds[0]['train'], names, 500_000, 42)
                cached_X, cached_y, cached_sizes = research.pool('BTCUSDT_PERP', 'y_2s', folds[0]['train'],
                                                               names, 500_000, 42)
                np.testing.assert_array_equal(X, cached_X)
                np.testing.assert_array_equal(y, cached_y)
                self.assertEqual(sizes, cached_sizes)
                scores = research.evaluate('BTCUSDT_PERP', 'y_2s', names, full=True)
                self.assertEqual(len(scores['daily_scores']), 1)
                self.assertTrue(np.isfinite(scores['mean_daily_corr']))
                with patch.object(research, 'pool', side_effect=AssertionError('Unexpected retraining')):
                    self.assertEqual(research.evaluate('BTCUSDT_PERP', 'y_2s', names, full=True), scores)
                    rescored = research.evaluate('BTCUSDT_PERP', 'y_2s', names, full=True,
                                                  metric_clips={1: (-.00002, .00002)})
                    self.assertNotEqual(rescored['id'], scores['id'])
                    self.assertEqual(rescored['metric_clips'], {'1': [-.00002, .00002]})
                    self.assertEqual(research.evaluate('BTCUSDT_PERP', 'y_2s', names, full=True,
                        metric_clips={'1': (-.00002, .00002)}), rescored)
                self.assertTrue(list(research.cache.glob('models/**/*.pkl')))
                self.assertEqual(len(list(research.cache.glob('models/**/*.pkl'))), 1)
                self.assertTrue(list(research.cache.glob('predictions/**/*.parquet')))
                # Exported training and the research cache must use exactly
                # the same feature values, horizon and float32 quantization.
                config = small_config('BTCUSDT_PERP', 'y_2s')
                config.update(features=names, feature_dtype='float32',
                              canonical_training_features=['imbalance', 'imbalance_residual'])
                batches = list(model_v1._batches(root, 'BTCUSDT_PERP', ['1970-01-02'], 'y_2s',
                               research.clips['BTCUSDT_PERP', 'y_2s', ('1970-01-02',)],
                               config=config, training=True))
                np.testing.assert_array_equal(X, batches[0].X)
                np.testing.assert_array_equal(y, batches[0].y)
                from correlation_boosting import sample_training_days
                sampled_X, sampled_y, _ = research.pool('BTCUSDT_PERP', 'y_2s', ['1970-01-02'],
                                                       names, 40, 42)
                production_X, production_y, _ = sample_training_days(batches, 1, 40, 42)
                np.testing.assert_array_equal(sampled_X, production_X)
                np.testing.assert_array_equal(sampled_y, production_y)
                import pickle
                with next(research.cache.glob('models/**/*.pkl')).open('rb') as stream:
                    trained, clip = pickle.load(stream)
                fitted = {'y_2s': model_v1.FittedModel(trained, clip, len(y), tuple(names), config)}
                official = model_v1.score(root, 'BTCUSDT_PERP', ['1970-01-03', '1970-01-03'],
                                           fitted, official=True)
                self.assertEqual(len(official['y_2s']), 1)
                self.assertTrue(np.isfinite(official['y_2s'][0]))
                # A changed label source invalidates the completed result.
                p = root/'targets/BTCUSDT_PERP/1970-01-03.parquet'
                pl.read_parquet(p).with_columns((pl.col('y_2s')*2).alias('y_2s')).write_parquet(p)
                changed = research.evaluate('BTCUSDT_PERP', 'y_2s', names, full=True)
                self.assertNotEqual(scores['data_signature'], changed['data_signature'])
                with self.assertRaises(ValueError):
                    research.observe('BTCUSDT_PERP', '2026-07-15')
                with self.assertRaises(ValueError):
                    research.export()


if __name__ == '__main__':
    unittest.main()
