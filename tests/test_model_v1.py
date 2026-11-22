from pathlib import Path
import ast
import datetime as dt
import json
import tempfile
import sys
import unittest
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
import model_v1
from kalman import filter_imbalance
from test_multitable_features import book as sample_book


def notebook_namespace(horizon="y_500ms"):
    """Execute only v12 config and feature functions, never fitting notebook models."""
    relative = ('500ms/btc_500_boost_v12.ipynb' if horizon == 'y_500ms'
                else '2s/btc_2_boost_v12.ipynb')
    path = Path(__file__).resolve().parents[1] / 'src/short_horizon/notebooks/btc' / relative
    notebook = json.loads(path.read_text())
    namespace = {name: getattr(model_v1, name) for name in (
        'filter_imbalance', 'build_regime_features', 'build_activity_features',
        'load_market_history', 'load_cross_features', 'load_research_pack',
        'load_hawkes_features', 'iter_batches')}
    namespace.update(np=np, pl=pl, dt=dt)
    wanted = {'FEATURES', 'KALMAN_PARAMS', 'CATBOOST_PARAMS', 'REGIME_WINDOW_MS',
              'REGIME_MIN_RETURNS', 'ACTIVITY_WINDOW_MS', 'ACTIVITY_MIN_PAIRS',
              'STABILITY_WINDOW_MS', 'STABILITY_MIN_OBSERVATIONS', 'GRID_STEP_MS',
              'TARGET', 'INSTRUMENT'}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        nodes = []
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id in wanted for t in node.targets):
                nodes.append(node)
            if isinstance(node, ast.FunctionDef) and node.name in {'build_features', 'batches'}:
                nodes.append(node)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    names = namespace['FEATURES']
    namespace.update(
        BOOK_COLUMNS=model_v1.BOOK_COLUMNS,
        EXTRA_FEATURES=[f for f in names if f in model_v1.EXTRA_FEATURE_METADATA],
        RESEARCH_FEATURES=[f for f in names if f in model_v1.RESEARCH_FEATURE_METADATA],
        HAWKES_FEATURES=[f for f in names if f in model_v1.HAWKES_FEATURE_METADATA],
        CROSS_INSTRUMENTS=['ETHUSDT_PERP', 'SOLUSDT_PERP', '1000PEPEUSDT_PERP'],
        CROSS_FEATURES=[f for f in names if f.startswith(('imbalance_', 'return_500ms_bps_', 'imbalance_change_500ms_'))
                        and any(f.endswith('_'+m) for m in model_v1.TARGET_INSTRUMENTS)],
    )
    return namespace


def write_market_fixture(root):
    """Distinct books/trades for every market, including history across midnight."""
    start = 86_400_000
    for index, instrument in enumerate(model_v1.TARGET_INSTRUMENTS):
        for day, offset, length in [('1970-01-01', -121, 121),
                                    ('1970-01-02', 0, 160), ('1970-01-03', 0, 160)]:
            day_start = start if day != '1970-01-03' else 2*start
            ts = day_start + np.arange(offset, offset+length)*500
            phase = np.arange(length) + index*3
            mid = 100 + index*20 + .1*np.sin(phase/7) + .001*phase
            frame = sample_book(ts, mid).with_columns(
                pl.Series('bid_qty', 2+index+.5*np.sin(phase/5)),
                pl.Series('ask_qty', 1+.3*np.cos(phase/4)),
                pl.Series('bid_v01', 3+index+.4*np.sin(phase/3)))
            for table in ('book', 'bbo', 'trades', 'targets'):
                (root/table/instrument).mkdir(parents=True, exist_ok=True)
            frame.write_parquet(root/'book'/instrument/f'{day}.parquet')
            # An observed quote 100ms before every book row, different from that row.
            frame.select('ts', 'bid_px', 'ask_px', 'bid_qty', 'ask_qty').with_columns(
                (pl.col('ts')-100).alias('ts'),
                (pl.col('bid_px')-.01).alias('bid_px'),
                (pl.col('ask_px')-.01).alias('ask_px'),
            ).write_parquet(root/'bbo'/instrument/f'{day}.parquet')
            buy = (1+index+.2*np.sin(phase/3)).astype(float)
            sell = (.7+.1*np.cos(phase/4)).astype(float)
            trades = pl.DataFrame({
                'ts': ts, 'buy_qty': buy, 'sell_qty': sell,
                'buy_vwap': mid+.1, 'sell_vwap': mid-.1,
                'buy_n': 1+index+np.arange(length)%4, 'sell_n': 1+np.arange(length)%3,
                'buy_max_qty': buy*.5, 'sell_max_qty': sell*.5,
            })
            trades.write_parquet(root/'trades'/instrument/f'{day}.parquet')
            pl.DataFrame({'ts': ts, **{h: .0001*np.sin(phase/5+j)
                                      for j,h in enumerate(model_v1.HORIZONS)}}).write_parquet(
                root/'targets'/instrument/f'{day}.parquet')
    venues = ('BTCUSDT_SPOT', 'BTCUSDC_SPOT', 'BTCFDUSD_SPOT',
              'BTCUSD1_SPOT', 'ETHUSD1_SPOT', 'SOLUSDT_SPOT')
    for index, venue in enumerate(venues):
        (root/'book'/venue).mkdir(parents=True, exist_ok=True)
        for day in ('1970-01-01', '1970-01-02', '1970-01-03'):
            source = pl.read_parquet(root/'book'/'BTCUSDT_PERP'/f'{day}.parquet')
            source.with_columns(
                (pl.col('bid_px')*(1+index*.001)).alias('bid_px'),
                (pl.col('ask_px')*(1+index*.001)).alias('ask_px'),
                (pl.col('bid_qty')+index*.2).alias('bid_qty'),
            ).write_parquet(root/'book'/venue/f'{day}.parquet')
    (root/'stable').mkdir(exist_ok=True)
    for day in ('1970-01-01', '1970-01-02', '1970-01-03'):
        ts = pl.read_parquet(root/'book'/'BTCUSDT_PERP'/f'{day}.parquet')['ts']
        pl.concat([pl.DataFrame({'ts': ts, 'pair': [pair]*len(ts),
                                'bid_px': [rate-.00001]*len(ts),
                                'ask_px': [rate+.00001]*len(ts), 'stale_ms': [0]*len(ts)})
                   for pair, rate in [('USDCUSDT', 1.0001), ('FDUSDUSDT', .9999)]]).write_parquet(
                       root/'stable'/f'{day}.parquet')
    return start


class ModelV1Tests(unittest.TestCase):
    def test_notebook_features_and_settings(self):
        book = pl.DataFrame({"ts": [0, 500, 1_000, 1_500],
                             "bid_qty": [3., 1., 0., np.nan], "ask_qty": [1., 3., 0., 1.],
                             "bid_px": [100.]*4, "ask_px": [101.]*4})
        features = model_v1.build_features(book)
        self.assertEqual(features.columns, ["ts", *model_v1.BASE_FEATURES])
        x = np.array([.5, -.5, 0., 0.])
        filtered, residual = filter_imbalance(book["ts"].to_numpy(), x, **model_v1.KALMAN_PARAMS)
        np.testing.assert_array_equal(features.select(model_v1.BASE_FEATURES[:3]).to_numpy(),
                                      np.column_stack((x, filtered, residual)))
        self.assertTrue(np.isnan(features.select(model_v1.BASE_FEATURES[3:]).to_numpy()).all())
        notebook = notebook_namespace()
        self.assertEqual(model_v1.FEATURES, tuple(notebook['FEATURES']))
        self.assertEqual(model_v1.KALMAN_PARAMS, notebook['KALMAN_PARAMS'])
        self.assertEqual(model_v1.make_model().get_params(), notebook['CATBOOST_PARAMS'])
        self.assertEqual(model_v1.make_model(seed=7, threads=2).get_params()["random_seed"], 7)
        self.assertEqual(model_v1.make_model(seed=7, threads=2).get_params()["thread_count"], 2)

    def test_features_are_causal_sorted_and_reset_for_each_day(self):
        rng = np.random.default_rng(42)
        book = pl.DataFrame({"ts": np.arange(100)*500,
                             "bid_qty": rng.uniform(.1, 10, 100),
                             "ask_qty": rng.uniform(.1, 10, 100),
                             "bid_px": np.full(100,100.), "ask_px": np.full(100,101.)})
        full = model_v1.build_features(book.reverse())
        prefix = model_v1.build_features(book.filter(pl.col("ts") <= 10_000).reverse())
        self.assertTrue(prefix.equals(full.filter(pl.col("ts") <= 10_000)))
        restarted = model_v1.build_features(book.slice(50))
        self.assertEqual(restarted["imbalance_kalman"][0], restarted["imbalance"][0])
        self.assertEqual(restarted["imbalance_residual"][0], 0.)

    def test_features_handle_an_empty_book(self):
        book = pl.DataFrame(schema={"ts": pl.Int64, "bid_qty": pl.Float64, "ask_qty": pl.Float64,
                                    "bid_px": pl.Float64, "ask_px": pl.Float64})
        self.assertEqual(model_v1.build_features(book).shape, (0, 6))

    def test_feature_selection_excludes_self_and_preserves_reference_markets(self):
        for instrument in model_v1.TARGET_INSTRUMENTS:
            features = model_v1.features_for(instrument)
            self.assertEqual(features[:5], model_v1.BASE_FEATURES)
            self.assertEqual(len(features), 31)
            self.assertEqual(len(features), len(set(features)))
            self.assertFalse(any(name.endswith(f'_{instrument}') for name in features))
            self.assertNotIn('imbalance_cubic', features)
            self.assertNotIn('imbalance_fifth', features)
            for other in model_v1.TARGET_INSTRUMENTS:
                self.assertEqual(f'imbalance_{other}' in features, other != instrument)
            reference = 'BTCUSDT_PERP' if instrument == 'ETHUSDT_PERP' else 'ETHUSDT_PERP'
            self.assertIn(f'return_500ms_bps_{reference}', features)
            self.assertIn(f'hawkes_count_imbalance_500ms_{reference}', features)
            self.assertIn(f'hawkes_log_trade_rate_500ms_{reference}', features)
            self.assertFalse(any(name.startswith('imbalance_change_') for name in features))

    def test_fit_routes_each_horizon_and_its_training_clip(self):
        clips = [(-1., 1.), (-2., 2.), (-3., 3.)]
        models = [object(), object(), object()]
        with patch.object(model_v1, "estimate_clip", side_effect=clips) as estimate, \
             patch.object(model_v1, "_batches", return_value=iter(())) as batches, \
             patch.object(model_v1, "fit_model", side_effect=[(m, 99) for m in models]):
            fitted = model_v1.fit("data", "BTCUSDT_PERP", ("2025-09-15", "2025-09-16"))
        self.assertEqual(list(fitted), model_v1.HORIZONS)
        for j, h in enumerate(model_v1.HORIZONS):
            self.assertIs(fitted[h].model, models[j])
            self.assertEqual(fitted[h].clip, clips[j])
            self.assertEqual(fitted[h].fit_rows, 99)
            self.assertEqual(fitted[h].features, model_v1.features_for('BTCUSDT_PERP', h))
            self.assertEqual(estimate.call_args_list[j].args[3], h)
            self.assertEqual(batches.call_args_list[j].args[-2:], (h, clips[j]))

    def test_score_uses_models_and_their_clips_and_filters_undefined_days(self):
        fitted = {"y_500ms": model_v1.FittedModel(object(), (-.1, .1), 50)}
        daily = pl.DataFrame({"date": ["a", "b", "c"], "n_pairs": [10_000]*3,
                              "correlation": [.25, np.nan, 0.]})
        with patch.object(model_v1, "_batches", return_value=iter(())) as batches, \
             patch.object(model_v1, "evaluate_model", return_value=daily) as evaluate:
            scored = model_v1.score("data", "BTCUSDT_PERP", ("2026-07-15", "2026-07-16"), fitted)
        self.assertEqual(scored, {"y_500ms": [.25, 0.]})
        self.assertEqual(batches.call_args.args[-2:], ("y_500ms", (-.1, .1)))
        self.assertIs(evaluate.call_args.args[0], fitted["y_500ms"].model)
        self.assertEqual(evaluate.call_args.kwargs["min_pairs"], 10_000)

    def test_score_preserves_fitted_feature_selection(self):
        fitted = {'y_500ms': model_v1.FittedModel(object(), (-.1,.1), 50, ('imbalance',))}
        daily = pl.DataFrame({'correlation':[.25]})
        with patch.object(model_v1,'_batches',return_value=iter(())) as batches, \
             patch.object(model_v1,'evaluate_model',return_value=daily):
            model_v1.score('data','BTCUSDT_PERP',('2026-07-15','2026-07-16'),fitted)
        self.assertEqual(batches.call_args.kwargs['features'], ('imbalance',))


    def test_complete_btc_batches_match_final_notebook(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            namespace = notebook_namespace()
            namespace['DATA_DIR'] = root
            expected = list(namespace['batches'](['1970-01-02'], (-1., 1.)))
            actual = list(model_v1._batches(root, 'BTCUSDT_PERP', ['1970-01-02'], 'y_500ms', (-1., 1.)))
            self.assertEqual(len(actual), 1)
            self.assertEqual(len(actual[0].y), 160)  # Midnight history avoids dropping warm-up rows.
            np.testing.assert_array_equal(actual[0].ts, expected[0].ts)
            np.testing.assert_array_equal(actual[0].X, expected[0].X)
            np.testing.assert_array_equal(actual[0].y, expected[0].y)

    def test_btc_2s_matches_notebook_features_params_and_batches(self):
        namespace = notebook_namespace('y_2s')
        config = model_v1.model_config_for('BTCUSDT_PERP', 'y_2s')
        self.assertEqual(len(config['features']), 41)
        self.assertEqual(config['features'], tuple(namespace['FEATURES']))
        self.assertEqual(config['catboost_params'], namespace['CATBOOST_PARAMS'])
        self.assertEqual(config['kalman_params'], namespace['KALMAN_PARAMS'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            namespace['DATA_DIR'] = root
            expected = list(namespace['batches'](['1970-01-02'], (-1., 1.)))
            actual = list(model_v1._batches(root, 'BTCUSDT_PERP', ['1970-01-02'],
                                            'y_2s', (-1., 1.)))
            self.assertEqual(len(actual), 1)
            self.assertEqual(actual[0].X.shape, (160, 41))
            np.testing.assert_array_equal(actual[0].ts, expected[0].ts)
            np.testing.assert_array_equal(actual[0].X, expected[0].X)
            np.testing.assert_array_equal(actual[0].y, expected[0].y)
            for feature in ('spot_basis_bps_BTCUSDC_SPOT', 'spot_basis_bps_BTCFDUSD_SPOT',
                            'venue_return_500ms_bps_ETHUSD1_SPOT'):
                self.assertTrue(np.any(actual[0].X[:, config['features'].index(feature)] != 0))

    def test_only_btc_2s_changes_and_configs_are_independent(self):
        for instrument in model_v1.TARGET_INSTRUMENTS:
            for horizon in model_v1.HORIZONS:
                if (instrument, horizon) == ('BTCUSDT_PERP', 'y_2s'):
                    continue
                config = model_v1.model_config_for(instrument, horizon)
                self.assertEqual(config['features'], model_v1.features_for(instrument))
                self.assertEqual(config['catboost_params'], model_v1.CATBOOST_PARAMS)
                self.assertEqual(config['kalman_params'], model_v1.KALMAN_PARAMS)
        first = model_v1.MODEL_CONFIGS['ETHUSDT_PERP']['y_2s']
        other = model_v1.MODEL_CONFIGS['ETHUSDT_PERP']['y_8s']
        self.assertIsNot(first['catboost_params'], other['catboost_params'])
        self.assertIsNot(first['kalman_params'], other['kalman_params'])
        snapshot = model_v1.model_config_for('ETHUSDT_PERP', 'y_2s')
        snapshot['catboost_params']['depth'] = 2
        self.assertEqual(first['catboost_params']['depth'], 7)

    def test_custom_config_and_fitted_preprocessing_survive_config_edits(self):
        config = model_v1.MODEL_CONFIGS['ETHUSDT_PERP']['y_2s']
        custom = dict(features=('imbalance', 'imbalance_fifth'),
                      catboost_params={**config['catboost_params'], 'depth': 3,
                                       'random_seed': 17, 'thread_count': 2},
                      kalman_params={**config['kalman_params'], 'q': .7})
        with patch.dict(config, custom), \
             patch.object(model_v1, 'estimate_clip', return_value=(-1., 1.)), \
             patch.object(model_v1, '_batches', return_value=iter(())), \
             patch.object(model_v1, 'fit_model', side_effect=lambda model, *a, **kw: (model, 50)) as fit:
            fitted = model_v1.fit('data', 'ETHUSDT_PERP', ('1970-01-02', '1970-01-02'),
                                  horizons=['y_2s'])
            self.assertEqual(fit.call_args.kwargs['seed'], 17)
            result = fitted['y_2s']
            self.assertEqual(result.model.get_params()['depth'], 3)
            self.assertEqual(result.model.get_params()['thread_count'], 2)
        with patch.object(model_v1, '_batches', return_value=iter(())) as batches, \
             patch.object(model_v1, 'evaluate_model', return_value=pl.DataFrame({'correlation':[.2]})):
            model_v1.score('data', 'ETHUSDT_PERP', ('1970-01-03', '1970-01-03'), fitted)
        self.assertEqual(batches.call_args.kwargs['features'], custom['features'])
        self.assertEqual(batches.call_args.kwargs['config']['kalman_params']['q'], .7)
        override = model_v1.make_model(seed=5, threads=1, params=custom['catboost_params'])
        self.assertEqual(override.get_params()['random_seed'], 5)
        self.assertEqual(override.get_params()['thread_count'], 1)

    def test_all_markets_route_own_and_cross_data_and_are_causal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = write_market_fixture(root)
            for instrument in model_v1.TARGET_INSTRUMENTS:
                with self.subTest(instrument=instrument):
                    path = root/'book'/instrument/'1970-01-02.parquet'
                    book = pl.read_parquet(path)
                    full = model_v1.build_market_features(root, instrument, '1970-01-02', book.reverse())
                    names = model_v1.features_for(instrument)
                    self.assertEqual(full.columns, ['ts', *names])
                    self.assertTrue(np.isfinite(full.to_numpy()).all())
                    expected = (book['bid_qty']-book['ask_qty'])/(book['bid_qty']+book['ask_qty'])
                    np.testing.assert_array_equal(full['imbalance'], expected)
                    buy = pl.read_parquet(root/'trades'/instrument/'1970-01-02.parquet')['buy_qty'][0]
                    sell = pl.read_parquet(root/'trades'/instrument/'1970-01-02.parquet')['sell_qty'][0]
                    self.assertAlmostEqual(full['trade_flow_100ms'][0], (buy-sell)/(buy+sell))
                    reference = 'BTCUSDT_PERP' if instrument == 'ETHUSDT_PERP' else 'ETHUSDT_PERP'
                    cross = pl.read_parquet(root/'book'/reference/'1970-01-02.parquet')
                    self.assertAlmostEqual(full[f'imbalance_{reference}'][0],
                                           (cross['bid_qty'][0]-cross['ask_qty'][0]) /
                                           (cross['bid_qty'][0]+cross['ask_qty'][0]))
                    # Check Hawkes values against a direct weighted sum, including prior-day trades.
                    for market, tau, kind, suffix in (
                            (instrument, 100, 'count', ''),
                            (instrument, 100, 'volume', ''),
                            (reference, 500, 'count', '_'+reference)):
                        trades = pl.concat([pl.read_parquet(root/'trades'/market/f'{day}.parquet')
                                            for day in ('1970-01-01', '1970-01-02')]).filter(
                                                pl.col('ts') <= start)
                        weight = np.exp(-(start-trades['ts'].to_numpy())/tau) * 1000/tau
                        column = 'n' if kind == 'count' else 'qty'
                        b = np.sum(trades[f'buy_{column}'].to_numpy()*weight)
                        a = np.sum(trades[f'sell_{column}'].to_numpy()*weight)
                        self.assertAlmostEqual(full[f'hawkes_{kind}_imbalance_{tau}ms{suffix}'][0],
                                               (b-a)/(b+a))
                        if kind == 'count':
                            self.assertAlmostEqual(full[f'hawkes_log_trade_rate_{tau}ms{suffix}'][0],
                                                   np.log1p(b+a))
                    # Physically remove all source rows after the prediction prefix.
                    saved = {}
                    for table in ('book', 'bbo', 'trades'):
                        for market in model_v1.TARGET_INSTRUMENTS:
                            file = root/table/market/'1970-01-02.parquet'
                            saved[file] = pl.read_parquet(file)
                            saved[file].filter(pl.col('ts') <= start+19*500).write_parquet(file)
                    prefix = model_v1.build_market_features(root, instrument, '1970-01-02', book.head(20))
                    np.testing.assert_allclose(prefix.to_numpy(), full.head(20).to_numpy(), atol=1e-12)
                    for file, frame in saved.items():
                        frame.write_parquet(file)
                    empty = model_v1.build_market_features(root, instrument, '1970-01-02', book.head(0))
                    self.assertEqual(empty.shape, (0, 32))

    def test_fit_and_score_smoke_for_every_market_and_horizon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            # Exercise real CatBoost fitting with a short run, keeping production defaults intact.
            with ExitStack() as stack:
                stack.enter_context(patch.object(model_v1, 'MIN_DAILY_PAIRS', 10))
                for configs in model_v1.MODEL_CONFIGS.values():
                    for config in configs.values():
                        stack.enter_context(patch.dict(config['catboost_params'], iterations=3))
                for instrument in model_v1.TARGET_INSTRUMENTS:
                    fitted = model_v1.fit(root, instrument, ('1970-01-02', '1970-01-02'),
                                          max_fit_rows=100, threads=1)
                    scores = model_v1.score(root, instrument, ('1970-01-03', '1970-01-03'), fitted)
                    for horizon in model_v1.HORIZONS:
                        self.assertEqual(fitted[horizon].fit_rows, 100)
                        self.assertEqual(fitted[horizon].features, model_v1.features_for(instrument, horizon))
                        self.assertEqual(len(scores[horizon]), 1)
                        self.assertTrue(np.isfinite(scores[horizon][0]))


if __name__ == "__main__":
    unittest.main()
