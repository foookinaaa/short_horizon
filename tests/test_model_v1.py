from pathlib import Path
import ast
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
import model_v1
from kalman import filter_imbalance


class ModelV1Tests(unittest.TestCase):
    def test_notebook_features_and_settings(self):
        book = pl.DataFrame({"ts": [0, 500, 1_000, 1_500],
                             "bid_qty": [3., 1., 0., np.nan], "ask_qty": [1., 3., 0., 1.],
                             "bid_px": [100.]*4, "ask_px": [101.]*4})
        features = model_v1.build_features(book)
        self.assertEqual(features.columns, ["ts", *model_v1.BASE_FEATURES])
        x = np.array([.5, -.5, 0., 0.])
        filtered, residual = filter_imbalance(book["ts"].to_numpy(), x, **model_v1.KALMAN_PARAMS)
        np.testing.assert_array_equal(features.select(model_v1.BASE_FEATURES[:5]).to_numpy(),
                                      np.column_stack((x, x**3, x**5, filtered, residual)))
        self.assertTrue(np.isnan(features.select(model_v1.BASE_FEATURES[5:]).to_numpy()).all())
        notebook_path = Path(__file__).resolve().parents[1]/'src/short_horizon/notebooks/btc/500ms/btc_500_boost_v9.ipynb'
        notebook = json.loads(notebook_path.read_text())
        config = next(''.join(c['source']) for c in notebook['cells'] if 'FEATURES = [' in ''.join(c['source']))
        selection = next(ast.literal_eval(node.value) for node in ast.parse(config).body
                         if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'FEATURES'
                                                                 for t in node.targets))
        self.assertEqual(list(model_v1.FEATURES), selection)
        self.assertEqual(model_v1.KALMAN_PARAMS['q'], .3)
        expected = dict(iterations=150, learning_rate=.05, depth=4,
                        grow_policy="Depthwise", min_data_in_leaf=100, l2_leaf_reg=1.,
                        loss_function="RMSE", random_seed=42, thread_count=4,
                        use_best_model=False, verbose=False, allow_writing_files=False)
        actual = model_v1.make_model().get_params()
        for name, value in expected.items():
            self.assertEqual(actual[name], value)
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
        self.assertEqual(model_v1.build_features(book).shape, (0, 8))

    def test_feature_selection_excludes_self_and_keeps_pepe_dynamics_disabled(self):
        for instrument in model_v1.TARGET_INSTRUMENTS:
            features = model_v1.features_for(instrument)
            self.assertEqual(features[:7], model_v1.BASE_FEATURES)
            self.assertEqual(len(features), 16 if instrument == '1000PEPEUSDT_PERP' else 14)
            self.assertEqual(len(features), len(set(features)))
            self.assertFalse(any(name.endswith(f'_{instrument}') for name in features))
            self.assertFalse(any('500ms_1000PEPEUSDT_PERP' in name for name in features))
            for other in model_v1.TARGET_INSTRUMENTS:
                self.assertEqual(f'imbalance_{other}' in features, other != instrument)
                self.assertEqual(f'return_500ms_bps_{other}' in features,
                                 other != instrument and other in model_v1.DYNAMIC_INSTRUMENTS)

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
            self.assertEqual(fitted[h].features, model_v1.features_for('BTCUSDT_PERP'))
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


if __name__ == "__main__":
    unittest.main()
