from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
import model_v1


class ModelV1Tests(unittest.TestCase):
    def test_notebook_features_and_settings(self):
        book = pl.DataFrame({"ts": [0, 500, 1_000, 1_500],
                             "bid_qty": [3., 1., 0., np.nan], "ask_qty": [1., 3., 0., 1.]})
        features = model_v1.build_features(book)
        self.assertEqual(features.columns, ["ts", *model_v1.FEATURES])
        x = np.array([.5, -.5, 0., 0.])
        np.testing.assert_array_equal(features.select(model_v1.FEATURES).to_numpy(),
                                      np.column_stack((x, x**3, x**5)))
        expected = dict(max_iter=150, learning_rate=.05, max_leaf_nodes=15,
                        min_samples_leaf=100, l2_regularization=1.,
                        early_stopping=False, random_state=42)
        actual = model_v1.make_model().get_params()
        for name, value in expected.items():
            self.assertEqual(actual[name], value)
        self.assertEqual(model_v1.make_model(seed=7).random_state, 7)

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


if __name__ == "__main__":
    unittest.main()
