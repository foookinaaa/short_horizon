"""Exercise the notebook's categorical boundary without running full CV."""
import ast
import datetime as dt
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/short_horizon'))
from permutation_shap import permutation_interventional_shap


def notebook_scope(include_weekday=True, include_hour=True):
    path = Path(__file__).resolve().parents[1]/'src/short_horizon/notebooks/btc/500ms/btc_500_boost_v9.ipynb'
    notebook = json.loads(path.read_text())
    config = ast.parse(''.join(notebook['cells'][1]['source']))
    if not any(isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
               and n.targets[0].id == 'CATEGORICAL_CARDINALITIES' for n in config.body):
        raise unittest.SkipTest('Categorical experiment is commented out in v9')
    selection = next(ast.literal_eval(n.value) for n in config.body if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'FEATURES')
    # Test the capability even after a user comments out the feature for a trial.
    for feature, enabled in [('weekday_utc', include_weekday), ('hour_utc', include_hour)]:
        if enabled and feature not in selection:
            selection.append(feature)
        if not enabled:
            selection = [f for f in selection if f != feature]
    scope = {'np': np, 'FEATURES': selection}
    assignments = [n for n in config.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id in ['CATEGORICAL_CARDINALITIES', 'CATEGORICAL_FEATURES',
                                          'CATEGORICAL_INDICES', 'CATBOOST_PARAMS']]
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(path), 'exec'), scope)
    definitions = [n for n in ast.parse(''.join(notebook['cells'][3]['source'])).body
                   if isinstance(n, ast.FunctionDef) and n.name in ['utc_weekday', 'utc_hour', 'as_catboost_input', 'make_model']]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), scope)
    return scope


class NotebookWeekdayTests(unittest.TestCase):
    def test_utc_weekday_boundaries(self):
        scope = notebook_scope()
        dates = [dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc) for s in
                 ['1969-12-31T23:59:59.999', '1970-01-01T00:00:00',
                  '2026-11-15T23:59:59.999', '2026-11-16T00:00:00',
                  '2026-03-29T00:59:59', '2026-03-29T01:00:00']]
        ts = np.array([round(d.timestamp()*1000) for d in dates], dtype=np.int64)
        np.testing.assert_array_equal(scope['utc_weekday'](ts), [d.weekday() for d in dates])
        self.assertEqual(scope['utc_weekday'](np.array([], dtype=np.int64)).size, 0)

    def test_category_is_integer_and_registered_with_catboost(self):
        scope = notebook_scope()
        rng = np.random.default_rng(42)
        X = rng.normal(size=(350, len(scope['FEATURES'])))
        column = scope['FEATURES'].index('weekday_utc')
        for name, index in zip(scope['CATEGORICAL_FEATURES'], scope['CATEGORICAL_INDICES']):
            X[:, index] = np.arange(len(X)) % scope['CATEGORICAL_CARDINALITIES'][name]
        categorical = scope['as_catboost_input'](X)
        self.assertIsInstance(categorical[0, column], (int, np.integer))
        np.testing.assert_array_equal(categorical.astype(float), X)
        scope['CATBOOST_PARAMS'].update(iterations=5, min_data_in_leaf=5)
        model = scope['make_model']().fit(categorical, X[:, 0] + (X[:, column] == 5))
        self.assertEqual(model.get_cat_feature_indices(), scope['CATEGORICAL_INDICES'])
        self.assertEqual(model.get_params()['one_hot_max_size'], 24)
        predict = lambda values: model.predict(scope['as_catboost_input'](values), thread_count=2)
        shap, expected = permutation_interventional_shap(predict, X[:4], X[10:17], permutation_pairs=2)
        np.testing.assert_allclose(shap.sum(axis=1)+expected, predict(X[:4]), atol=1e-10)

    def test_commenting_out_calendar_features_removes_category_settings(self):
        scope = notebook_scope(include_weekday=False, include_hour=False)
        X = np.zeros((3, len(scope['FEATURES'])))
        self.assertEqual(scope['CATEGORICAL_INDICES'], [])
        self.assertEqual(scope['CATEGORICAL_FEATURES'], [])
        self.assertEqual(scope['as_catboost_input'](X).dtype, np.float64)
        self.assertNotIn('cat_features', scope['make_model']().get_params())

    def test_invalid_weekday_categories_are_rejected(self):
        scope = notebook_scope()
        column = scope['FEATURES'].index('weekday_utc')
        for value in [-1, 7, .5, np.nan]:
            X = np.zeros((1, len(scope['FEATURES'])))
            X[0, column] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                scope['as_catboost_input'](X)

    def test_utc_hour_boundaries_and_dst(self):
        scope = notebook_scope()
        dates = [dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc) for s in
                 ['1969-12-31T23:59:59.999', '2026-11-15T12:59:59.999',
                  '2026-11-15T13:00:00', '2026-11-15T23:59:59.999',
                  '2026-11-16T00:00:00', '2026-03-29T00:59:59', '2026-03-29T01:00:00']]
        ts = np.array([round(d.timestamp()*1000) for d in dates], dtype=np.int64)
        np.testing.assert_array_equal(scope['utc_hour'](ts), [d.hour for d in dates])
        self.assertEqual(scope['utc_hour'](np.array([], dtype=np.int64)).size, 0)

    def test_calendar_categories_can_be_selected_independently(self):
        for weekday, hour, expected in [(True, False, 'weekday_utc'), (False, True, 'hour_utc')]:
            scope = notebook_scope(include_weekday=weekday, include_hour=hour)
            self.assertEqual(scope['CATEGORICAL_FEATURES'], [expected])
            self.assertEqual(scope['make_model']().get_params()['one_hot_max_size'],
                             scope['CATEGORICAL_CARDINALITIES'][expected])
            X = np.zeros((3, len(scope['FEATURES'])))
            X[:, scope['FEATURES'].index(expected)] = [0, 1, scope['CATEGORICAL_CARDINALITIES'][expected]-1]
            self.assertEqual(scope['as_catboost_input'](X).dtype, object)

    def test_invalid_hour_categories_are_rejected(self):
        scope = notebook_scope()
        column = scope['FEATURES'].index('hour_utc')
        for value in [-1, 24, .5, np.nan]:
            X = np.zeros((1, len(scope['FEATURES'])))
            X[0, column] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                scope['as_catboost_input'](X)


class NotebookNumericModeTests(unittest.TestCase):
    def test_disabled_calendar_pipeline_uses_numeric_model_and_shap(self):
        path = Path(__file__).resolve().parents[1]/'src/short_horizon/notebooks/btc/500ms/btc_500_boost_v9.ipynb'
        notebook = json.loads(path.read_text())
        config = ast.parse(''.join(notebook['cells'][1]['source']))
        names = {n.targets[0].id for n in config.body if isinstance(n, ast.Assign)
                 and isinstance(n.targets[0], ast.Name)}
        if 'CATEGORICAL_CARDINALITIES' in names:
            self.skipTest('Numeric-only mode is inactive')
        scope = {'np': np}
        assignments = [n for n in config.body if isinstance(n, ast.Assign)
                       and isinstance(n.targets[0], ast.Name)
                       and n.targets[0].id in ['FEATURES', 'CATBOOST_PARAMS']]
        exec(compile(ast.Module(body=assignments, type_ignores=[]), str(path), 'exec'), scope)
        self.assertNotIn('weekday_utc', scope['FEATURES'])
        self.assertNotIn('hour_utc', scope['FEATURES'])
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            tree = ast.parse(''.join(cell['source']))
            self.assertFalse(any(isinstance(n, ast.Name) and
                                 (n.id.startswith('CATEGORICAL_') or n.id == 'as_catboost_input')
                                 for n in ast.walk(tree)))
        definitions = [n for n in ast.parse(''.join(notebook['cells'][3]['source'])).body
                       if isinstance(n, ast.FunctionDef) and n.name == 'make_model']
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), scope)
        rng = np.random.default_rng(42)
        X = rng.normal(size=(150, len(scope['FEATURES'])))
        scope['CATBOOST_PARAMS'].update(iterations=5, min_data_in_leaf=5)
        model = scope['make_model']().fit(X, X[:, 0])
        self.assertEqual(model.get_cat_feature_indices(), [])
        values, expected = permutation_interventional_shap(model.predict, X[:4], X[10:17], permutation_pairs=2)
        np.testing.assert_allclose(values.sum(axis=1)+expected, model.predict(X[:4]), atol=1e-10)


if __name__ == '__main__':
    unittest.main()
