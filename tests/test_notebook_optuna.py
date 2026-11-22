"""Exercise v11's actual tuning cells without reading project market data."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import optuna
import polars as pl
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/short_horizon'))
from experiments import DayBatch, evaluate_model, fit_model

NOTEBOOK = Path(__file__).resolve().parents[1] / 'src/short_horizon/notebooks/btc/500ms/btc_500_boost_v11.ipynb'


def tuning_scope(notebook_path=NOTEBOOK):
    notebook = json.loads(notebook_path.read_text())
    cells = [''.join(cell['source']) for cell in notebook['cells']]
    scope = dict(np=np, pl=pl, Path=Path, DayBatch=DayBatch,
                 evaluate_model=evaluate_model, display=lambda value: None,
                 optuna=optuna, SEED=42, MIN_DAILY_PAIRS=100)
    config = ast.parse(cells[1])
    base = next(node for node in config.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'BASE_CATBOOST_PARAMS' for t in node.targets))
    exec(compile(ast.Module(body=[base], type_ignores=[]), str(notebook_path), 'exec'), scope)
    scope['make_model'] = lambda params=None: CatBoostRegressor(**scope.get('CATBOOST_PARAMS', scope['BASE_CATBOOST_PARAMS']) if params is None else params)
    prep = next(source for source in cells if 'class _SaveTrainingSample:' in source)
    search = next(source for source in cells if 'def optuna_objective(' in source)
    for source in [prep, search]:
        nodes = [node for node in ast.parse(source).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(notebook_path), 'exec'), scope)
    return scope, search


class NotebookOptunaTests(unittest.TestCase):
    notebook = NOTEBOOK

    def test_two_real_catboost_trials_and_best_parameter_handoff(self):
        scope, search = tuning_scope(self.notebook)
        rng = np.random.default_rng(12)
        with tempfile.TemporaryDirectory() as temporary:
            prepared = []
            for fold in range(2):
                folder = Path(temporary) / str(fold)
                folder.mkdir()
                X = rng.normal(size=(400, 4))
                y = (X[:, 0] + .2 * rng.normal(size=400)) * .0001
                # Use the notebook's collector and the shared daily sampling helper.
                batch = DayBatch('2026-01-01', np.arange(len(y)), X, y)
                _, rows = fit_model(scope['_SaveTrainingSample'](folder), [batch], 1, 300, 42)
                self.assertEqual(rows, 300)
                validation = []
                for day in range(fold + 1):
                    day_folder = folder / f'day_{day}'
                    day_folder.mkdir()
                    V = rng.normal(size=(120, 4))
                    v = (V[:, 0] + .2 * rng.normal(size=120)) * .0001
                    np.save(day_folder / 'X.npy', V.astype(np.float32))
                    np.save(day_folder / 'y.npy', v)
                    np.save(day_folder / 'ts.npy', np.arange(120))
                    validation.append((f'2026-02-0{day+1}', day_folder))
                prepared.append(dict(folder=folder, fold=fold+1, validation=validation))
            scope.update(optuna_folds=prepared, RUN_OPTUNA=True, OPTUNA_N_TRIALS=2,
                         OPTUNA_TIMEOUT_SECONDS=None, OPTUNA_PRUNING=False)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(search, scope)
            study = scope['study']
            self.assertEqual(len(study.trials), 2)
            self.assertEqual(study.direction.name, 'MAXIMIZE')
            self.assertTrue(np.isfinite(study.best_value))
            self.assertEqual(study.best_trial.user_attrs['scored_days'], 3)
            scores = study.best_trial.user_attrs['fold_scores']
            self.assertAlmostEqual(study.best_value, (scores[0]+2*scores[1])/3)
            self.assertEqual(scope['CATBOOST_PARAMS'], {**scope['BASE_CATBOOST_PARAMS'], **study.best_params})
            # The queued initial trial must reproduce the original model's tuned settings.
            for key in ['iterations', 'learning_rate', 'depth', 'min_data_in_leaf', 'l2_leaf_reg']:
                self.assertEqual(study.trials[0].params[key], scope['BASE_CATBOOST_PARAMS'][key])
            scope.update(RUN_OPTUNA=False)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(search, scope)
            self.assertIsNone(scope['study'])
            self.assertEqual(scope['CATBOOST_PARAMS'], scope['BASE_CATBOOST_PARAMS'])

    def test_pruning_and_empty_folds(self):
        scope, _ = tuning_scope(self.notebook)
        scope['optuna_folds'] = []
        trial = optuna.trial.FixedTrial({
            'iterations': 150, 'learning_rate': .05, 'depth': 4,
            'min_data_in_leaf': 100, 'l2_leaf_reg': 1., 'random_strength': 1., 'rsm': 1.,
        })
        with self.assertRaisesRegex(ValueError, 'Prepare tuning folds'):
            scope['optuna_objective'](trial)
        # A fake scorer isolates pruning control flow from CatBoost training.
        class Model:
            def fit(self, X, y):
                return self
        class PrunedTrial:
            def set_user_attr(self, *args):
                pass
            def report(self, value, step):
                self.step = step
            def should_prune(self):
                return True
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            np.save(folder / 'train_X.npy', np.ones((2, 1)))
            np.save(folder / 'train_y.npy', np.ones(2))
            scope.update(optuna_folds=[dict(folder=folder, fold=1)]*3,
                         suggest_catboost_params=lambda trial: {}, make_model=lambda params: Model(),
                         cached_validation_batches=lambda prepared: [],
                         evaluate_model=lambda *args: pl.DataFrame({'correlation': [.1, .3]}))
            with self.assertRaises(optuna.TrialPruned):
                scope['optuna_objective'](PrunedTrial())


class Notebook2sOptunaTests(NotebookOptunaTests):
    notebook = NOTEBOOK.parents[1] / '2s/btc_2_boost_v11.ipynb'

    def test_reference_search_space_and_2s_configuration(self):
        reference = self.notebook.with_name('btc_500_boost_v11.ipynb')
        actual = json.loads(self.notebook.read_text())
        expected = json.loads(reference.read_text())
        def assignments(book):
            tree = ast.parse(''.join(book['cells'][1]['source']))
            return {t.id:n.value for n in tree.body if isinstance(n,ast.Assign)
                    for t in n.targets if isinstance(t,ast.Name)}
        a,b = assignments(actual), assignments(expected)
        self.assertEqual(ast.literal_eval(a['TARGET']), 'y_2s')
        self.assertEqual(ast.unparse(a['KALMAN_PARAMS']),
                         'dict(q=0.1, r=1.0, initial_variance=1.0, step_ms=500.0)')
        self.assertFalse(ast.literal_eval(a['RUN_TEST']))
        for name in ('BASE_CATBOOST_PARAMS','OPTUNA_N_TRIALS','OPTUNA_TIMEOUT_SECONDS',
                     'OPTUNA_PRUNING','OPTUNA_CACHE_PARENT','RUN_OPTUNA'):
            self.assertEqual(ast.dump(a[name]), ast.dump(b[name]))
        for marker in ('def suggest_catboost_params(', 'def optuna_objective(',
                       'class _SaveTrainingSample:'):
            find = lambda book: next(''.join(c['source']) for c in book['cells']
                                     if marker in ''.join(c['source']))
            self.assertEqual(find(actual),find(expected))
        scope = {'CATBOOST_PARAMS': {'iterations': 7, 'depth': 3}}
        from catboost import CatBoostRegressor
        scope['CatBoostRegressor'] = CatBoostRegressor
        definitions = next(''.join(c['source']) for c in actual['cells']
                           if 'def make_model(' in ''.join(c['source']))
        node = next(n for n in ast.parse(definitions).body if isinstance(n,ast.FunctionDef)
                    and n.name=='make_model')
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(self.notebook),'exec'),scope)
        self.assertEqual(scope['make_model']().get_params(),{**scope['CATBOOST_PARAMS'],'loss_function':'RMSE'})
        self.assertEqual(scope['make_model']({'iterations': 9}).get_params(),{'iterations': 9,'loss_function':'RMSE'})


if __name__ == '__main__':
    unittest.main()
