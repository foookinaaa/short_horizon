from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
import model_v1
import model_v1_best as best
from test_model_v1 import write_market_fixture


class Probe:
    def predict(self, X):
        return np.sum(X, axis=1)*1e-5


def fixture_bundle(folder):
    (folder/'models').mkdir(parents=True)
    settings = dict(models={}, training_period=['1969-12-30', '1969-12-31'],
                    score=None, evaluation_kind='test fixture')
    for instrument in best.TARGET_INSTRUMENTS:
        for horizon in best.HORIZONS:
            config = model_v1.model_config_for(instrument, horizon)
            config.update(features=['imbalance_residual', 'q2_quote_age_ms'], horizon=horizon,
                training_variant='rmse', training_window_days=90, max_fit_rows=100,
                feature_profile='best_v1', feature_dtype='float32', canonical_training_features=['imbalance'],
                adaptive_reference_configs={h: model_v1.model_config_for(instrument, h) for h in best.HORIZONS})
            config['catboost_params'].update(iterations=3, depth=2, min_data_in_leaf=2, thread_count=1)
            payload = dict(model=Probe(), clip=(-.001, .001), features=tuple(config['features']),
                           schema_sha256=best.schema_hash(config), fit_rows=100)
            raw = pickle.dumps(payload)
            name = f'models/{instrument}_{horizon}.pkl'
            (folder/name).write_bytes(raw)
            settings['models'].setdefault(instrument, {})[horizon] = dict(
                config=config, artifact=name, sha256=hashlib.sha256(raw).hexdigest(), score=None)
    (folder/'manifest.json').write_text(json.dumps(settings))
    return settings


class BestProfileTests(unittest.TestCase):
    def test_root_and_source_predict_functions_forward_positional_bundle_identically(self):
        expected = (np.array([0, 500]), {h: np.array([.1, .2]) for h in best.HORIZONS})
        for filename in (ROOT/'predict.py', ROOT/'src/short_horizon/predict.py'):
            spec = importlib.util.spec_from_file_location('submission_interface_test', filename)
            submission = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(submission)
            with patch.object(model_v1, 'predict_day', return_value=expected) as predict:
                actual = submission.predict_day('raw', 'BTCUSDT_PERP', '2026-07-15', Path('custom_bundle'))
                self.assertIs(actual, expected)
                predict.assert_called_once_with('raw', 'BTCUSDT_PERP', '2026-07-15',
                                                bundle_dir=Path('custom_bundle'))

    def test_submission_runner_defaults_to_best_and_writes_required_columns(self):
        spec = importlib.util.spec_from_file_location('best_submission_test', ROOT/'src/short_horizon/predict.py')
        submission = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(submission)
        expected = (np.array([0, 500]), {h: np.array([.1, .2]) for h in best.HORIZONS})
        with patch.object(model_v1, 'predict_day', return_value=expected) as predict:
            self.assertIs(submission.predict_day('raw', 'BTCUSDT_PERP', '1970-01-01'), expected)
            predict.assert_called_once_with('raw', 'BTCUSDT_PERP', '1970-01-01', bundle_dir=None)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'preds.parquet'
            with patch.object(sys, 'argv', ['predict', '--data-dir', 'raw', '--date', '1970-01-01', '--out', str(output)]), \
                 patch.object(best, 'require_prediction_data'), \
                 patch.object(submission, 'predict_day', return_value=expected) as predict, \
                 patch.object(submission, 'predict_legacy_day') as legacy, redirect_stdout(io.StringIO()):
                submission.main()
            self.assertEqual(predict.call_count, 4)
            legacy.assert_not_called()
            table = pl.read_parquet(output)
            self.assertEqual(table.columns, ['ts', 'instrument', *best.PREDICTION_COLUMNS])
            self.assertEqual(table.height, 8)

    def test_missing_whole_day_reports_latest_date_without_writing_zero_output(self):
        spec = importlib.util.spec_from_file_location('missing_day_submission_test', ROOT/'src/short_horizon/predict.py')
        submission = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(submission)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'book/BTCUSDT_PERP'
            folder.mkdir(parents=True)
            (folder/'2026-09-14.parquet').touch()
            output = root/'preds.parquet'
            error = io.StringIO()
            with patch.object(sys, 'argv', ['predict', '--data-dir', str(root), '--date', '2026-09-20', '--out', str(output)]), \
                 patch.object(submission, 'predict_day') as predict, redirect_stderr(error):
                with self.assertRaises(SystemExit) as raised:
                    submission.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn('No order-book data for 2026-09-20', error.getvalue())
            self.assertIn('Latest available book date: 2026-09-14', error.getvalue())
            self.assertFalse(output.exists())
            predict.assert_not_called()

    def test_partial_instrument_data_retains_the_individual_zero_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'book/BTCUSDT_PERP'
            folder.mkdir(parents=True)
            (folder/'2026-09-20.parquet').touch()
            best.require_prediction_data(root, '2026-09-20')

    def test_cli_refit_uses_the_requested_bundle_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture_bundle(folder)
            args = SimpleNamespace(research_config=None, bundle_dir=folder, summary=False,
                refit=True, date=None, valid=['1970-01-03', '1970-01-03'], train=['1970-01-02', '1970-01-02'],
                instruments=best.TARGET_INSTRUMENTS, horizons=best.HORIZONS, data_dir='raw',
                max_fit_rows=None, seed=None, threads=None)
            from unittest.mock import Mock
            parser = Mock()
            with patch.object(best, 'fit_best', return_value={h: SimpleNamespace(fit_rows=100) for h in best.HORIZONS}) as fit, \
                 patch.object(best, 'save_bundle', return_value=folder), \
                 patch.object(best, 'evaluate', return_value={h: [.2] for h in best.HORIZONS}), \
                 redirect_stdout(io.StringIO()):
                best.run_cli(args, parser)
            parser.error.assert_not_called()
            self.assertEqual(fit.call_count, 4)
            self.assertTrue(all(call.kwargs['bundle_dir'] == folder for call in fit.call_args_list))

    def test_original_command_score_table_includes_rows_correlation_se_and_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            settings = fixture_bundle(folder)
            args = SimpleNamespace(research_config=None, bundle_dir=folder, summary=False, refit=False,
                date=None, valid=['1970-01-01', '1970-01-02'], train=settings['training_period'],
                instruments=best.TARGET_INSTRUMENTS, horizons=best.HORIZONS, data_dir='raw',
                max_fit_rows=None, seed=None, threads=None)
            from unittest.mock import Mock
            fitted = {h: SimpleNamespace(fit_rows=123) for h in best.HORIZONS}
            output = io.StringIO()
            with patch.object(best, 'load_best', return_value=fitted), \
                 patch.object(best, 'evaluate', return_value={h: [.1, .3] for h in best.HORIZONS}), \
                 redirect_stdout(output):
                best.run_cli(args, Mock())
            lines = output.getvalue().splitlines()
            self.assertEqual(lines[0].split(), ['instrument', 'horizon', 'fit_rows', 'corr', 'SE', 'days'])
            self.assertEqual(lines[1].split(), ['BTCUSDT_PERP', 'y_500ms', '123', '0.200000', '0.100000', '2'])
            self.assertEqual(lines[-1], 'score (mean over 12 cells): 0.200000')

    def test_frozen_prediction_cannot_silently_ignore_training_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture_bundle(folder)
            args = SimpleNamespace(research_config=None, bundle_dir=folder, summary=False,
                                   refit=False, max_fit_rows=None, seed=7, threads=None)
            from unittest.mock import Mock
            parser = Mock()
            parser.error.side_effect = ValueError
            with self.assertRaises(ValueError):
                best.run_cli(args, parser)
            parser.error.assert_called_once_with('Training overrides require --refit')

    def test_completed_bundle_loads_all12_and_preserves_its_measured_status(self):
        if not (best.DEFAULT_BUNDLE/'models').exists():
            self.skipTest('Local frozen artifacts are not installed')
        settings = best.manifest()
        fitted = model_v1.load_best()
        self.assertEqual(sum(len(v) for v in fitted.values()), 12)
        self.assertAlmostEqual(settings['score'], .24159921249767033)
        self.assertFalse(settings['target_reached'])
        self.assertFalse(settings['counts_as_goal_confirmation'])
        for instrument, horizons in fitted.items():
            for horizon, result in horizons.items():
                self.assertEqual(result.features, tuple(settings['models'][instrument][horizon]['config']['features']))
                self.assertEqual(result.config['trained_through'], '2026-07-14')
                self.assertGreater(result.fit_rows, 0)
                self.assertEqual(result.fit_rows, settings['models'][instrument][horizon]['fit_rows'])

    def test_config_edit_or_weight_corruption_cannot_silently_change_frozen_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            settings = fixture_bundle(folder)
            entry = settings['models']['BTCUSDT_PERP']['y_500ms']
            entry['config']['features'].reverse()
            (folder/'manifest.json').write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, 'configuration differ'):
                best.load_best('BTCUSDT_PERP', ['y_500ms'], folder)
            entry['config']['features'].reverse()
            (folder/'manifest.json').write_text(json.dumps(settings))
            path = folder/entry['artifact']
            path.write_bytes(path.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                best.load_best('BTCUSDT_PERP', ['y_500ms'], folder)

    def test_prediction_uses_fixed_grid_zero_fallback_and_no_target_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'raw'
            write_market_fixture(root)
            folder = Path(tmp)/'bundle'
            fixture_bundle(folder)
            for path in (root/'targets').rglob('*.parquet'):
                path.unlink()
            grid, predictions = best.predict_day(root, 'BTCUSDT_PERP', '1970-01-02', bundle_dir=folder)
            self.assertEqual(len(grid), 172_800)
            for values in predictions.values():
                self.assertEqual(values.shape, (172_800,))
                self.assertTrue(np.isfinite(values).all())
                np.testing.assert_array_equal(values[160:], 0.)
            _, missing = best.predict_day(root, 'BTCUSDT_PERP', '1970-01-04', bundle_dir=folder)
            self.assertTrue(all(np.all(v == 0) for v in missing.values()))
            with self.assertRaisesRegex(ValueError, 'follow its training period'):
                best.predict_day(root, 'BTCUSDT_PERP', '1969-12-31', bundle_dir=folder)

    def test_adaptive_inputs_use_frozen_reference_configs_after_legacy_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_market_fixture(root)
            config = model_v1.model_config_for('BTCUSDT_PERP', 'y_500ms')
            config.update(horizon='y_500ms', adaptive_reference_configs={
                h: model_v1.model_config_for('BTCUSDT_PERP', h) for h in best.HORIZONS})
            book = pl.read_parquet(root/'book/BTCUSDT_PERP/1970-01-02.parquet')
            names = ['imbalance', *best.adaptive.NAMES]
            first = best.build_frame(root, 'BTCUSDT_PERP', '1970-01-02', book, names, config)
            with patch.dict(model_v1.MODEL_CONFIGS['BTCUSDT_PERP']['y_500ms'], features=['not_a_feature']):
                second = best.build_frame(root, 'BTCUSDT_PERP', '1970-01-02', book, names, config)
            np.testing.assert_array_equal(first, second)

    def test_best_recipe_can_refit_and_score_real_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'raw'
            write_market_fixture(root)
            folder = Path(tmp)/'bundle'
            fixture_bundle(folder)
            (root/'meta').mkdir()
            pl.DataFrame([dict(instrument=i, horizon=h, lo=-.001, hi=.001)
                          for i in best.TARGET_INSTRUMENTS for h in best.HORIZONS]).write_parquet(root/'meta/target_clip.parquet')
            fitted = best.fit_best(root, 'BTCUSDT_PERP', ['1970-01-02', '1970-01-02'],
                                   horizons=['y_500ms'], threads=1, bundle_dir=folder)
            self.assertEqual(fitted['y_500ms'].fit_rows, 100)
            values = model_v1.score(root, 'BTCUSDT_PERP', ['1970-01-03', '1970-01-03'], fitted)
            self.assertEqual(len(values['y_500ms']), 1)
            self.assertTrue(np.isfinite(values['y_500ms'][0]))


if __name__ == '__main__':
    unittest.main()
