import importlib.util
import json
from pathlib import Path
import sys
import unittest
import tempfile
from types import SimpleNamespace
import numpy as np
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
import model_v1
spec = importlib.util.spec_from_file_location('quality_target_policy', ROOT/'tools/research_quality_target.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class TargetPolicyTests(unittest.TestCase):
    def test_superseded_implementations_cannot_win_pilot_selection(self):
        research = object.__new__(policy.TargetResearch)
        current = policy.linear_specifications()[0]
        old = dict(current, model_revision='superseded', name='old_linear')
        rows = [dict(instrument='BTCUSDT_PERP', horizon='y_8s', stage='pilot',
                     metric='common_expanding_training_bounds', evaluation_rows=10_000,
                     specification=s, score=score, n_features=1, actual_features=['a'])
                for s, score in [(old, .99), (current, .2)]]
        research.report = dict(trials=rows)
        self.assertEqual([r['score'] for r in research.pilots('BTCUSDT_PERP', 'y_8s')], [.2])
        # The historical result is preserved for audit and never overwritten.
        self.assertEqual(len(research.report['trials']), 2)

    def test_linear_stack_keeps_raw_training_labels_without_changing_metric_bounds(self):
        from linear_stack_model import RAW_TARGET_LIMIT
        with tempfile.TemporaryDirectory() as tmp:
            research = object.__new__(policy.TargetResearch)
            research.args = SimpleNamespace(threads=2)
            research.path = Path(tmp)/'progress.json'
            research.report = dict(trials=[])
            research.save = Mock()
            specification = policy.linear_specifications()[0]
            result = dict(params={}, id='test', data_signature='source', mean_daily_corr=.2,
                          daily_scores=[dict(fold=3, correlation=.2)])
            def evaluate(*args, **kwargs):
                self.assertEqual(policy.core.estimate_clip(None, None, None, None),
                                 (-RAW_TARGET_LIMIT, RAW_TARGET_LIMIT))
                self.assertEqual(kwargs['metric_clips'], {'3': (-.001, .001)})
                return result
            engine = SimpleNamespace(path=Path(tmp)/'report.json', evaluate=Mock(side_effect=evaluate))
            research.experiment_engine = Mock(return_value=engine)
            with patch.object(policy, 'STATUS', Path(tmp)/'status.json'), \
                 patch.object(policy.core, 'estimate_clip', return_value=(-.001, .001)) as original:
                research.scoring_bounds = lambda *a: policy.core.estimate_clip(None, None, None, None)
                research.evaluate('BTCUSDT_PERP', 'y_500ms', specification)
                self.assertIs(policy.core.estimate_clip, original)

    def test_resumed_pilot_keeps_its_fitted_thread_configuration(self):
        research = object.__new__(policy.TargetResearch)
        research.args = SimpleNamespace(threads=8)
        specification = dict(name='candidate', features='fast', variant='lightgbm')
        research.pilots = Mock(return_value=[dict(specification=specification, seed=42,
                                                  parameters={'thread_count': 2})])
        def evaluate(*args):
            self.assertEqual(research.args.threads, 2)
            return 'rescored'
        research.evaluate = Mock(side_effect=evaluate)
        self.assertEqual(research.evaluate_pilot('BTCUSDT_PERP', 'y_500ms', specification), 'rescored')
        self.assertEqual(research.args.threads, 8)

    def test_density_omits_neural_cohorts_without_an_incremental_gain(self):
        def row(variant, score):
            return dict(actual_features=['a'], data_signature='same', score=score,
                specification=dict(name=variant, variant=variant, cap=2_000_000, window=90))
        rows = [row('rmse', .3), row('neural_blend', .299), row('neural', .29)]
        self.assertEqual([r['specification']['variant'] for r in policy.density_choices(rows, 8_000_000)], ['rmse'])
        rows[1]['score'] = .302
        rows.sort(key=lambda r: r['score'], reverse=True)
        self.assertEqual({r['specification']['variant'] for r in policy.density_choices(rows, 8_000_000)},
                         {'rmse', 'neural', 'neural_blend'})
        # A clearly losing unrelated family can wait, while blend components
        # remain eligible without a second fit.
        unrelated = row('lightgbm', .295)
        unrelated['actual_features'] = ['other']
        rows.append(unrelated)
        self.assertEqual({r['specification']['variant'] for r in policy.density_choices(rows, 8_000_000, .001)},
                         {'rmse', 'neural', 'neural_blend'})

    def test_isolated_models_are_rescored_and_thread_settings_are_restored(self):
        from model_checkpoint import report_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            research = object.__new__(policy.TargetResearch)
            research.root = Path(tmp)
            research.args = SimpleNamespace(threads=8)
            revision = policy.hashlib.sha256((policy.ROOT/'tools/neural_models.py').read_bytes()).hexdigest()[:16]
            folder = research.root/('neural_exploration_'+revision)
            report = folder/'pilot/report.json'
            report.parent.mkdir(parents=True)
            specification = dict(name='neural', variant='neural', cap=2_000_000,
                                 model_revision=revision, window=90, features='fast')
            result = dict(id='pure', instrument='BTCUSDT_PERP', horizon='y_500ms', seed=42,
                variant='neural', cap=2_000_000, features=['a'], params={'thread_count': 3},
                data_signature='old_data', full=False, confirmation=False, screen_rows=10_000,
                daily_scores=[dict(fold=policy.ORIGINAL_FOLDS[-1]['fold'])])
            report.write_text(json.dumps(dict(experiments=[result])))
            source = report_checkpoint(report, result)
            source.parent.mkdir(parents=True)
            source.write_bytes(b'own completed checkpoint')
            row = dict(instrument='BTCUSDT_PERP', horizon='y_500ms', seed=42, specification=specification,
                stage='pilot', metric='common_expanding_training_bounds', evaluation_rows=10_000,
                result_report=str(report), result_id='pure', data_signature='old_data',
                parameters=result['params'], actual_features=['a'], score=.99)
            (folder/'progress.json').write_text(json.dumps(dict(trials=[row])))
            destination = research.root/'adopted'
            research.experiment_engine = Mock(return_value=SimpleNamespace(cache=destination))
            def rescore(*args):
                self.assertEqual(research.args.threads, 3)
                return dict(score=.2)
            research.evaluate = Mock(side_effect=rescore)
            self.assertEqual(research.adopt_development(), 1)
            research.evaluate.assert_called_once_with('BTCUSDT_PERP', 'y_500ms', specification, 'pilot', 42)
            self.assertEqual(research.args.threads, 8)
            self.assertEqual((destination/source.relative_to(report.parent)).read_bytes(), source.read_bytes())

    def test_changed_candidate_implementation_requires_a_new_revision(self):
        research = object.__new__(policy.TargetResearch)
        with self.assertRaisesRegex(ValueError, 'peer-feature revision'):
            research.evaluate('BTCUSDT_PERP', 'y_500ms', dict(feature_revision='outdated'))
        with self.assertRaisesRegex(ValueError, 'hurdle revision'):
            research.evaluate('BTCUSDT_PERP', 'y_500ms',
                              dict(variant='lightgbm_hurdle', model_revision='outdated'))
        with self.assertRaisesRegex(ValueError, 'adaptive-feature revision'):
            research.evaluate('BTCUSDT_PERP', 'y_500ms', dict(adaptive_revision='outdated'))

    def test_diagnostics_require_twelve_current_candidates_and_cannot_export(self):
        research = object.__new__(policy.TargetResearch)
        rows = []
        research.report = dict(selected={}, trials=rows)
        candidate = dict(name='candidate', features='fast')
        research.pilots = lambda i, h: [dict(specification=candidate)]
        for instrument in policy.TARGET_INSTRUMENTS:
            for horizon in policy.HORIZONS:
                rows.append(dict(instrument=instrument, horizon=horizon, stage='diagnostic',
                    specification=candidate, score=.26, evaluation_rows='full'))
        summary = research.diagnostic_summary()
        self.assertAlmostEqual(summary['score'], .26)
        self.assertFalse(summary['counts_as_goal_confirmation'])
        self.assertIsNone(research.confirmation_summary())
        with self.assertRaises(ValueError):
            research.export()
        rows.pop()
        self.assertIsNone(research.diagnostic_summary())

    def test_export_requires_all_twelve_full_grid_scores_at_or_above_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            research = object.__new__(policy.TargetResearch)
            research.root = Path(tmp)
            research.report = dict(selected={}, trials=[], policy_revisions={})
            control = policy.pilot_specifications()[0]
            for instrument in policy.TARGET_INSTRUMENTS:
                for horizon in policy.HORIZONS:
                    frozen = dict(name='candidate', features='base', feature_names=['imbalance'],
                                  params={'iterations': 10}, window=90, cap=2_000_000, variant='rmse')
                    research.report['selected'][f'{instrument}/{horizon}'] = dict(specification=frozen)
                    for specification, score in [(control, .23), (frozen, .25)]:
                        research.report['trials'].append(dict(instrument=instrument, horizon=horizon,
                            stage='confirm', evaluation_rows='full', metric='common_expanding_training_bounds',
                            specification=specification, score=score, n_features=1))
            self.assertEqual(research.confirmation_summary()['candidate'], .25)
            path = research.export()
            result = json.loads(path.read_text())
            self.assertEqual(result['models']['BTCUSDT_PERP']['y_500ms']['training_window_days'], 90)
            missing = research.report['trials'].pop()
            self.assertIsNone(research.confirmation_summary())
            with self.assertRaises(ValueError):
                research.export()
            missing['score'] = .249
            research.report['trials'].append(missing)
            with self.assertRaises(ValueError):
                research.export()
            missing['score'] = float('nan')
            with self.assertRaises(ValueError):
                research.export()

    def test_recent_window_configuration_is_honored_by_training(self):
        config = policy.original_config('BTCUSDT_PERP', 'y_500ms')
        config.update(training_window_days=2, features=['imbalance'])
        with patch.object(model_v1, 'model_config_for', return_value=config), \
             patch.object(model_v1, 'estimate_clip', return_value=(-.001, .001)) as clip, \
             patch.object(model_v1, '_batches', return_value=[]) as batches, \
             patch.object(model_v1, 'fit_model', return_value=(object(), 4)) as fit:
            fitted = model_v1.fit('unused', 'BTCUSDT_PERP', ['2026-01-01', '2026-01-05'],
                                  horizons=['y_500ms'], max_fit_rows=4)
            self.assertEqual(clip.call_args.args[2], ['2026-01-04', '2026-01-05'])
            self.assertEqual(batches.call_args.args[2], ['2026-01-04', '2026-01-05'])
            self.assertEqual(fit.call_args.kwargs['n_days'], 2)
            self.assertEqual(fitted['y_500ms'].config['training_window_days'], 2)
            config['training_window_days'] = -1
            with self.assertRaises(ValueError):
                model_v1.fit('unused', 'BTCUSDT_PERP', ['2026-01-01', '2026-01-05'], horizons=['y_500ms'])

    def test_prebatched_arrays_keep_exact_samples_without_extra_matrix_copies(self):
        X = np.arange(120, dtype=np.float32).reshape(40, 3).copy()
        y = np.arange(40, dtype=float)
        batches = [policy.core.DayBatch(str(i), np.arange(20), X[i*20:(i+1)*20], y[i*20:(i+1)*20])
                   for i in range(2)]
        shared = policy.shared_training_arrays(batches, 2, 40)
        self.assertIsNotNone(shared)
        expected_X, expected_y, sizes = policy.training.sample_training_days(batches, 2, 40, 42)
        np.testing.assert_array_equal(shared[0], expected_X)
        np.testing.assert_array_equal(shared[1], expected_y)
        self.assertEqual(shared[2], sizes)
        self.assertTrue(np.shares_memory(shared[0], X))
        self.assertTrue(np.shares_memory(shared[1], y))
        self.assertIsNone(policy.shared_training_arrays(batches[::-1], 2, 40))
        self.assertIsNone(policy.shared_training_arrays(batches, 2, 20))
        copies = [policy.core.DayBatch(b.date, b.ts, b.X.copy(), b.y.copy()) for b in batches]
        self.assertIsNone(policy.shared_training_arrays(copies, 2, 40))

    def test_window_preserves_chronology_and_original_folds(self):
        before = [list(f['train']) for f in policy.ORIGINAL_FOLDS]
        folds = policy.fold_window(policy.ORIGINAL_FOLDS, 90)
        for original, narrowed in zip(policy.ORIGINAL_FOLDS, folds):
            self.assertEqual(narrowed['train'], original['train'][-90:])
            self.assertLess(narrowed['train'][-1], narrowed['valid'][0])
        self.assertEqual(before, [f['train'] for f in policy.ORIGINAL_FOLDS])

    def test_features_use_the_requested_asset_and_horizon(self):
        for instrument in policy.TARGET_INSTRUMENTS:
            for horizon in policy.HORIZONS:
                base = policy.feature_set(instrument, horizon, 'base')
                self.assertEqual(base, list(policy.original_config(instrument, horizon)['features']))
                fast = policy.feature_set(instrument, horizon, 'fast')
                all_features = policy.feature_set(instrument, horizon, 'all')
                self.assertTrue(set(base) <= set(fast) <= set(all_features))
                self.assertEqual(len(all_features), len(set(all_features)))
                peer = policy.feature_set(instrument, horizon, 'peer_all')
                self.assertTrue(set(all_features) <= set(peer))
                self.assertTrue(set(policy.peer_pressure.names_for(instrument)) <= set(peer))
                adaptive = policy.feature_set(instrument, horizon, 'adaptive_all')
                self.assertTrue(set(all_features) <= set(adaptive))
                self.assertTrue(set(policy.adaptive_stack.NAMES) <= set(adaptive))

    def test_recency_experiments_share_the_full_folds_scoring_bounds(self):
        instance = object.__new__(policy.TargetResearch)
        instance.evaluation_clips = {}
        fold = policy.ORIGINAL_FOLDS[-1]
        with patch.object(policy.core, 'estimate_clip', return_value=(-.001, .001)) as estimate:
            first = instance.scoring_bounds('BTCUSDT_PERP', 'y_500ms', fold['valid'][0], 'pilot')
            second = instance.scoring_bounds('BTCUSDT_PERP', 'y_500ms', fold['valid'][-1], 'verify')
            self.assertEqual(first, second)
            self.assertEqual(estimate.call_args.args[2], fold['train'])
            self.assertGreater(len(estimate.call_args.args[2]), 90)
            self.assertEqual(estimate.call_count, 1)
        with patch.object(policy.core, 'load_clip', return_value={('BTCUSDT_PERP', 'y_500ms'): (-.002, .002)}):
            self.assertEqual(instance.scoring_bounds('BTCUSDT_PERP', 'y_500ms', '2026-08-01', 'confirm'),
                             (-.002, .002))

    def test_scoring_edits_can_reuse_inputs_but_changed_features_cannot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'src/short_horizon'
            source.mkdir(parents=True)
            feature = source/'feature.py'
            feature.write_text('VALUE = 1\n')
            (source/'run_quality_research.py').write_text(
                'def fingerprint(): return 1\nclass Research:\n'
                ' def observe(self): return 1\n def frame(self): return 1\n'
                ' def pool(self): return 1\n def legacy_observations(self): return 1\n'
                ' def evaluate(self): return 1\n')
            old = root/'data/quality_research/old'
            old.mkdir(parents=True)
            with patch.object(policy, 'ROOT', root):
                files, functions = policy.observation_provenance()
                manifest = dict(files=files, feature_functions=functions, environment={'numpy': 'test'})
                (old/'feature_provenance.json').write_text(json.dumps(manifest))
                runtime = root/'new'
                engine = SimpleNamespace(cache=runtime, report={'environment': {'numpy': 'test'}})
                runner = source/'run_quality_research.py'
                runner.write_text(runner.read_text().replace('def evaluate(self): return 1',
                                                             'def evaluate(self): return 2'))
                policy.reuse_compatible_observations(engine)
                self.assertEqual(engine.cache, old)
                feature.write_text('VALUE = 2\n')
                engine.cache = runtime
                policy.reuse_compatible_observations(engine)
                self.assertEqual(engine.cache, runtime)

    def research(self, gains, seeds=(42, 2026, 7)):
        instance = object.__new__(policy.TargetResearch)
        rows = []
        for seed in policy.core.SEEDS:
            rows.append(dict(instrument='BTCUSDT_PERP', horizon='y_500ms', stage='verify', seed=seed,
                score=.2, specification=dict(name='control', features='base'),
                actual_features=['imbalance'], parameters={'iterations': 10}))
        for seed, gain in zip(seeds, gains):
            rows.append(dict(instrument='BTCUSDT_PERP', horizon='y_500ms', stage='verify', seed=seed,
                score=.2+gain, specification=dict(name='candidate', features='fast'),
                actual_features=['imbalance', 'q2_move_rate_2s'], parameters={'iterations': 20}))
        instance.report = dict(trials=rows, selected={})
        instance.save = Mock()
        instance.daily = lambda row: [dict(fold=fold, date=f'2026-{fold+3:02d}-{day:02d}',
            correlation=row['score']) for fold in (1, 2, 3) for day in range(1, 31)]
        return instance

    def test_freeze_requires_consistent_seed_gains(self):
        research = self.research([.01, .012, .009])
        self.assertTrue(research.freeze('BTCUSDT_PERP', 'y_500ms'))
        chosen = research.report['selected']['BTCUSDT_PERP/y_500ms']
        self.assertEqual(chosen['specification']['name'], 'candidate')
        self.assertEqual(chosen['specification']['feature_names'], ['imbalance', 'q2_move_rate_2s'])
        self.assertEqual(chosen['seeds'], [42, 2026, 7])

    def test_unstable_or_incomplete_candidates_leave_control_selected(self):
        for gains, seeds in [([.01, -.001, .01], (42, 2026, 7)), ([.01], (42,))]:
            research = self.research(gains, seeds)
            research.freeze('BTCUSDT_PERP', 'y_500ms')
            chosen = research.report['selected']['BTCUSDT_PERP/y_500ms']
            self.assertEqual(chosen['specification']['name'], 'control')
        research.report['trials'] = [r for r in research.report['trials'] if r['seed'] != 7]
        research.report['selected'] = {}
        self.assertFalse(research.freeze('BTCUSDT_PERP', 'y_500ms'))
        self.assertEqual(research.report['selected'], {})


if __name__ == '__main__':
    unittest.main()
