from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import third_quality_round as controller


class ThirdRoundTests(unittest.TestCase):
    def exercise(self, raw_gain, daily_gain):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'data/quality_research').mkdir(parents=True)
            specifications = controller.policy.geometry_specifications()
            raw, daily = specifications[0], specifications[-1]
            private = root/f"feature_exploration_geometry_{raw['model_revision']}"
            private.mkdir()
            rows = [dict(instrument='1000PEPEUSDT_PERP', horizon='y_500ms',
                         specification=spec, score=baseline+gain)
                    for spec, baseline, gain in [(raw, .3, raw_gain), (daily, .2, daily_gain)]]
            (private/'progress.json').write_text(json.dumps(dict(trials=rows)))
            controls = [dict(specification=dict(features='combined', variant=variant,
                                               cap=2_000_000, window=180), score=score)
                        for variant, score in [('lightgbm', .3), ('lightgbm_day_normalized', .2)]]
            research = SimpleNamespace(root=root, pilots=Mock(return_value=controls))
            child = SimpleNamespace(poll=lambda: 0, returncode=0)
            with patch.object(controller.policy, 'ROOT', root), \
                 patch.object(controller.policy, 'geometry_specifications', return_value=specifications), \
                 patch.object(controller.policy, 'TargetResearch', return_value=research), \
                 patch.object(controller.subprocess, 'Popen', return_value=child), \
                 patch.object(controller, 'pilots') as pilots, \
                 patch.object(controller, 'check', return_value=False) as check, \
                 patch.object(controller, 'run') as run, \
                 patch.object(controller, 'state') as state:
                controller.main()
                saved = json.loads((root/'third_geometry_screen.json').read_text())
                return raw, daily, saved, pilots.call_args_list, run.call_args_list, check.call_count, state.call_args

    def test_expand_only_matched_gains_and_never_treat_screen_as_confirmation(self):
        raw, daily, saved, pilots, runs, checks, state = self.exercise(.001, .0001)
        self.assertEqual(saved['retained_names'], [raw['name']])
        self.assertTrue(saved['development_only'])
        self.assertEqual(pilots[0].args[0], [raw])
        self.assertEqual([r.args[0] for r in runs], ['scale'])
        self.assertEqual(checks, 2)
        self.assertEqual(state.args[0], 'needs_fourth_research_round')

    def test_no_gain_does_not_launch_all_target_or_density_fits(self):
        _, _, saved, pilots, runs, checks, _ = self.exercise(-.001, .0001)
        self.assertEqual(saved['retained_names'], [])
        self.assertEqual(pilots, [])
        self.assertEqual(runs, [])
        self.assertEqual(checks, 0)


if __name__ == '__main__':
    unittest.main()
