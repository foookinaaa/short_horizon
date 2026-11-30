import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
spec = importlib.util.spec_from_file_location('quality_driver', ROOT/'tools/run_complete_quality_research.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
from common import TARGET_INSTRUMENTS, HORIZONS


class QualityDriverTests(unittest.TestCase):
    def run_driver(self, primary, extended):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            instances = []
            for index, value in enumerate((primary, extended)):
                folder = root/str(index)
                folder.mkdir()
                report = {'confirmation': {f'{instrument}/{horizon}':
                          dict(baseline=.23, candidate=value, features=30)
                          for instrument in TARGET_INSTRUMENTS for horizon in HORIZONS}}
                path = folder/'report.json'
                path.write_text(json.dumps(report))
                instances.append(SimpleNamespace(path=path, cache=folder))

            def research(blocks):
                return instances[0 if blocks == driver.PRIMARY else 1]

            with patch.object(driver, 'research', side_effect=research), \
                 patch.object(driver, 'execute') as execute, \
                 patch.object(driver, 'status') as status, \
                 patch.object(sys, 'argv', ['driver', '--attach']):
                driver.main()
                return execute.call_args_list, status.call_args

    def test_above_target_exports_without_launching_second_wave(self):
        calls, state = self.run_driver(.251, .26)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[:2], ('export', driver.PRIMARY))
        self.assertEqual(state.args[0], 'complete_above_target')

    def test_missing_target_runs_second_wave_without_claiming_success(self):
        calls, state = self.run_driver(.24, .245)
        self.assertEqual([c.args[0] for c in calls], ['all', 'export'])
        self.assertEqual(calls[-1].args[1], driver.EXTENDED)
        self.assertEqual(state.args[0], 'complete_below_target')

    def test_regressions_never_export_a_configuration(self):
        calls, state = self.run_driver(.229, .228)
        self.assertEqual([c.args[0] for c in calls], ['all'])
        self.assertIsNone(state.kwargs['config'])
        self.assertEqual(state.args[0], 'complete_below_target')

    def test_partial_report_cannot_count_as_a_completed_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'report.json'
            path.write_text(json.dumps({'confirmation': {'one_cell': {'candidate': .5}}}))
            self.assertIsNone(driver.summarize(path))


if __name__ == '__main__':
    unittest.main()
