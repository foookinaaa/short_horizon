from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import continue_quality_target as controller


class ContinuationTests(unittest.TestCase):
    def test_density_resume_does_not_repeat_pilots_or_initial_diagnostics(self):
        for achieved in (True, False):
            with patch.object(sys, 'argv', ['continue', '--resume-scale']), \
                 patch.object(controller, 'density_round', return_value=achieved) as density, \
                 patch.object(controller, 'run') as run, patch.object(controller, 'state') as state, \
                 patch.object(controller, 'TargetResearch', return_value=SimpleNamespace(path='progress')):
                controller.main()
                density.assert_called_once_with('_resumed')
                run.assert_not_called()
                self.assertEqual(state.call_count, 0 if achieved else 1)


if __name__ == '__main__':
    unittest.main()
