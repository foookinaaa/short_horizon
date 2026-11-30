from pathlib import Path
import json
import pickle
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from explore_neural_quality import assemble_blend, checkpoint
from quality_models import ScaledModel


class Constant:
    width = 1
    feature_names_ = ['a']

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


class NeuralCheckpointReuseTests(unittest.TestCase):
    def test_exact_fits_are_assembled_but_changed_parameters_or_data_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native_report = root/'pilot_90/report.json'
            neural_report = root/'private/pilot_90/report.json'
            native = dict(id='native', instrument='BTCUSDT_PERP', horizon='y_500ms',
                features=['a'], variant='rmse', cap=2_000_000, seed=42, confirmation=False,
                params={'thread_count': 3}, data_signature='signature', daily_scores=[{'fold': 3}])
            pure = dict(native, id='pure', variant='neural')
            for report, result, model in [(native_report, native, ScaledModel(Constant(2.), 1.)),
                                           (neural_report, pure, Constant(4.))]:
                report.parent.mkdir(parents=True)
                report.write_text(json.dumps({'experiments': [result]}))
                path = checkpoint(report, result)
                path.parent.mkdir(parents=True)
                with path.open('wb') as stream:
                    pickle.dump((model, (-.001, .001)), stream)
            row = dict(result_report=str(neural_report), result_id='pure', data_signature='signature')
            self.assertTrue(assemble_blend(root, row))
            path = checkpoint(neural_report, dict(pure, variant='neural_blend'))
            with path.open('rb') as stream:
                model, clip = pickle.load(stream)
            np.testing.assert_array_equal(model.predict(np.ones((3, 1))), 3.)
            self.assertEqual(clip, (-.001, .001))
            self.assertTrue(path.with_suffix('.reuse.json').exists())
            for changes in ({'data_signature': 'changed'}, {'params': {'thread_count': 4}},
                            {'features': ['b']}, {'seed': 7}, {'cap': 500_000}):
                native_report.write_text(json.dumps({'experiments': [dict(native, **changes)]}))
                self.assertFalse(assemble_blend(root, row))


if __name__ == '__main__':
    unittest.main()
