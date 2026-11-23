"""Protect the 8s research from reusing donor labels or Kalman states."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
import eth_8s_search as research
from kalman import filter_imbalance


class Eth8sSearchTests(unittest.TestCase):
    def test_cached_observations_rebuild_eth_8s_kalman(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'book/ETHUSDT_PERP'
            folder.mkdir(parents=True)
            book = pl.DataFrame({'ts': [1000, 1500, 2000], 'bid_qty': [1., 5., 1.],
                                 'ask_qty': [3., 1., 5.]})
            book.write_parquet(folder/'1970-01-01.parquet')
            search = object.__new__(research.Search)
            donor = unittest.mock.Mock()
            donor.observations.return_value = pl.DataFrame({'ts': book['ts'],
                'imbalance_kalman': [99.]*3, 'imbalance_residual': [99.]*3})
            search._observation_search = donor
            with patch.object(research, 'DATA', root):
                actual = search.observations('1970-01-01', ['imbalance_kalman','imbalance_residual'])
            imbalance = (book['bid_qty']-book['ask_qty'])/(book['bid_qty']+book['ask_qty'])
            expected = filter_imbalance(book['ts'].to_numpy(), imbalance.to_numpy(), **research.KALMAN)
            np.testing.assert_allclose(actual['imbalance_kalman'], expected[0])
            np.testing.assert_allclose(actual['imbalance_residual'], expected[1])
            self.assertEqual(research.KALMAN['q'], .01)

    def test_day_reads_8s_target_and_purges_8010ms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'targets/ETHUSDT_PERP'
            folder.mkdir(parents=True)
            # A shorter horizon would permit all three rows; the 8s label purges two.
            pl.DataFrame({'ts': [1000, 2000, 3000], 'y_8s': [.01, .02, .03],
                          'y_500ms': [-1., -1., -1.]}).write_parquet(folder/'1970-01-01.parquet')
            search = object.__new__(research.Search)
            search.observations = lambda *_: pl.DataFrame({'ts': [1000, 2000, 3000], 'imbalance': [0., .1, .2]})
            with patch.object(research, 'DATA', root):
                ts, X, y = search.day('1970-01-01', ['imbalance'], (-.5, .5), 10000)
            np.testing.assert_array_equal(ts, [1000])
            np.testing.assert_allclose(y, [.01])

    def test_search_cannot_access_holdout(self):
        with self.assertRaises(ValueError):
            research.Search.observations(None, '2026-07-15', ['imbalance'])
        with self.assertRaises(ValueError):
            research.source_signature('2026-07-15')


    def test_two_fold_median_pruning_uses_same_prefix(self):
        import optuna
        pruner = research.TwoFoldMedianPruner()
        study = optuna.create_study(direction='maximize', pruner=pruner)
        for i in range(5):
            study.add_trial(optuna.trial.create_trial(value=.2, intermediate_values={0:.4,1:.2,2:.2}))
        weak = optuna.trial.create_trial(state=optuna.trial.TrialState.RUNNING,
                                         intermediate_values={0:.4,1:.19})
        strong = optuna.trial.create_trial(state=optuna.trial.TrialState.RUNNING,
                                           intermediate_values={0:.4,1:.21})
        first_fold = optuna.trial.create_trial(state=optuna.trial.TrialState.RUNNING,
                                               intermediate_values={0:.1})
        self.assertTrue(pruner.prune(study, weak))
        self.assertFalse(pruner.prune(study, strong))
        self.assertFalse(pruner.prune(study, first_fold))
        startup = optuna.create_study(direction='maximize', pruner=pruner)
        self.assertFalse(pruner.prune(startup, weak))

    def test_cached_trial_replays_fold_metrics(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            search = object.__new__(research.Search)
            search.cache = Path(tmp)
            (search.cache/'manifest.json').write_text('{}')
            old = dict(name='cached',features=['imbalance'],params=research.BASE_PARAMS,
                       full=False,data_signature='fixture',fold_means=[.3,.2,.1])
            search.report = dict(data_signature='fixture',experiments=[old])
            trial = Mock()
            self.assertIs(search.evaluate('cached',['imbalance'],trial=trial),old)
            trial.set_user_attr.assert_called_once_with('fold_means',[.3,.2,.1])
            self.assertEqual([c.kwargs['step'] for c in trial.report.call_args_list],[0,1,2])
            np.testing.assert_allclose([c.args[0] for c in trial.report.call_args_list],[.3,.25,.2])


if __name__ == '__main__':
    unittest.main()
