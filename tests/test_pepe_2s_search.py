"""Protect the 2s research from reusing donor labels or Kalman states."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/short_horizon'))
import pepe_2s_search as research
from kalman import filter_imbalance


class Pepe2sSearchTests(unittest.TestCase):
    def test_cached_observations_rebuild_pepe_2s_kalman(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'book/1000PEPEUSDT_PERP'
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
            np.testing.assert_allclose(actual['imbalance_kalman'], expected[0], rtol=1e-6)
            np.testing.assert_allclose(actual['imbalance_residual'], expected[1], rtol=1e-6)
            self.assertEqual(research.KALMAN['q'], .003)

    def test_day_reads_2s_target_and_purges_2010ms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'targets/1000PEPEUSDT_PERP'
            folder.mkdir(parents=True)
            # 500ms labels would permit all three rows; the 2s label purges two.
            pl.DataFrame({'ts': [7000, 8000, 9000], 'y_2s': [.01, .02, .03],
                          'y_500ms': [-1., -1., -1.]}).write_parquet(folder/'1970-01-01.parquet')
            search = object.__new__(research.Search)
            search.observations = lambda *_: pl.DataFrame({'ts': [7000, 8000, 9000], 'imbalance': [0., .1, .2]})
            with patch.object(research, 'DATA', root):
                ts, X, y = search.day('1970-01-01', ['imbalance'], (-.5, .5), 10000)
            np.testing.assert_array_equal(ts, [7000])
            np.testing.assert_allclose(y, [.01])

    def test_search_cannot_access_holdout(self):
        with self.assertRaises(ValueError):
            research.Search.observations(None, '2026-07-15', ['imbalance'])
        with self.assertRaises(ValueError):
            research.source_signature('2026-07-15')

    def test_pruning_compares_matching_two_fold_prefix(self):
        complete = research.optuna.trial.TrialState.COMPLETE
        peers = [SimpleNamespace(state=complete, intermediate_values={0: .5, 1: .25})
                 for _ in range(5)]
        study = SimpleNamespace(get_trials=lambda **_: peers)
        pruner = research.TwoFoldMedianPruner()
        # A strong first fold must not replace the current two-fold average.
        weak = SimpleNamespace(last_step=1, intermediate_values={0: .6, 1: .24})
        strong = SimpleNamespace(last_step=1, intermediate_values={0: .3, 1: .26})
        self.assertTrue(pruner.prune(study, weak))
        self.assertFalse(pruner.prune(study, strong))
        peers.pop()
        self.assertFalse(pruner.prune(study, weak))


if __name__ == '__main__':
    unittest.main()
