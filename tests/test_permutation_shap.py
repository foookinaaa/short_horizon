import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/short_horizon"))
from permutation_shap import permutation_interventional_shap


class PermutationShapTests(unittest.TestCase):
    def test_many_feature_linear_model_matches_exact_attribution(self):
        rng = np.random.default_rng(42)
        X, background, coefficients = rng.normal(size=(7,17)), rng.normal(size=(9,17)), rng.normal(size=17)
        predict = lambda x: x@coefficients+.3
        values, expected = permutation_interventional_shap(predict,X,background,permutation_pairs=2,batch_rows=3)
        np.testing.assert_allclose(values,(X-background.mean(axis=0))*coefficients,atol=1e-12)
        np.testing.assert_allclose(values.sum(axis=1)+expected,predict(X),atol=1e-12)

    def test_antithetic_pair_is_exact_for_pairwise_interaction(self):
        X = np.array([[2.,3.],[-1.,4.]])
        background = np.array([[0.,2.],[1.,-1.],[3.,4.]])
        predict = lambda x: x[:,0]*x[:,1]
        values, expected = permutation_interventional_shap(predict,X,background,permutation_pairs=1)
        first=.5*(X[:,0]*background[:,1].mean()-expected+predict(X)-X[:,1]*background[:,0].mean())
        np.testing.assert_allclose(values[:,0],first,atol=1e-12)
        np.testing.assert_allclose(values.sum(axis=1)+expected,predict(X),atol=1e-12)

    def test_nonlinear_additivity_and_reproducibility(self):
        rng=np.random.default_rng(2)
        X, background=rng.normal(size=(5,10)),rng.normal(size=(4,10))
        predict=lambda x: np.prod(x[:,:4],axis=1)+np.sin(x[:,4:].sum(axis=1))
        first,expected=permutation_interventional_shap(predict,X,background,permutation_pairs=3)
        second,_=permutation_interventional_shap(predict,X,background,permutation_pairs=3)
        np.testing.assert_array_equal(first,second)
        np.testing.assert_allclose(first.sum(axis=1)+expected,predict(X),atol=1e-12)


if __name__ == '__main__':
    unittest.main()
