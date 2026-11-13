"""Batched interventional permutation SHAP for arbitrary numeric predictors."""
import numpy as np


def permutation_interventional_shap(predict, X, background, permutation_pairs=16,
                                    seed=42, batch_rows=64):
    """Average random feature orders and their reverses over a fixed background.

    Attributions are sampled approximations; full permutation paths telescope,
    guaranteeing prediction reconstruction independently of sample count.
    Coalition evaluations are cached and batched across explained rows.
    """
    X, background = np.asarray(X, dtype=float), np.asarray(background, dtype=float)
    if (X.ndim != 2 or background.ndim != 2 or X.shape[1] != background.shape[1]
            or not len(X) or not len(background) or not X.shape[1]
            or permutation_pairs < 1 or batch_rows < 1
            or not np.isfinite(X).all() or not np.isfinite(background).all()):
        raise ValueError("Need finite nonempty aligned matrices and positive sampling settings")
    n, p = X.shape
    expected = float(np.asarray(predict(background)).mean())
    full_prediction = np.asarray(predict(X), dtype=float).reshape(-1)
    if full_prediction.shape != (n,) or not np.isfinite(full_prediction).all() or not np.isfinite(expected):
        raise ValueError("Predictor must return one finite scalar per row")
    cache = {0: np.full(n, expected), (1 << p)-1: full_prediction}

    def value(mask):
        if mask not in cache:
            observed = [j for j in range(p) if mask & (1 << j)]
            result = np.empty(n)
            for start in range(0, n, batch_rows):
                stop = min(n, start+batch_rows)
                mixed = np.broadcast_to(background, (stop-start, *background.shape)).copy()
                mixed[:, :, observed] = X[start:stop, observed][:, None, :]
                prediction = np.asarray(predict(mixed.reshape(-1, p)), dtype=float)
                if prediction.size != (stop-start)*len(background) or not np.isfinite(prediction).all():
                    raise ValueError("Predictor returned invalid coalition predictions")
                result[start:stop] = prediction.reshape(stop-start, len(background)).mean(axis=1)
            cache[mask] = result
        return cache[mask]

    rng = np.random.default_rng(seed)
    contributions = np.zeros((n, p))
    for _ in range(permutation_pairs):
        order = rng.permutation(p)
        for path in (order, order[::-1]):
            mask = 0
            for j in path:
                next_mask = mask | (1 << int(j))
                contributions[:, j] += value(next_mask)-value(mask)
                mask = next_mask
    contributions /= 2*permutation_pairs
    np.testing.assert_allclose(contributions.sum(axis=1)+expected, full_prediction,
                               rtol=1e-7, atol=1e-10)
    return contributions, expected
