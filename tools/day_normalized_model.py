"""Equal-day standardized regression as a daily-Pearson training surrogate."""
import numpy as np


def normalize_days(y, sizes):
    y = np.asarray(y, dtype=float)
    if not sizes or min(sizes) < 2 or sum(sizes) != len(y) or not np.isfinite(y).all():
        raise ValueError('Need finite targets in contiguous nonempty training days')
    offsets = np.r_[0, np.cumsum(sizes)]
    scales = np.array([np.std(y[a:b]) for a, b in zip(offsets[:-1], offsets[1:])])
    floor = max(float(np.median(scales))*.01, 1e-8)
    result = np.empty_like(y)
    for a, b, scale in zip(offsets[:-1], offsets[1:], scales):
        result[a:b] = (y[a:b]-y[a:b].mean())/max(scale, floor)
    return result


def fit(batches, n_days, parameters, cap, seed):
    from correlation_boosting import sample_training_days
    from lightgbm import LGBMRegressor
    X, y, sizes = sample_training_days(batches, n_days, cap, seed)
    params = parameters
    estimator = LGBMRegressor(n_estimators=params['iterations'], learning_rate=params['learning_rate'],
        max_depth=params['depth'], num_leaves=min(63, 2**params['depth']),
        min_child_samples=params['min_data_in_leaf'], reg_lambda=params['l2_leaf_reg'],
        random_state=seed, n_jobs=params.get('thread_count', 4), verbosity=-1)
    estimator.fit(X, normalize_days(y, sizes))
    # No inverse transform: the score is Pearson within each day, so positive
    # daily scaling and daily intercepts do not affect the objective. All
    # normalization statistics above use training targets exclusively.
    return estimator, len(y)
