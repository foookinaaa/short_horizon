"""Matched LightGBM objective experiments with explicit tree geometry."""
import numpy as np


class ReturnModel:
    def __init__(self, estimator, center, scale):
        self.estimator, self.center, self.scale = estimator, center, scale

    def predict(self, X):
        return self.estimator.predict(X)*self.scale+self.center


def fit(batches, n_days, parameters, cap, seed):
    from correlation_boosting import sample_training_days
    from day_normalized_model import normalize_days
    from lightgbm import LGBMRegressor
    X, y, sizes = sample_training_days(batches, n_days, cap, seed)
    y = np.asarray(y, float)
    if not np.isfinite(y).all() or len(y) != sum(sizes):
        raise ValueError('Need finite aligned training labels')
    center, scale = float(y.mean()), max(float(y.std()), 1e-12)
    p = parameters
    objective = p.get('quality_objective', 'regression')
    if objective not in ('regression', 'huber'):
        raise ValueError('Choose regression or huber')
    labels = (normalize_days(y, sizes) if p.get('normalize_training_days', False)
              else (y-center)/scale)
    estimator = LGBMRegressor(objective=objective, alpha=.9,
        n_estimators=p['iterations'], learning_rate=p['learning_rate'],
        max_depth=p['depth'], num_leaves=p['num_leaves'],
        min_child_samples=p['min_data_in_leaf'], reg_lambda=p['l2_leaf_reg'],
        colsample_bytree=p['feature_fraction'], max_bin=p.get('max_bin', 255),
        random_state=seed, n_jobs=p.get('thread_count', 4), verbosity=-1,
        deterministic=True, force_col_wise=True)
    estimator.fit(X, labels)
    # A fixed positive training-only scale preserves Pearson and makes later
    # comparisons/blends use return-sized predictions. No inference-day labels.
    return ReturnModel(estimator, center, scale), len(y)
