"""Research-only binary move hurdle using the shared daily training sample."""
import numpy as np


class MoveHurdle:
    """P(y != 0 | X) times E[y | y != 0, X], in original return units."""
    def __init__(self, parameters):
        self.parameters = dict(parameters)

    def fit(self, X, y):
        from lightgbm import LGBMClassifier, LGBMRegressor
        y = np.asarray(y)
        moving = y != 0
        params = self.parameters
        common = dict(learning_rate=params['learning_rate'], max_depth=params['depth'],
            num_leaves=min(63, 2**params['depth']), min_child_samples=params['min_data_in_leaf'],
            reg_lambda=params['l2_leaf_reg'], random_state=params.get('random_seed', 42),
            n_jobs=params.get('thread_count', 4), verbosity=-1)
        self.probability = float(moving.mean())
        self.classifier = None
        if moving.any() and not moving.all():
            self.classifier = LGBMClassifier(n_estimators=max(1, params['iterations']//2), **common)
            self.classifier.fit(X, moving.astype(int))
        self.conditional = float(y[moving].mean()) if moving.any() else 0.
        self.regressor = None
        if moving.sum() >= 2 and np.ptp(y[moving]) > 0:
            self.regressor = LGBMRegressor(n_estimators=params['iterations'], **common)
            self.regressor.fit(X[moving], y[moving])
        return self

    def predict(self, X):
        probability = (self.classifier.predict_proba(X)[:, 1] if self.classifier is not None
                       else self.probability)
        conditional = (self.regressor.predict(X) if self.regressor is not None
                       else np.full(len(X), self.conditional))
        return probability*conditional


def fit(batches, n_days, parameters, cap, seed):
    from correlation_boosting import sample_training_days
    X, y, _ = sample_training_days(batches, n_days, cap, seed)
    return MoveHurdle(parameters).fit(X, y), len(y)
