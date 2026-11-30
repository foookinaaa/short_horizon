"""Past-only linear priors followed by a nonlinear correction model.

The pool must retain raw training returns. Every internal prefix estimates its
own clipping, scaling and day weights; a full-day gap purges horizon overlap.
"""
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

RAW_TARGET_LIMIT = float(np.finfo(np.float32).max)


class RidgeReturn:
    def __init__(self, names, threads=2, ridge=1000.):
        self.names, self.threads, self.ridge = tuple(names), threads, ridge
        self.volatility_index = next((self.names.index(n) for n in
            ('volatility_60s_bps', 'q2_move_rate_60s') if n in self.names), None)

    def design(self, X):
        z = np.clip((np.asarray(X, np.float32)-self.mean)/self.scale, -5., 5.)
        volatility = (z[:, self.volatility_index] if self.volatility_index is not None
                      else np.zeros(len(X), np.float32))
        return np.column_stack((np.ones(len(X), np.float32), z, np.tanh(z),
                                z*np.clip(volatility[:, None], -3., 3.))).astype(float)

    def fit(self, X, raw_y, sizes):
        from quality_models import day_weights
        raw_y = np.asarray(raw_y, float)
        if not len(X) or sum(sizes) != len(X) or len(raw_y) != len(X):
            raise ValueError('Need contiguous aligned training days')
        self.clip = tuple(np.quantile(raw_y, [.001, .999]))
        y = np.clip(raw_y, *self.clip)
        self.target_mean, self.target_scale = float(y.mean()), max(float(y.std()), 1e-12)
        self.mean = np.mean(X, axis=0, dtype=float).astype(np.float32)
        self.scale = np.maximum(np.std(X, axis=0, dtype=float), 1e-8).astype(np.float32)
        weights = day_weights(y, sizes)
        width = 1+3*X.shape[1]
        gram, rhs = np.zeros((width, width)), np.zeros(width)
        with threadpool_limits(limits=self.threads, user_api='blas'):
            for a in range(0, len(y), 32_768):
                b = min(a+32_768, len(y))
                Z = self.design(X[a:b])
                w = weights[a:b]
                gram += Z.T@(Z*w[:, None])
                rhs += Z.T@(w*((y[a:b]-self.target_mean)/self.target_scale))
            gram.flat[::width+1] += self.ridge
            gram[0, 0] -= self.ridge  # no intercept penalty
            self.coefficients = solve(gram, rhs, assume_a='pos')
        return self

    def predict(self, X):
        prediction = np.empty(len(X))
        with threadpool_limits(limits=self.threads, user_api='blas'):
            for a in range(0, len(X), 32_768):
                b = min(a+32_768, len(X))
                prediction[a:b] = self.design(X[a:b])@self.coefficients
        return prediction*self.target_scale+self.target_mean


def prefix_predictions(X, y, sizes, names, threads=2, prior_factory=RidgeReturn):
    if len(sizes) < 6 or min(sizes) < 2 or sum(sizes) != len(y):
        raise ValueError('Need at least six contiguous training days')
    offsets = np.r_[0, np.cumsum(sizes)]
    warmup = min(5, len(sizes)-4)
    # More frequent early refreshes retain almost all corrector rows without
    # leaving the first several weeks on a single very short fitted prior.
    boundaries = np.unique(np.r_[warmup, np.clip(np.rint(
        np.array([.1, .25, .5, .75, 1.])*len(sizes)).astype(int), warmup, len(sizes))])
    predictions = np.full(len(y), np.nan)
    lineage = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        # Exclude the entire day immediately before the prediction block.
        # Thus even 8s labels from the last fitted day have matured in time.
        train_stop = start-1
        model = prior_factory(names, threads).fit(X[:offsets[train_stop]], y[:offsets[train_stop]], sizes[:train_stop])
        predictions[offsets[start]:offsets[stop]] = model.predict(X[offsets[start]:offsets[stop]])
        lineage.append(dict(train_stop_day_exclusive=int(train_stop), prediction_start_day=int(start),
                            prediction_stop_day_exclusive=int(stop), gap_days=1))
    return predictions, int(offsets[warmup]), lineage


class LinearStack:
    def __init__(self, prior, corrector, lineage):
        self.prior, self.corrector, self.lineage = prior, corrector, lineage

    def predict(self, X):
        values = np.column_stack((X, self.prior.predict(X).astype(np.float32)))
        return self.corrector.predict(values)


def fit(batches, n_days, parameters, cap, seed, names):
    from correlation_boosting import sample_training_days
    from lightgbm import LGBMRegressor
    X, y, sizes = sample_training_days(batches, n_days, cap, seed)
    if not np.isfinite(y).all() or np.any(np.abs(y) >= RAW_TARGET_LIMIT):
        raise ValueError('Expected finite raw log returns')
    threads = parameters.get('thread_count', 2)
    prediction, start, lineage = prefix_predictions(X, y, sizes, names, threads)
    if not np.isfinite(prediction[start:]).all():
        raise ValueError('Missing chronological out-of-fold priors')
    prior = RidgeReturn(names, threads).fit(X, y, sizes)
    clip = tuple(np.quantile(y, [.001, .999]))
    values = np.column_stack((X[start:], prediction[start:].astype(np.float32)))
    p = parameters
    corrector = LGBMRegressor(n_estimators=p['iterations'], learning_rate=p['learning_rate'],
        max_depth=p['depth'], num_leaves=min(63, 2**p['depth']), min_child_samples=p['min_data_in_leaf'],
        reg_lambda=p['l2_leaf_reg'], random_state=seed, n_jobs=threads, verbosity=-1)
    corrector.fit(values, np.clip(y[start:], *clip))
    return LinearStack(prior, corrector, lineage), len(y)
