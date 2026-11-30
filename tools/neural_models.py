"""Small complementary neural regressors; training-only feature transforms."""
import hashlib

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits

EPOCHS = 10
_CACHE = {}


class NeuralReturnModel:
    def __init__(self, seed=42, threads=3):
        self.seed, self.threads = seed, threads

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.width = X.shape[1]
        self.mean, self.scale = float(y.mean()), max(float(y.std()), 1e-12)
        self.transformer = self.estimator = None
        if np.ptp(y) == 0:
            return self
        self.transformer = QuantileTransformer(n_quantiles=min(257, len(X)),
            output_distribution='normal', subsample=min(200_000, len(X)),
            random_state=self.seed, copy=True)
        values = self.transformer.fit_transform(X).astype(np.float32, copy=False)
        labels = ((y-self.mean)/self.scale).astype(np.float32)
        self.estimator = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu',
            alpha=.01, batch_size=min(4096, len(X)), learning_rate_init=.001,
            random_state=self.seed, shuffle=True, early_stopping=False)
        with threadpool_limits(limits=self.threads, user_api='blas'):
            for epoch in range(EPOCHS):
                self.estimator.partial_fit(values, labels)
                if epoch == 0 or (epoch+1) % 5 == 0:
                    print(f'Neural epoch {epoch+1}/{EPOCHS}: loss={self.estimator.loss_:.6f}', flush=True)
        return self

    def predict(self, X):
        if self.estimator is None:
            return np.full(len(X), self.mean)
        values = self.transformer.transform(X).astype(np.float32, copy=False)
        with threadpool_limits(limits=self.threads, user_api='blas'):
            return self.estimator.predict(values)*self.scale+self.mean


def fit(batches, n_days, parameters, variant, cap, seed):
    from correlation_boosting import sample_training_days
    from quality_models import BlendedModel
    from catboost import CatBoostRegressor
    X, y, _ = sample_training_days(batches, n_days, cap, seed)
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(X).data)
    digest.update(np.ascontiguousarray(y).data)
    key = (digest.hexdigest(), X.shape, seed, parameters.get('thread_count', 3))
    if key not in _CACHE:
        if len(_CACHE) >= 16:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = NeuralReturnModel(seed, parameters.get('thread_count', 3)).fit(X, y)
    model = _CACHE[key]
    if variant == 'neural_blend':
        tree = CatBoostRegressor(**dict(parameters, loss_function='RMSE')).fit(X, y)
        model = BlendedModel([tree, model])
    return model, len(y)
