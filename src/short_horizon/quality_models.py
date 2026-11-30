"""Alternative compact estimators with the same fit/predict contract."""
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor


class ScaledModel:
    def __init__(self, estimator, scale):
        self.estimator, self.scale = estimator, scale

    def predict(self, X):
        return self.estimator.predict(X)/self.scale


class BlendedModel:
    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([model.predict(X) for model in self.models], axis=0)


def fit_variant(batches, n_days, params, variant, cap=500_000, seed=42):
    """Use the shared daily sampling contract for deployable training variants."""
    from correlation_boosting import sample_training_days, fit_correlation_model
    if variant == 'correlation':
        model, rows, _, _ = fit_correlation_model(batches, n_days, params,
                                                 max_fit_rows=cap, seed=seed)
        return model, rows
    X, y, sizes = sample_training_days(batches, n_days, cap, seed)
    weights = day_weights(y, sizes) if variant in ('weighted', 'huber_weighted') else None
    if variant == 'hurdle':
        model = HurdleModel(params).fit(X, y, sample_weight=weights)
    elif variant in ('lightgbm', 'blend'):
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=params['iterations'], learning_rate=params['learning_rate'],
            max_depth=params['depth'], num_leaves=min(63, 2**params['depth']),
            min_child_samples=params['min_data_in_leaf'], reg_lambda=params['l2_leaf_reg'],
            random_state=seed, n_jobs=params.get('thread_count', 4), verbosity=-1).fit(X, y)
        if variant == 'blend':
            base = CatBoostRegressor(**dict(params, loss_function='RMSE')).fit(X, y)
            model = BlendedModel([base, model])
    elif variant in ('weighted', 'huber', 'huber_weighted', 'rmse'):
        huber = variant in ('huber', 'huber_weighted')
        scale = 10_000 if huber else 1.
        settings = dict(params, loss_function='Huber:delta=1.0' if huber else 'RMSE')
        model = ScaledModel(CatBoostRegressor(**settings).fit(X, y*scale, sample_weight=weights), scale)
    else:
        raise ValueError(f'Unknown training variant: {variant}')
    return model, len(y)


def day_weights(y, sizes):
    """Inverse clipped-target variance and sample count per training day.

    This approximates equal-day standardized MSE; raw weight mass is larger
    for low-variance days. Normalizing each day separately would cancel the
    inverse-variance factor and is deliberately not done.
    """
    y = np.asarray(y, float)
    if sum(sizes) != len(y) or min(sizes) < 2:
        raise ValueError('Need contiguous days containing at least two samples')
    result = np.empty(len(y))
    offset = 0
    variances = []
    for n in sizes:
        variances.append(float(np.var(y[offset:offset+n])))
        offset += n
    # Equal-day total AND inverse-day variance cannot both hold: normalized
    # within-day constants cancel. Use equal day mass / variance explicitly.
    floor = max(float(np.median(variances))*.01, 1e-16)
    offset = 0
    for n, variance in zip(sizes, variances):
        result[offset:offset+n] = 1/(n*max(variance, floor))
        offset += n
    return result/result.mean()


class HurdleModel:
    """E[y|x] = P(down|x) E[y|down,x] + P(up|x) E[y|up,x]."""
    def __init__(self, params):
        self.params = dict(params)

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        labels = np.sign(y).astype(int)+1
        classifier_params = dict(self.params, loss_function='MultiClass')
        self.classes = np.unique(labels)
        self.classifier = None
        if len(self.classes) > 1:
            self.classifier = CatBoostClassifier(**classifier_params)
            self.classifier.fit(X, labels, sample_weight=sample_weight)
        self.regressors = {}
        for label in (0, 2):
            mask = labels == label
            if mask.any() and np.ptp(y[mask]) == 0:
                self.regressors[label] = float(y[mask][0])
            elif mask.sum() >= 2:
                model = CatBoostRegressor(**dict(self.params, loss_function='RMSE'))
                model.fit(X[mask], y[mask], sample_weight=None if sample_weight is None else sample_weight[mask])
                self.regressors[label] = model
        return self

    def predict(self, X, **kwargs):
        probability = (self.classifier.predict_proba(X, **kwargs) if self.classifier is not None
                       else np.ones((len(X), 1)))
        output = np.zeros(len(X))
        for index, label in enumerate(self.classes):
            if label in self.regressors:
                estimator = self.regressors[label]
                conditional = estimator.predict(X, **kwargs) if hasattr(estimator, 'predict') else estimator
                output += probability[:, index]*(np.minimum(conditional, 0.) if label == 0
                                                 else np.maximum(conditional, 0.))
        return output
