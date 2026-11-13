"""CatBoost tree updates driven by a smooth, equal-day correlation objective."""

import numpy as np


def daily_objective(prediction, target, day_sizes, mse_weight=0.1, variance_epsilon=1e-8):
    """Return loss, its full gradient, and diagnostics in standardized units.

    Rows must be contiguous by day. Variances/covariances use population means.
    Smoothing is inside both variance factors, so this is not exact Pearson.
    """
    p, y = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float)
    sizes = np.asarray(day_sizes, dtype=int)
    if (p.ndim != 1 or p.shape != y.shape or not len(sizes)
            or sizes.ndim != 1 or np.any(sizes < 2) or sizes.sum() != len(y)
            or not np.isfinite(p).all() or not np.isfinite(y).all()
            or not 0 <= mse_weight <= 1 or not np.isfinite(variance_epsilon)
            or variance_epsilon <= 0):
        raise ValueError("Need finite aligned vectors, days with >=2 rows, and valid objective settings")
    gradient = np.empty_like(p)
    mses, smooth_correlations, correlations = [], [], []
    start = 0
    for size in sizes:
        stop = start + size
        pd, yd = p[start:stop], y[start:stop]
        pc, yc = pd - pd.mean(), yd - yd.mean()
        vp, vy = np.mean(pc * pc), np.mean(yc * yc)
        covariance = np.mean(pc * yc)
        denominator = np.sqrt((vp + variance_epsilon) * (vy + variance_epsilon))
        rho = covariance / denominator
        diff = pd - yd
        mses.append(0.5 * np.mean(diff * diff))
        smooth_correlations.append(rho)
        correlations.append(covariance / np.sqrt(vp * vy) if vp > 0 and vy > 0 else 0.)
        correlation_gradient = (yc / denominator - rho * pc / (vp + variance_epsilon)) / size
        gradient[start:stop] = (mse_weight * diff / size
                                - (1 - mse_weight) * correlation_gradient) / len(sizes)
        start = stop
    half_mse, smooth_corr = float(np.mean(mses)), float(np.mean(smooth_correlations))
    loss = mse_weight * half_mse + (1 - mse_weight) * (1 - smooth_corr)
    return loss, gradient, dict(half_mse=half_mse, smooth_daily_corr=smooth_corr,
                                daily_corr=float(np.mean(correlations)))


def sample_training_days(batches, n_days, max_fit_rows=500_000, seed=42):
    """Match experiments.fit_model sampling, retaining contiguous day sizes."""
    if n_days < 1 or max_fit_rows // n_days < 2:
        raise ValueError("Training cap must allow at least two sampled rows per day")
    allowance = max_fit_rows // n_days
    rng = np.random.default_rng(seed)
    xs, ys, sizes = [], [], []
    for batch in batches:
        index = np.arange(len(batch.y))
        if len(index) > allowance:
            index = np.sort(rng.choice(index, size=allowance, replace=False))
        if len(index) < 2:
            raise ValueError(f"Insufficient training observations on {batch.date}")
        xs.append(batch.X[index])
        ys.append(batch.y[index])
        sizes.append(len(index))
    if not xs:
        raise ValueError("No usable training observations")
    return np.concatenate(xs), np.concatenate(ys), sizes


def fit_correlation_model(batches, n_days, catboost_params, max_fit_rows=500_000,
                          seed=42, warmup_trees=20, mse_weight=0.1,
                          variance_epsilon=1e-8, step_size=0.05,
                          max_halvings=12, log_every=10):
    """Fit warm-up plus gradient trees; return a single log-return predictor.

    All step selection uses sampled training data only. The negative gradient
    is multiplied by sample count to keep update targets on a practical scale.
    The single-tree RMSE fits approximate the gradient; no Pearson Hessian is
    claimed. Backtracking requires a strict decrease of the actual objective.
    """
    from catboost import CatBoostRegressor, sum_models

    params = dict(catboost_params)
    total_trees = params.get("iterations", 150)
    if (not 1 <= warmup_trees <= total_trees or not np.isfinite(step_size)
            or step_size <= 0 or max_halvings < 0 or log_every < 1):
        raise ValueError("Invalid warm-up, step size, or backtracking settings")
    X, raw_y, sizes = sample_training_days(batches, n_days, max_fit_rows, seed)
    mean, scale = float(raw_y.mean()), float(raw_y.std())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training targets need a finite, positive standard deviation")
    y = (raw_y - mean) / scale
    weights = np.repeat(len(y) / (len(sizes) * np.asarray(sizes)), sizes)
    params.update(loss_function="RMSE", use_best_model=False)
    warmup_params = dict(params, iterations=warmup_trees)
    warmup = CatBoostRegressor(**warmup_params).fit(X, y, sample_weight=weights)
    thread_count = params.get("thread_count", 4)
    prediction = warmup.predict(X, thread_count=thread_count)
    models, coefficients = [warmup], [1.]
    loss, gradient, diagnostics = daily_objective(prediction, y, sizes, mse_weight, variance_epsilon)
    history = [dict(stage="warmup", trees=warmup_trees, loss=loss, step=0., **diagnostics)]
    print(f"Warm-up | trees={warmup_trees} loss={loss:.6f} train daily corr={diagnostics['daily_corr']:.6f}", flush=True)
    status = "tree_budget_reached"
    update_params = dict(params, iterations=1, learning_rate=1., boost_from_average=False,
                         allow_const_label=True)
    for update in range(1, total_trees - warmup_trees + 1):
        tree = CatBoostRegressor(**update_params).fit(X, -len(y) * gradient)
        direction = tree.predict(X, thread_count=thread_count)
        step = step_size
        for _ in range(max_halvings + 1):
            candidate = prediction + step * direction
            candidate_loss, candidate_gradient, candidate_diagnostics = daily_objective(
                candidate, y, sizes, mse_weight, variance_epsilon)
            if np.isfinite(candidate_loss) and candidate_loss < loss:
                break
            step *= 0.5
        else:
            status = "no_decreasing_step"
            print(f"Stopped: no decreasing step after {max_halvings} halvings", flush=True)
            break
        prediction, loss, gradient = candidate, candidate_loss, candidate_gradient
        diagnostics = candidate_diagnostics
        models.append(tree)
        coefficients.append(step)
        history.append(dict(stage="correlation_update", trees=warmup_trees + update,
                            loss=loss, step=step, **diagnostics))
        if update == 1 or update % log_every == 0 or warmup_trees + update == total_trees:
            print(f"Trees={warmup_trees + update} loss={loss:.6f} "
                  f"train daily corr={diagnostics['daily_corr']:.6f} step={step:g}", flush=True)
    model = sum_models(models, weights=coefficients)
    np.testing.assert_allclose(model.predict(X, thread_count=thread_count), prediction,
                               rtol=1e-10, atol=1e-10)
    model_scale, model_bias = model.get_scale_and_bias()
    model.set_scale_and_bias(model_scale * scale, model_bias * scale + mean)
    np.testing.assert_allclose(model.predict(X, thread_count=thread_count),
                               prediction * scale + mean, rtol=1e-10, atol=1e-12)
    print(f"Training finished: {status}; {model.tree_count_} trees", flush=True)
    return model, len(y), history, status
