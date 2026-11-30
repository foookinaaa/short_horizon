"""Competition-grid scoring and paired, day-block uncertainty estimates."""
import numpy as np
import polars as pl

from common import grid_points


def correlation(prediction, target):
    p, y = np.asarray(prediction, float), np.asarray(target, float)
    if p.shape != y.shape or p.ndim != 1 or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('Need finite aligned prediction and target vectors')
    return float(np.corrcoef(p, y)[0, 1]) if len(y) > 1 and p.std() > 0 and y.std() > 0 else 0.


def score_day(day, targets, horizon, prediction_ts, prediction, clip):
    """Score every finite supplied target on the fixed grid, including day end.

    Missing/nonfinite predictions are zero. Only labels, never feature
    availability, determine the scored rows. Training-boundary purging belongs
    in training, not this official evaluation function.
    """
    grid = grid_points(day)
    ts, p = np.asarray(prediction_ts), np.asarray(prediction, float)
    if ts.ndim != 1 or p.shape != ts.shape or len(np.unique(ts)) != len(ts):
        raise ValueError('Prediction timestamps must be unique and aligned')
    index = np.searchsorted(grid, ts)
    hit = (index < len(grid)) & (grid[np.minimum(index, len(grid)-1)] == ts)
    if not hit.all():
        raise ValueError('Predictions must be on the requested daily grid')
    if targets['ts'].null_count() or targets['ts'].n_unique() != targets.height:
        raise ValueError('Target timestamps must be unique and non-null')
    aligned = pl.DataFrame({'ts': grid}).join(targets.select('ts', horizon), on='ts', how='left')
    y = aligned[horizon].to_numpy().astype(float)
    dense = np.zeros(len(grid))
    dense[index] = np.where(np.isfinite(p), p, 0.)
    valid = np.isfinite(y)
    return dict(date=day, correlation=correlation(dense[valid], np.clip(y[valid], *clip)),
                n_pairs=int(valid.sum()), prediction_rows=int(np.isfinite(p).sum()),
                missing_predictions=int(np.sum(valid))-int(np.sum(valid[index] & np.isfinite(p))))


def paired_summary(candidate, baseline, seed=42, repetitions=2000, block_days=7):
    """Moving-block bootstrap of aligned daily gains; no row-level iid claim."""
    a = {(r.get('fold', 0), r['date']): r['correlation'] for r in candidate}
    b = {(r.get('fold', 0), r['date']): r['correlation'] for r in baseline}
    if set(a) != set(b) or not a:
        raise ValueError('Paired comparisons require identical scored days and folds')
    keys = sorted(a)
    gain = np.array([a[k]-b[k] for k in keys])
    folds = sorted({k[0] for k in keys})
    groups = [gain[[i for i, k in enumerate(keys) if k[0] == f]] for f in folds]
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions)
    for i in range(repetitions):
        pieces = []
        for g in groups:
            size = min(block_days, len(g))
            starts = rng.integers(0, len(g)-size+1, size=int(np.ceil(len(g)/size)))
            pieces.append(np.concatenate([g[s:s+size] for s in starts])[:len(g)])
        draws[i] = np.concatenate(pieces).mean()
    return dict(mean_gain=float(gain.mean()), improved_days=int(np.sum(gain > 0)),
                days=len(gain), fold_gains=[float(g.mean()) for g in groups],
                block_days=block_days, ci95=np.quantile(draws, [.025, .975]).tolist())
