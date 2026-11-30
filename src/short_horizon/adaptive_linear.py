"""Adaptive linear price forecasts with observation-only delayed updates.

The supplied targets are deliberately never used. Labels are approximate
returns reconstructed from the observed 100ms quotes, with the same 10ms
latency and horizon. This makes the state reproducible during inference when
target files do not exist. It is a separate model from imbalance smoothing.
"""
import numpy as np


def adaptive_predictions(ts, X, quote_ts, mid, horizon_ms, q=1e-4, r=1., initial_variance=1.):
    """Online Kalman regression in basis points, updating only matured labels.

    Every pending feature row is used once, after both endpoints of its price
    proxy are observable. Updates precede prediction at the same timestamp.
    Initialization uses no fitted coefficient or future label.
    """
    ts = np.asarray(ts, dtype=np.int64)
    X = np.asarray(X, float)
    quote_ts = np.asarray(quote_ts, dtype=np.int64)
    mid = np.asarray(mid, float)
    if (X.ndim != 2 or len(ts) != len(X) or len(quote_ts) != len(mid)
            or np.any(np.diff(ts) <= 0) or np.any(np.diff(quote_ts) <= 0)
            or not np.isfinite(X).all() or horizon_ms <= 0 or q < 0 or r <= 0 or initial_variance <= 0):
        raise ValueError('Need finite aligned features, sorted quotes and positive state settings')
    result = np.zeros(len(ts))
    width = X.shape[1]
    weights = np.zeros(width)
    covariance = np.eye(width)*initial_variance
    identity = np.eye(width)
    start = np.searchsorted(quote_ts, ts+10, side='right')-1
    stop = np.searchsorted(quote_ts, ts+10+horizon_ms, side='right')-1
    pending = 0
    previous = ts[0] if len(ts) else 0
    for i, now in enumerate(ts):
        covariance += q*(now-previous)/500*identity
        while pending < i and ts[pending]+10+horizon_ms <= now:
            a, b = start[pending], stop[pending]
            if a >= 0 and b >= 0 and np.isfinite(mid[a]) and np.isfinite(mid[b]) and min(mid[a], mid[b]) > 0:
                target = np.clip(10_000*np.log(mid[b]/mid[a]), -50., 50.)
                x = X[pending]
                projected = covariance@x
                gain = projected/(r+x@projected)
                weights += gain*(target-x@weights)
                covariance -= np.outer(gain, projected)
                covariance = .5*(covariance+covariance.T)
            pending += 1
        result[i] = X[i]@weights/10_000
        previous = now
    return result
