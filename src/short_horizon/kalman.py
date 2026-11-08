import math

import numpy as np


def filter_imbalance(timestamps, observations, q=.1, r=1., initial_variance=1., step_ms=500.):
    """Return filtered observations and raw-minus-filtered residuals.

    Each call starts a fresh state at the first finite observation. Subsequent
    states follow a random walk with process variance q per step_ms; r is
    observation variance. Gaps increase predicted variance in proportion to
    elapsed time. Missing observations skip the measurement update and have
    a NaN residual. Before initialization, both outputs are NaN.

    No parameters are fitted and no future observations are read to calculate
    a state. The first observed state has residual zero and initial_variance
    as its covariance. All timestamps must be finite and strictly increasing.
    """
    if (not all(math.isfinite(v) for v in (q, r, initial_variance, step_ms))
            or q < 0 or r <= 0 or initial_variance < 0 or step_ms <= 0):
        raise ValueError("Need finite q >= 0, r > 0, initial_variance >= 0, and step_ms > 0")
    ts = np.asarray(timestamps, dtype="float64")
    values = np.asarray(observations, dtype="float64")
    if ts.ndim != 1 or values.ndim != 1 or ts.shape != values.shape:
        raise ValueError("Timestamps and observations must be matching one-dimensional arrays")
    if not np.isfinite(ts).all() or (np.diff(ts) <= 0).any():
        raise ValueError("Timestamps must be finite and strictly increasing")

    filtered = np.full(len(values), np.nan)
    residual = np.full(len(values), np.nan)
    # state is the estimate itself, while variance tracks how uncertain it is
    state = None
    variance = float(initial_variance)
    previous_ts = None
    # Python scalars keep the sequential recurrence inexpensive; raw data is
    # still bounded by one day rather than the full training period.
    for i, (timestamp, observed) in enumerate(zip(ts.tolist(), values.tolist())):
        if state is None:
            if math.isfinite(observed):
                state = observed
                filtered[i], residual[i] = state, 0.
        else:
            # predicted estimate stays at the previous estimate
            variance += q * ((timestamp-previous_ts) / step_ms)
            if math.isfinite(observed):
                # how much weight to give the new observation.
                # A larger predicted variance gives the observation more weight.
                # A larger observation noise variance r gives it less.
                gain = variance / (variance+r)
                state += gain * (observed-state)
                variance *= 1.-gain
                residual[i] = observed-state
            filtered[i] = state
        previous_ts = timestamp
    return filtered, residual
