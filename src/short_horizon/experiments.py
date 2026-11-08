"""Small, day-by-day helpers for the BTC experiment notebook.

Feature definitions, estimator choice, and experiment settings live in the
notebook. These helpers implement chronological splits, fitting, and scoring.
"""
from dataclasses import dataclass
import datetime as dt

import numpy as np
import polars as pl

HORIZON_MS = {"y_500ms": 500, "y_2s": 2_000, "y_8s": 8_000}


def day_range(start, end):
    first, last = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    if last < first:
        raise ValueError("The end date must be on or after the start date")
    return [(first + dt.timedelta(days=i)).isoformat()
            for i in range((last-first).days + 1)]


def expanding_folds(start, end, n_splits=3, validation_days=30):
    """Nonoverlapping validation blocks following expanding training windows."""
    days = day_range(start, end)
    if n_splits < 1 or validation_days < 1 or len(days) <= n_splits * validation_days:
        raise ValueError("Need positive split sizes and at least one initial training day")
    folds = []
    initial = len(days) - n_splits * validation_days
    for i in range(n_splits):
        boundary = initial + i * validation_days
        folds.append({"fold": i+1, "train": days[:boundary],
                      "valid": days[boundary:boundary+validation_days]})
    return folds


def target_stays_before(ts, target, boundary_ms):
    """Purge labels whose 10 ms delay plus target horizon reaches a boundary."""
    if target not in HORIZON_MS:
        raise ValueError(f"Unknown target: {target}")
    return ts + 10 + HORIZON_MS[target] < boundary_ms


def estimate_clip(data_dir, instrument, days, target, quantiles=(.001, .999)):
    """Estimate target limits from training days only, after boundary purging.

    Retains one scalar target per training row for exact NumPy quantiles;
    features and full raw tables are not retained. The full BTC development
    period needs roughly 1.3 GB at peak for these arrays and quantile work.
    """
    if not days or not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("Need training days and increasing quantiles in [0, 1]")
    boundary = dt.datetime.fromisoformat(days[-1]).replace(tzinfo=dt.timezone.utc)
    boundary_ms = int((boundary+dt.timedelta(days=1)).timestamp()) * 1000
    values = []
    for day in days:
        path = data_dir / "targets" / instrument / f"{day}.parquet"
        frame = pl.read_parquet(path, columns=["ts", target])
        ts = frame["ts"].to_numpy()
        raw = frame[target].to_numpy().astype("float64")
        valid = np.isfinite(raw) & target_stays_before(ts, target, boundary_ms)
        values.append(raw[valid])
    raw = np.concatenate(values)
    if not len(raw):
        raise ValueError("No finite training targets for clipping")
    return tuple(float(v) for v in np.quantile(raw, quantiles))


@dataclass
class DayBatch:
    date: str
    ts: np.ndarray
    X: np.ndarray
    y: np.ndarray


def iter_batches(data_dir, instrument, days, target, feature_names,
                 build_features, book_columns, clip):
    """Load only this phase's days; purge label overlap with the next phase.

    build_features(book) must return ts and the selected feature columns.
    No imputation, scaling, or learned preprocessing is performed here.
    """
    if target not in HORIZON_MS:
        raise ValueError(f"Unknown target: {target}")
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("Select at least one feature, without duplicates")
    if not days:
        return
    if list(days) != sorted(set(days)):
        raise ValueError("Days must be sorted and unique")
    boundary = dt.datetime.fromisoformat(days[-1]).replace(tzinfo=dt.timezone.utc)
    boundary_ms = int((boundary+dt.timedelta(days=1)).timestamp()) * 1000
    for day in days:
        book_path = data_dir / "book" / instrument / f"{day}.parquet"
        target_path = data_dir / "targets" / instrument / f"{day}.parquet"
        if not book_path.is_file() or not target_path.is_file():
            raise FileNotFoundError(f"Missing book or target file for {instrument} on {day}")
        book = pl.read_parquet(book_path, columns=list(book_columns))
        targets = pl.read_parquet(target_path, columns=["ts", target])
        features = build_features(book).select("ts", *feature_names)
        for name, frame in [("features", features), ("targets", targets)]:
            if frame["ts"].null_count() or frame["ts"].n_unique() != frame.height:
                raise ValueError(f"Null or duplicate timestamps in {name} on {day}")
        joined = features.join(targets, on="ts", how="inner", validate="1:1").sort("ts")
        ts = joined["ts"].to_numpy()
        X = joined.select(feature_names).to_numpy().astype("float64")
        raw = joined[target].to_numpy().astype("float64")
        valid = np.isfinite(X).all(axis=1) & np.isfinite(raw)
        valid &= target_stays_before(ts, target, boundary_ms)
        if valid.any():
            yield DayBatch(day, ts[valid], X[valid], np.clip(raw[valid], *clip))


class StreamingLinearRegression:
    """OLS with an intercept, fitted from daily batches of arbitrary features."""

    def fit_batches(self, batches):
        gram = rhs = None
        self.n_samples_seen_ = 0
        for batch in batches:
            design = np.column_stack((np.ones(len(batch.y)), batch.X))
            if gram is None:
                gram = np.zeros((design.shape[1], design.shape[1]))
                rhs = np.zeros(design.shape[1])
            gram += design.T @ design
            rhs += design.T @ batch.y
            self.n_samples_seen_ += len(batch.y)
        if not self.n_samples_seen_:
            raise ValueError("No usable training observations")
        coefficients = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        self.intercept_, self.coef_ = coefficients[0], coefficients[1:]
        return self

    def predict(self, X):
        return self.intercept_ + X @ self.coef_


def fit_model(model, batches, n_days, max_fit_rows=500_000, seed=42):
    """Stream OLS; fit other .fit/.predict estimators on a bounded daily sample.

    Sampling applies only to training. All usable validation/test rows are
    evaluated. Each training day gets the same maximum sampling allowance.
    """
    if isinstance(model, StreamingLinearRegression):
        model.fit_batches(batches)
        return model, model.n_samples_seen_
    if max_fit_rows < n_days or n_days < 1:
        raise ValueError("max_fit_rows must allow at least one row per training day")
    allowance = max_fit_rows // n_days
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for batch in batches:
        index = np.arange(len(batch.y))
        if len(index) > allowance:
            index = np.sort(rng.choice(index, size=allowance, replace=False))
        xs.append(batch.X[index])
        ys.append(batch.y[index])
    if not xs:
        raise ValueError("No usable training observations")
    X, y = np.concatenate(xs), np.concatenate(ys)
    model.fit(X, y)
    return model, len(y)


def evaluate_model(model, batches, min_pairs=10_000):
    """Mean-able daily correlations, retaining counts for excluded days."""
    rows = []
    for batch in batches:
        prediction = np.asarray(model.predict(batch.X)).reshape(-1)
        if prediction.shape != batch.y.shape or not np.isfinite(prediction).all():
            raise ValueError("The model must return one finite prediction per input row")
        n = len(batch.y)
        rho = np.nan
        if n >= min_pairs:
            rho = 0.0 if prediction.std() == 0 or batch.y.std() == 0 else float(
                np.corrcoef(prediction, batch.y)[0, 1])
        rows.append({"date": batch.date, "n_pairs": n, "correlation": rho})
    return pl.DataFrame(rows, schema={"date": pl.String, "n_pairs": pl.Int64,
                                      "correlation": pl.Float64})
