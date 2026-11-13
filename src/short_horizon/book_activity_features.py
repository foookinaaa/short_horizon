"""Causal price activity and imbalance stability for notebook experiments."""
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from regime_features import _validate_timestamps

HISTORY_COLUMNS = ["ts", "bid_px", "ask_px", "bid_qty", "ask_qty"]


def load_market_history(root, instrument, day, window_ms=60_000, step_ms=500):
    """Read only the preceding day's book tail, including quantities."""
    if window_ms <= 0 or step_ms <= 0:
        raise ValueError("Window and step must be positive")
    date = dt.date.fromisoformat(day)
    path = Path(root) / "book" / instrument / f"{date-dt.timedelta(days=1)}.parquet"
    if not path.is_file():
        return None
    start = int(dt.datetime.combine(date, dt.time(), tzinfo=dt.timezone.utc).timestamp()) * 1000
    return pl.read_parquet(path, columns=HISTORY_COLUMNS).filter(
        (pl.col("ts") >= start-window_ms-step_ms) & (pl.col("ts") < start)
    ).sort("ts")


def build_activity_features(book, history=None, activity_window_ms=60_000,
                            min_pairs=100, stability_window_ms=5_000,
                            min_observations=8, step_ms=500):
    """Right-closed clock windows; gaps/invalid prices do not form price pairs.

    Price activity is the fraction of valid consecutive-grid mid-price pairs
    that change. Stability is sample standard deviation of finite imbalance
    observations; zero total quantity maps to zero, as in the core features.
    Missing warm-up stays missing. Both windows can cross midnight using only
    strictly earlier book rows; neither feature uses targets.
    """
    if (min(activity_window_ms, stability_window_ms, step_ms) <= 0
            or not 2 <= min_pairs <= activity_window_ms // step_ms
            or not 2 <= min_observations <= stability_window_ms // step_ms):
        raise ValueError("Invalid window, step, or minimum observation settings")
    _validate_timestamps(book)
    book = book.sort("ts")
    if book.is_empty():
        return pl.DataFrame(schema={"ts": pl.Int64, "mid_change_rate_60s": pl.Float64,
                                    "imbalance_std_5s": pl.Float64})
    frame = book.select([pl.col(c).cast(pl.Int64 if c == "ts" else pl.Float64)
                         for c in HISTORY_COLUMNS])
    if history is not None and not history.is_empty():
        _validate_timestamps(history)
        if history["ts"].max() >= book["ts"].min():
            raise ValueError("History must be strictly earlier than current book")
        prior = history.select([pl.col(c).cast(pl.Int64 if c == "ts" else pl.Float64)
                                for c in HISTORY_COLUMNS])
        frame = pl.concat([prior, frame]).sort("ts")
    ts = frame["ts"].to_numpy()
    bid, ask = frame["bid_px"].to_numpy(), frame["ask_px"].to_numpy()
    bq, aq = frame["bid_qty"].to_numpy(), frame["ask_qty"].to_numpy()
    with np.errstate(over="ignore", invalid="ignore"):
        mid, total = (bid+ask)/2, bq+aq
    valid_price = (np.isfinite(bid) & np.isfinite(ask) & np.isfinite(mid)
                   & (bid > 0) & (ask >= bid) & (mid > 0))
    valid_pair = (np.diff(ts) == step_ms) & valid_price[1:] & valid_price[:-1]
    changes = np.full(len(ts), np.nan)
    changes[1:] = np.where(valid_pair, (mid[1:] != mid[:-1]).astype(float), np.nan)
    valid_qty = (np.isfinite(bq) & np.isfinite(aq) & np.isfinite(total)
                 & (bq >= 0) & (aq >= 0))
    imbalance = np.full(len(ts), np.nan)
    imbalance[valid_qty & (total == 0)] = 0.
    np.divide(bq-aq, total, out=imbalance, where=valid_qty & (total > 0))
    values = pl.DataFrame({"ts": ts,
                           "_change": pl.Series(changes).fill_nan(None),
                           "_imbalance": pl.Series(imbalance).fill_nan(None)})
    activity = values.rolling(index_column="ts", period=f"{activity_window_ms}i", closed="right").agg(
        pl.col("_change").mean().alias("_mean"), pl.col("_change").count().alias("_n"),
    ).select(pl.when(pl.col("_n") >= min_pairs).then(pl.col("_mean"))
             .otherwise(None).alias("mid_change_rate_60s"))
    stability = values.rolling(index_column="ts", period=f"{stability_window_ms}i", closed="right").agg(
        pl.col("_imbalance").std(ddof=1).alias("_std"),
        pl.col("_imbalance").count().alias("_n"),
    ).select(pl.when(pl.col("_n") >= min_observations).then(pl.col("_std"))
             .otherwise(None).alias("imbalance_std_5s"))
    return pl.DataFrame({"ts": frame["ts"],
                         "mid_change_rate_60s": activity["mid_change_rate_60s"],
                         "imbalance_std_5s": stability["imbalance_std_5s"]}).tail(book.height)
