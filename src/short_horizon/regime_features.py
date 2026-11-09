"""Causal book-based market-condition features, with price-only warm-up."""
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

PRICE_COLUMNS = ("ts", "bid_px", "ask_px")


def _validate_timestamps(frame):
    if (not frame.schema["ts"].is_integer() or frame["ts"].null_count()
            or frame["ts"].n_unique() != frame.height):
        raise ValueError("Book timestamps must be unique, non-null integer milliseconds")


def load_price_history(data_dir, instrument, day, window_ms=60_000, step_ms=500):
    """Load only the preceding day's last window_ms + step_ms of prices.

    Return None when the preceding file is unavailable. No current/future-day
    rows or targets are used, even if the preceding file contains stray rows.
    """
    if window_ms <= 0 or step_ms <= 0:
        raise ValueError("History window and grid step must be positive")
    date = dt.date.fromisoformat(day)
    previous = date-dt.timedelta(days=1)
    path = Path(data_dir) / "book" / instrument / f"{previous.isoformat()}.parquet"
    if not path.is_file():
        return None
    start = int(dt.datetime.combine(date, dt.time(), tzinfo=dt.timezone.utc).timestamp())*1000
    return pl.read_parquet(path, columns=list(PRICE_COLUMNS)).filter(
        (pl.col("ts") >= start-window_ms-step_ms) & (pl.col("ts") < start)
    ).sort("ts")


def build_regime_features(book, history=None, window_ms=60_000, min_returns=100, step_ms=500):
    """Return ts and three continuous regime features for current book rows.

    Volatility is the sample standard deviation of contiguous-grid log-mid
    returns in (t-window_ms, t], in basis points. At least min_returns finite
    returns are required. Missing grid observations are not forward-filled;
    returns across gaps are excluded. Price history never affects quantities
    or the separate day-local Kalman filter.

    The first feature retains its default 60s name; notebook configuration
    should keep the window fixed or rename the feature if experimenting.
    """
    if (not isinstance(window_ms, int) or not isinstance(step_ms, int)
            or window_ms <= 0 or step_ms <= 0
            or not isinstance(min_returns, int) or not 2 <= min_returns <= window_ms//step_ms):
        raise ValueError("Need positive integer window/step and 2 <= min_returns <= window_ms/step_ms")
    _validate_timestamps(book)
    book = book.sort("ts")
    if book.is_empty():
        return pl.DataFrame(schema={
            "ts": pl.Int64,
            "volatility_60s_bps": pl.Float64,
            "spread_bps": pl.Float64,
            "log_total_qty": pl.Float64,
        })

    prices = book.select(pl.col("ts").cast(pl.Int64),
                         pl.col("bid_px").cast(pl.Float64), pl.col("ask_px").cast(pl.Float64))
    if history is not None and not history.is_empty():
        _validate_timestamps(history)
        if history["ts"].max() >= book["ts"].min():
            raise ValueError("History must be strictly earlier than current book rows")
        history = history.select(pl.col("ts").cast(pl.Int64),
                                 pl.col("bid_px").cast(pl.Float64), pl.col("ask_px").cast(pl.Float64))
        prices = pl.concat([history, prices]).sort("ts")

    ts = prices["ts"].to_numpy()
    bid_px = prices["bid_px"].to_numpy()
    ask_px = prices["ask_px"].to_numpy()
    with np.errstate(over="ignore", invalid="ignore"):
        mid = (bid_px+ask_px)/2
    valid = (np.isfinite(bid_px) & np.isfinite(ask_px) & (bid_px > 0)
             & (ask_px >= bid_px) & np.isfinite(mid) & (mid > 0))
    mid = np.where(valid, mid, np.nan)
    returns = np.full(len(ts), np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        changes = np.log(mid[1:]/mid[:-1])
    contiguous = (np.diff(ts) == step_ms) & np.isfinite(changes)
    returns[1:] = np.where(contiguous, changes, np.nan)
    rolling = pl.DataFrame({"ts": ts, "_return": pl.Series(returns).fill_nan(None)}).rolling(
        index_column="ts", period=f"{window_ms}i", closed="right",
    ).agg(pl.col("_return").std(ddof=1).alias("_std"),
          pl.col("_return").count().alias("_count"))
    volatility = rolling.with_columns(
        pl.when(pl.col("_count") >= min_returns).then(pl.col("_std")*10_000)
        .otherwise(None).alias("volatility_60s_bps")
    ).tail(book.height)["volatility_60s_bps"]

    # Current-row spread and liquidity, aligned with the current sorted book.
    current_mid = mid[-book.height:]
    current_bid_px = bid_px[-book.height:]
    current_ask_px = ask_px[-book.height:]
    spread = np.full(book.height, np.nan)
    np.divide((current_ask_px-current_bid_px), current_mid,
              out=spread, where=np.isfinite(current_mid))
    spread *= 10_000
    bid_qty = book["bid_qty"].to_numpy().astype("float64")
    ask_qty = book["ask_qty"].to_numpy().astype("float64")
    with np.errstate(over="ignore", invalid="ignore"):
        total = bid_qty+ask_qty
    good_qty = (np.isfinite(bid_qty) & np.isfinite(ask_qty) & (bid_qty >= 0)
                & (ask_qty >= 0) & np.isfinite(total))
    log_qty = np.full(book.height, np.nan)
    np.log1p(total, out=log_qty, where=good_qty)
    return pl.DataFrame({"ts": book["ts"], "volatility_60s_bps": volatility,
                         "spread_bps": spread, "log_total_qty": log_qty})
