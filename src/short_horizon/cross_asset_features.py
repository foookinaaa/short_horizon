"""Causal cross-market features aligned on exact millisecond timestamps."""
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from regime_features import _validate_timestamps


def cross_feature_names(instruments):
    return [name for instrument in instruments
            for name in (f"imbalance_{instrument}", f"missing_{instrument}")]


def load_cross_imbalances(root, instruments, day, timestamps, coverage_records=None):
    """Align book quantities on exact timestamps; never select a future row.

    Unavailable files, absent timestamps, and invalid quantities yield neutral
    imbalance zero plus a missing flag of one. A valid zero-quantity book has
    imbalance zero and a missing flag of zero. The BTC rows are preserved.
    """
    if len(set(instruments)) != len(instruments):
        raise ValueError("Cross instruments must be unique")
    result = pl.DataFrame({"ts": timestamps})
    _validate_timestamps(result)
    result = result.with_columns(pl.col("ts").cast(pl.Int64))
    for instrument in instruments:
        name = f"imbalance_{instrument}"
        flag = f"missing_{instrument}"
        path = Path(root) / "book" / instrument / f"{day}.parquet"
        absent_file = not path.is_file()
        if absent_file:
            result = result.with_columns(pl.lit(0., dtype=pl.Float64).alias(name),
                                         pl.lit(1., dtype=pl.Float64).alias(flag))
            missing_count = result.height
        else:
            book = pl.read_parquet(path, columns=["ts", "bid_qty", "ask_qty"])
            _validate_timestamps(book)
            bid = book["bid_qty"].to_numpy().astype("float64")
            ask = book["ask_qty"].to_numpy().astype("float64")
            with np.errstate(over="ignore", invalid="ignore"):
                total = bid + ask
            valid = (np.isfinite(bid) & np.isfinite(ask) & np.isfinite(total)
                     & (bid >= 0) & (ask >= 0))
            imbalance = np.full(book.height, np.nan)
            imbalance[valid & (total == 0)] = 0.
            with np.errstate(over="ignore", invalid="ignore"):
                np.divide(bid-ask, total, out=imbalance, where=valid & (total > 0))
            values = pl.DataFrame({"ts": book["ts"].cast(pl.Int64), name: imbalance})
            result = result.join(values, on="ts", how="left", validate="1:1", maintain_order="left")
            result = result.with_columns(
                (~pl.col(name).is_finite()).fill_null(True).cast(pl.Float64).alias(flag),
                pl.col(name).fill_nan(0.).fill_null(0.),
            )
            missing_count = int(result[flag].sum())
        if coverage_records is not None:
            coverage_records.append(dict(date=day, instrument=instrument, rows=result.height,
                                         missing_rows=missing_count, absent_file=absent_file))
    return result


def load_cross_features(root, instruments, day, timestamps, coverage_records=None):
    """Current imbalance, past 500 ms return, and 500 ms imbalance change.

    Derived features require two valid endpoints at exactly t and t-500 ms.
    Missing endpoints stay missing until after differencing, then map to zero.
    Previous-day data is restricted to its final 500 ms. No missing flags enter
    the output; per-feature missingness is recorded only in diagnostics.
    """
    if len(set(instruments)) != len(instruments):
        raise ValueError("Cross instruments must be unique")
    result = pl.DataFrame({"ts": timestamps})
    _validate_timestamps(result)
    result = result.with_columns(pl.col("ts").cast(pl.Int64))
    date = dt.date.fromisoformat(day)
    start = int(dt.datetime.combine(date, dt.time(), tzinfo=dt.timezone.utc).timestamp()) * 1000
    if result.height and (result['ts'].min() < start or result['ts'].max() >= start+86_400_000):
        raise ValueError("Requested timestamps must belong to the selected UTC day")
    columns = ["ts", "bid_px", "ask_px", "bid_qty", "ask_qty"]

    def values(frame):
        _validate_timestamps(frame)
        bid, ask = (frame[c].to_numpy().astype("float64") for c in ["bid_px", "ask_px"])
        bq, aq = (frame[c].to_numpy().astype("float64") for c in ["bid_qty", "ask_qty"])
        with np.errstate(over="ignore", invalid="ignore"):
            mid, total = (bid+ask)/2, bq+aq
        good_price = (np.isfinite(bid) & np.isfinite(ask) & np.isfinite(mid)
                      & (bid > 0) & (ask >= bid) & (mid > 0))
        good_qty = (np.isfinite(bq) & np.isfinite(aq) & np.isfinite(total)
                    & (bq >= 0) & (aq >= 0))
        imbalance = np.full(frame.height, np.nan)
        imbalance[good_qty & (total == 0)] = 0.
        with np.errstate(over="ignore", invalid="ignore"):
            np.divide(bq-aq, total, out=imbalance, where=good_qty & (total > 0))
        return pl.DataFrame({"ts": frame['ts'].cast(pl.Int64),
                             "_mid": np.where(good_price, mid, np.nan), "_imb": imbalance})

    for instrument in instruments:
        folder = Path(root) / "book" / instrument
        path = folder / f"{day}.parquet"
        previous_path = folder / f"{date-dt.timedelta(days=1)}.parquet"
        names = [f"imbalance_{instrument}", f"return_500ms_bps_{instrument}",
                 f"imbalance_change_500ms_{instrument}"]
        absent_file, absent_history = not path.is_file(), not previous_path.is_file()
        if absent_file or not result.height:
            data = [np.full(result.height, np.nan) for _ in names]
        else:
            current = values(pl.read_parquet(path, columns=columns)).filter(
                (pl.col("ts") >= start) & (pl.col("ts") < start+86_400_000))
            history = []
            if not absent_history:
                previous = pl.read_parquet(previous_path, columns=columns).filter(
                    (pl.col("ts") >= start-500) & (pl.col("ts") < start))
                history.append(values(previous))
            history.append(current)
            lagged = pl.concat(history).with_columns((pl.col("ts")+500).alias("ts")).rename(
                {"_mid": "_previous_mid", "_imb": "_previous_imb"})
            aligned = (result.select("ts").join(current, on="ts", how="left", validate="1:1", maintain_order="left")
                       .join(lagged, on="ts", how="left", validate="1:1", maintain_order="left"))
            mid, previous_mid, imb, previous_imb = (
                aligned[c].to_numpy() for c in ["_mid", "_previous_mid", "_imb", "_previous_imb"])
            valid_return = np.isfinite(mid) & np.isfinite(previous_mid)
            valid_change = np.isfinite(imb) & np.isfinite(previous_imb)
            returns, changes = np.full(result.height, np.nan), np.full(result.height, np.nan)
            returns[valid_return] = 10_000*(np.log(mid[valid_return])-np.log(previous_mid[valid_return]))
            changes[valid_change] = imb[valid_change]-previous_imb[valid_change]
            data = [imb, returns, changes]
        missing = [int((~np.isfinite(column)).sum()) for column in data]
        result = result.with_columns([pl.Series(name, np.where(np.isfinite(column), column, 0.))
                                      for name, column in zip(names, data)])
        if coverage_records is not None:
            coverage_records.append(dict(date=day, instrument=instrument, rows=result.height,
                                         missing_rows=missing[0], missing_return_rows=missing[1],
                                         missing_change_rows=missing[2], absent_file=absent_file,
                                         absent_history_file=absent_history))
    return result
