"""Submission skeleton — a working model in the required interface.

It implements the baseline (OLS on top-of-book imbalance) with coefficients in
`COEFFICIENTS`; replace them, and the `predict_day` body, with your own model.

    python predict.py --data-dir ./data --date 2026-09-20 --out preds.parquet

Note what makes this pass the causality check: every prediction at t is built
only from the row at t. As soon as you add rolling features, use backward-only
windows — a centred window or a shift(-k) will be caught and disqualified.
"""
import argparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import (HORIZONS, PREDICTION_COLUMNS, TARGET_INSTRUMENTS,
                    grid_points, read_day)

# (intercept, slope) per instrument and horizon. Placeholders — fit your own.
COEFFICIENTS = {
    inst: {h: (0.0, 0.0) for h in HORIZONS} for inst in TARGET_INSTRUMENTS
}


def predict_day(data_dir, instrument, date):
    """Return one prediction per grid point, in grid order.

    Must return exactly len(grid) values: the grid is fixed, not derived from
    whatever rows happen to be present.
    """
    grid = grid_points(date)
    preds = {h: np.zeros(len(grid)) for h in HORIZONS}

    book = read_day(data_dir, "book", date, instrument,
                    columns=["ts", "bid_qty", "ask_qty"])
    if book is None:
        return grid, preds

    ts = book["ts"].to_numpy()
    bid = book["bid_qty"].to_numpy().astype("float64")
    ask = book["ask_qty"].to_numpy().astype("float64")
    total = bid + ask
    imb = np.where(total > 0, (bid - ask) / np.where(total > 0, total, 1.0), 0.0)

    # place the rows we have onto the grid; points without a row stay at 0
    i = np.searchsorted(grid, ts)
    hit = (i < len(grid)) & (grid[np.minimum(i, len(grid) - 1)] == ts)
    for h in HORIZONS:
        a, b = COEFFICIENTS[instrument][h]
        preds[h][i[hit]] = a + b * imb[hit]
    return grid, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ts, inst, cols = [], [], {c: [] for c in PREDICTION_COLUMNS}
    for instrument in TARGET_INSTRUMENTS:
        grid, preds = predict_day(a.data_dir, instrument, a.date)
        ts.append(grid)
        inst.append(np.full(len(grid), instrument))
        for c, h in zip(PREDICTION_COLUMNS, HORIZONS):
            cols[c].append(preds[h])

    table = pa.table({
        "ts": np.concatenate(ts),
        "instrument": np.concatenate(inst),
        **{c: np.concatenate(v).astype("float64") for c, v in cols.items()},
    })
    pq.write_table(table, a.out, compression="zstd")
    print(f"{table.num_rows:,} rows -> {a.out}")


if __name__ == "__main__":
    main()
