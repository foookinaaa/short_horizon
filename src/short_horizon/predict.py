"""Submission runner for the frozen best completed model_v1 profile.

The previous OLS baseline remains available with --profile legacy.
Best-profile inference uses only the requested day and its preceding day.
"""
import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import (HORIZONS, PREDICTION_COLUMNS, TARGET_INSTRUMENTS,
                    grid_points, read_day)

# (intercept, slope) fitted by baseline.fit on 2025-09-15 through 2026-09-14
# using meta/target_clip.parquet. Includes both training and validation data.
COEFFICIENTS = {
    "BTCUSDT_PERP": {
        "y_500ms": (-1.1900907602935292e-07, 1.6581781093660342e-05),
        "y_2s": (-2.697053559353362e-07, 3.518967259505314e-05),
        "y_8s": (-4.996383743482511e-07, 5.490584149881399e-05),
    },
    "ETHUSDT_PERP": {
        "y_500ms": (-1.844691794066025e-07, 2.2909619103239188e-05),
        "y_2s": (-3.5659671772730935e-07, 4.1992748295676705e-05),
        "y_8s": (-6.052602709493881e-07, 5.722724723188292e-05),
    },
    "SOLUSDT_PERP": {
        "y_500ms": (-2.530096242786289e-07, 3.2674883140296095e-05),
        "y_2s": (-5.040873799813419e-07, 6.26417124435122e-05),
        "y_8s": (-7.951994393697261e-07, 8.755368332853072e-05),
    },
    "1000PEPEUSDT_PERP": {
        "y_500ms": (-4.480971172501986e-07, 2.6608613094653242e-05),
        "y_2s": (-8.476454248084781e-07, 4.981252173145554e-05),
        "y_8s": (-1.1650935007351094e-06, 6.433194753135063e-05),
    },
}


def predict_legacy_day(data_dir, instrument, date):
    """Return one prediction per grid point, in grid order.

    Must return exactly len(grid) values: the grid is fixed, not derived from
    whatever rows happen to be present.
    """
    #  172,800 timestamp with 500ms each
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
    imbalance = np.where(total > 0, (bid - ask) / np.where(total > 0, total, 1.0), 0.0)

    # place the rows we have onto the grid; points without a row stay at 0
    i = np.searchsorted(grid, ts)
    hit = (i < len(grid)) & (grid[np.minimum(i, len(grid) - 1)] == ts)
    for h in HORIZONS:
        a, b = COEFFICIENTS[instrument][h]
        preds[h][i[hit]] = a + b * imbalance[hit]
    return grid, preds


def predict_day(data_dir, instrument, date, bundle_dir=None):
    from model_v1 import predict_day as predict_best
    return predict_best(data_dir, instrument, date, bundle_dir=bundle_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument('--profile', choices=('best', 'legacy'), default='best')
    ap.add_argument('--bundle-dir', type=Path)
    a = ap.parse_args()
    from model_v1_best import require_prediction_data
    try:
        require_prediction_data(a.data_dir, a.date)
    except (ValueError, FileNotFoundError) as error:
        ap.error(str(error))

    ts, inst, cols = [], [], {c: [] for c in PREDICTION_COLUMNS}
    for instrument in TARGET_INSTRUMENTS:
        grid, preds = (predict_day(a.data_dir, instrument, a.date, a.bundle_dir)
                       if a.profile == 'best' else predict_legacy_day(a.data_dir, instrument, a.date))
        ts.append(grid)
        inst.append(np.full(len(grid), instrument))
        for c, h in zip(PREDICTION_COLUMNS, HORIZONS):
            cols[c].append(preds[h])

    table = pa.table({
        "ts": np.concatenate(ts),
        "instrument": np.concatenate(inst),
        **{c: np.concatenate(v).astype("float64") for c, v in cols.items()},
    })
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, a.out, compression="zstd")
    print(f"{table.num_rows:,} rows -> {a.out}")


if __name__ == "__main__":
    main()
