import argparse
import numpy as np
from common import HORIZONS, TARGET_INSTRUMENTS, dates, load_clip, read_day


def imbalance_and_targets(data_dir, instrument, date, clip=None):
    """
    Imbalance and targets for one day, aligned on the 500 ms grid.

    return: (
        imbalance_array,
        {
            "y_500ms": targets_500ms_array,
            "y_2s": targets_2s_array,
            "y_8s": targets_8s_array,
        }
    )
    """
    # bid_qty - Quantity at the best bid price
    # ask_qty - Quantity at the best ask price
    book = read_day(data_dir, "book", date, instrument, columns=["ts", "bid_qty", "ask_qty"])
    # ["ts", "y_500ms", "y_2s", "y_8s"]
    targets = read_day(data_dir, "targets", date, instrument, columns=["ts"] + HORIZONS)
    if book is None or targets is None:
        return None

    book_ts, target_ts = book["ts"].to_numpy(), targets["ts"].to_numpy()
    # For each target timestamp, finds the position where it could be inserted
    # into book_ts while preserving order
    # This requires book_ts to be sorted in ascending order.
    insert_position = np.searchsorted(book_ts, target_ts)
    # Creates a Boolean mask over the target rows, accepting only exact timestamp matches
    # 1 - checks that the candidate index is inside the book array
    # 2 - checks that the candidate timestamp equals the target timestamp.
    keep_idxs = ((insert_position < len(book_ts)) &
          (book_ts[np.minimum(insert_position, len(book_ts) - 1)] == target_ts))
    insert_position = insert_position[keep_idxs]

    # Computing quantity imbalance (q_bid - q_ask) / (q_bid + q_ask) : [-1; 1]
    bid = book["bid_qty"].to_numpy()[insert_position].astype("float64")
    ask = book["ask_qty"].to_numpy()[insert_position].astype("float64")
    total = bid + ask
    imbalance = np.where(total > 0, (bid - ask) / np.where(total > 0, total, 1.0), 0.0)

    # Selecting and clipping targets
    targets_clip = {}
    for h in HORIZONS:
        #  keeps only target rows with matching book timestamps
        y = targets[h].to_numpy()[keep_idxs]
        if clip is not None:
            y = np.clip(y, clip[h][0], clip[h][1])
        targets_clip[h] = y
    return imbalance, targets_clip


def fit(data_dir, instrument, train_start_end_dates, clip):
    """
    Trains one linear regression per prediction horizon,
        using order book imbalance as the single input
        yh = ah * bh * x
            x - imbalance,
            yh - target return for horizon
            a - intercept; b - slope
        The function processes one day at a time,
        keeping running sums instead of storing the entire training set.

    return: {
        "y_500ms": (intercept_500ms, slope_500ms),
        "y_2s": (intercept_2s, slope_2s),
        "y_8s": (intercept_8s, slope_8s),
    }
    """
    # Number of usable observations
    n_rows = 0.0
    # Sum of imbalance values
    x_sum = 0.0
    # Sum of squared imbalance values
    x_squared_sum = 0.0
    y_sum = {h: 0.0 for h in HORIZONS}
    xy_sum = {h: 0.0 for h in HORIZONS}

    # dates(train[0], train[1])
    for date in dates(*train_start_end_dates):
        r = imbalance_and_targets(data_dir, instrument, date, clip)
        if r is None:
            continue
        x_imbalances, yh_sums = r
        # True where imbalance is finite, and False for NaN or infinity
        mask = np.isfinite(x_imbalances)
        for h in HORIZONS:
            # a row is usable only if its imbalance and all three targets are finite
            mask &= np.isfinite(yh_sums[h])
        x = x_imbalances[mask]
        n_rows += len(x)
        x_sum += x.sum()
        x_squared_sum += (x * x).sum()
        for h in HORIZONS:
            y = yh_sums[h][mask]
            y_sum[h] += y.sum()
            xy_sum[h] += (x * y).sum()

    # alculate the regression coefficients:
    if n_rows == 0:
        return None
    # days with more usable observations contribute more to the fit
    var = x_squared_sum - x_sum * x_sum / n_rows
    out = {}
    for h in HORIZONS:
        b = (xy_sum[h] - x_sum * y_sum[h] / n_rows) / var
        # ah = yh_mean - bh * x_mean
        out[h] = (y_sum[h] / n_rows - b * x_sum / n_rows, b)   # intercept, slope

    return out


def score(data_dir, instrument, valid_start_end_dates, clip):
    """Daily Pearson correlation, as the metric defines it."""
    rho = {h: [] for h in HORIZONS}
    for date in dates(*valid_start_end_dates):
        r = imbalance_and_targets(data_dir, instrument, date, clip)
        if r is None:
            continue
        x_imbalances, yh_sums = r
        for h in HORIZONS:
            # True where imbalance and yh is finite
            mask = np.isfinite(x_imbalances) & np.isfinite(yh_sums[h])
            if mask.sum() < 10_000:
                continue
            x, y = x_imbalances[mask], yh_sums[h][mask]
            if x.std() == 0 or y.std() == 0:
                rho[h].append(0.0)
            else:
                rho[h].append(float(np.corrcoef(x, y)[0, 1]))
    return rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train", nargs=2, metavar=("START", "END"), required=True)
    ap.add_argument("--valid", nargs=2, metavar=("START", "END"), required=True)
    args = ap.parse_args()

    clips = load_clip(args.data_dir)
    cells = []
    print(f"{'instrument':20} {'horizon':9} {'slope':>11} {'corr':>8} {'SE':>8} {'days':>5}")
    for instrument in TARGET_INSTRUMENTS:
        clip = {h: clips[(instrument, h)] for h in HORIZONS}
        # {"y_500ms": (intercept_500ms, slope_500ms),
        # "y_2s": (intercept_2s, slope_2s),
        # "y_8s": (intercept_8s, slope_8s),}
        coef = fit(args.data_dir, instrument, args.train, clip)
        if coef is None:
            continue
        rho = score(args.data_dir, instrument, args.valid, clip)
        for h in HORIZONS:
            corr_val_h = np.array(rho[h])
            se = corr_val_h.std(ddof=1) / np.sqrt(len(corr_val_h)) \
                if len(corr_val_h) > 1 else float("nan")
            cells.append(corr_val_h.mean())
            print(f"{instrument:20} {h:9} {coef[h][1]:11.3e} {corr_val_h.mean():8.4f} {se:8.4f} {len(corr_val_h):5d}")

    print(f"\nscore (mean over {len(cells)} cells): {np.mean(cells):.4f}")


if __name__ == "__main__":
    main()
