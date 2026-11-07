import argparse
import numpy as np
from common import HORIZONS, TARGET_INSTRUMENTS, dates, load_clip, read_day


def imbalance_and_targets(root, inst, date, clip=None):
    """Imbalance and targets for one day, aligned on the 500 ms grid."""
    book = read_day(root, "book", date, inst, columns=["ts", "bid_qty", "ask_qty"])
    tgt = read_day(root, "targets", date, inst, columns=["ts"] + HORIZONS)
    if book is None or tgt is None:
        return None

    bts, tts = book["ts"].to_numpy(), tgt["ts"].to_numpy()
    i = np.searchsorted(bts, tts)
    ok = (i < len(bts)) & (bts[np.minimum(i, len(bts) - 1)] == tts)
    i = i[ok]

    bid = book["bid_qty"].to_numpy()[i].astype("float64")
    ask = book["ask_qty"].to_numpy()[i].astype("float64")
    total = bid + ask
    imb = np.where(total > 0, (bid - ask) / np.where(total > 0, total, 1.0), 0.0)

    ys = {}
    for h in HORIZONS:
        y = tgt[h].to_numpy()[ok]
        if clip is not None:
            y = np.clip(y, clip[h][0], clip[h][1])
        ys[h] = y
    return imb, ys


def fit(root, inst, train, clip):
    n = sx = sxx = 0.0
    sy = {h: 0.0 for h in HORIZONS}
    sxy = {h: 0.0 for h in HORIZONS}

    for date in dates(*train):
        r = imbalance_and_targets(root, inst, date, clip)
        if r is None:
            continue
        imb, ys = r
        m = np.isfinite(imb)
        for h in HORIZONS:
            m &= np.isfinite(ys[h])
        x = imb[m]
        n += len(x)
        sx += x.sum()
        sxx += (x * x).sum()
        for h in HORIZONS:
            y = ys[h][m]
            sy[h] += y.sum()
            sxy[h] += (x * y).sum()

    if n == 0:
        return None
    var = sxx - sx * sx / n
    out = {}
    for h in HORIZONS:
        b = (sxy[h] - sx * sy[h] / n) / var
        out[h] = (sy[h] / n - b * sx / n, b)   # intercept, slope
    return out


def score(root, inst, valid, clip):
    """Daily Pearson correlation, as the metric defines it."""
    rho = {h: [] for h in HORIZONS}
    for date in dates(*valid):
        r = imbalance_and_targets(root, inst, date, clip)
        if r is None:
            continue
        imb, ys = r
        for h in HORIZONS:
            m = np.isfinite(imb) & np.isfinite(ys[h])
            if m.sum() < 10_000:
                continue
            x, y = imb[m], ys[h][m]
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
    a = ap.parse_args()

    clips = load_clip(a.data_dir)
    cells = []
    print(f"{'instrument':20} {'horizon':9} {'slope':>11} {'corr':>8} {'SE':>8} {'days':>5}")
    for inst in TARGET_INSTRUMENTS:
        clip = {h: clips[(inst, h)] for h in HORIZONS}
        coef = fit(a.data_dir, inst, a.train, clip)
        if coef is None:
            continue
        rho = score(a.data_dir, inst, a.valid, clip)
        for h in HORIZONS:
            v = np.array(rho[h])
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
            cells.append(v.mean())
            print(f"{inst:20} {h:9} {coef[h][1]:11.3e} {v.mean():8.4f} {se:8.4f} {len(v):5d}")

    print(f"\nscore (mean over {len(cells)} cells): {np.mean(cells):.4f}")


if __name__ == "__main__":
    main()
