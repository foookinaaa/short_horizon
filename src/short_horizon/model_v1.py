r"""CatBoost + Kalman from notebooks/btc/500ms/btc_500_boost_v2.ipynb.

By default, fit separate models for all four target instruments and all three
horizons. Sampling covers all requested training days, with at most 500,000
training rows per model. Validation evaluates every usable row day by day.
Features are imbalance, its third and fifth powers, forward-filtered
imbalance, and raw-minus-filtered residual. The filter resets each UTC day.

    python src/short_horizon/model_v1.py --data-dir ./data \
        --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14

Use --instruments BTCUSDT_PERP --horizons y_500ms for the notebook's scope.
This script evaluates models; it does not change predict.py or save weights.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRegressor

from common import HORIZONS, TARGET_INSTRUMENTS
from experiments import day_range, estimate_clip, evaluate_model, fit_model, iter_batches
from kalman import filter_imbalance

FEATURES = ("imbalance", "imbalance_cubic", "imbalance_fifth",
            "imbalance_kalman", "imbalance_residual")
# bid_px and ask_px were used only by unselected features in the notebook.
BOOK_COLUMNS = ("ts", "bid_qty", "ask_qty")
CLIP_QUANTILES = (.001, .999)
MIN_DAILY_PAIRS = 10_000
KALMAN_PARAMS = dict(q=.1, r=1., initial_variance=1., step_ms=500.)
CATBOOST_PARAMS = dict(
    iterations=150, learning_rate=.05, depth=4,
    grow_policy="Depthwise", min_data_in_leaf=100, l2_leaf_reg=1.,
    loss_function="RMSE", random_seed=42, thread_count=4,
    use_best_model=False, verbose=False, allow_writing_files=False,
)


def build_features(book):
    """The notebook's five Kalman-augmented features, in the same order.

    Sort before filtering, process every book row, and start a fresh filter
    on every call. Sampling and target alignment happen later in iter_batches.
    """
    book = book.sort("ts")
    bid = book["bid_qty"].to_numpy().astype("float64")
    ask = book["ask_qty"].to_numpy().astype("float64")
    total = bid + ask
    x = np.where(total > 0, (bid-ask) / np.where(total > 0, total, 1.), 0.)
    filtered, residual = filter_imbalance(book["ts"].to_numpy(), x, **KALMAN_PARAMS)
    return pl.DataFrame({"ts": book["ts"], "imbalance": x,
                         "imbalance_cubic": x**3, "imbalance_fifth": x**5,
                         "imbalance_kalman": filtered, "imbalance_residual": residual})


def make_model(seed=42, threads=4):
    if threads < 1:
        raise ValueError("threads must be positive")
    return CatBoostRegressor(**{**CATBOOST_PARAMS, "random_seed": seed, "thread_count": threads})


@dataclass
class FittedModel:
    model: CatBoostRegressor
    clip: tuple
    fit_rows: int


def _batches(data_dir, instrument, days, horizon, clip):
    return iter_batches(Path(data_dir), instrument, days, horizon, FEATURES,
                        build_features, BOOK_COLUMNS, clip)


def fit(data_dir, instrument, train, horizons=None, max_fit_rows=500_000, seed=42, threads=4):
    """Return {horizon: FittedModel}, using a fresh notebook model per target.

    Clipping limits are estimated from this instrument's training targets
    only. Sampling and boundary purging match the notebook's shared helpers.
    Unlike baseline.py, missing input files raise an error, as in the notebook.
    """
    horizons = HORIZONS if horizons is None else list(horizons)
    if not horizons or any(h not in HORIZONS for h in horizons):
        raise ValueError("Select at least one known target horizon")
    days = day_range(*train)
    if max_fit_rows < len(days):
        raise ValueError("max_fit_rows must allow at least one row per training day")
    fitted = {}
    for h in horizons:
        clip = estimate_clip(Path(data_dir), instrument, days, h, CLIP_QUANTILES)
        model, n_rows = fit_model(make_model(seed, threads), _batches(data_dir, instrument, days, h, clip),
                                  n_days=len(days), max_fit_rows=max_fit_rows, seed=seed)
        fitted[h] = FittedModel(model, clip, n_rows)
    return fitted


def score(data_dir, instrument, valid, fitted):
    """Return finite daily Pearson correlations per fitted horizon."""
    days = day_range(*valid)
    rho = {}
    for h, result in fitted.items():
        daily = evaluate_model(result.model, _batches(data_dir, instrument, days, h, result.clip),
                               min_pairs=MIN_DAILY_PAIRS)
        values = daily["correlation"].to_numpy()
        rho[h] = values[np.isfinite(values)].tolist()
    return rho


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train", nargs=2, metavar=("START", "END"), required=True)
    ap.add_argument("--valid", nargs=2, metavar=("START", "END"), required=True)
    ap.add_argument("--instruments", nargs="+", choices=TARGET_INSTRUMENTS, default=TARGET_INSTRUMENTS)
    ap.add_argument("--horizons", nargs="+", choices=HORIZONS, default=HORIZONS)
    ap.add_argument("--max-fit-rows", type=int, default=500_000,
                    help="Training-row cap per model; sampled across training days (default: 500000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4, help="CatBoost threads (default: 4)")
    args = ap.parse_args()
    try:
        days = day_range(*args.train)
        day_range(*args.valid)
    except ValueError as error:
        ap.error(str(error))
    if args.train[1] >= args.valid[0]:
        ap.error("Training must end before validation starts")
    if args.max_fit_rows < len(days) or args.threads < 1:
        ap.error("Need positive threads and at least one allowed fit row per training day")
    if len(set(args.instruments)) != len(args.instruments) or len(set(args.horizons)) != len(args.horizons):
        ap.error("Instrument and horizon selections must not contain duplicates")

    cells = []
    print(f"{'instrument':20} {'horizon':9} {'fit_rows':>9} {'corr':>9} {'SE':>9} {'days':>5}", flush=True)
    for instrument in args.instruments:
        for h in args.horizons:
            print(f"Fitting {instrument} {h} ...", flush=True)
            fitted = fit(args.data_dir, instrument, args.train, horizons=[h],
                         max_fit_rows=args.max_fit_rows, seed=args.seed, threads=args.threads)
            values = np.asarray(score(args.data_dir, instrument, args.valid, fitted)[h])
            if not len(values):
                raise ValueError(f"No scored validation days for {instrument} {h}")
            se = values.std(ddof=1)/np.sqrt(len(values)) if len(values) > 1 else float("nan")
            cells.append(float(values.mean()))
            print(f"{instrument:20} {h:9} {fitted[h].fit_rows:9d} {values.mean():9.6f} {se:9.6f} {len(values):5d}", flush=True)
    print(f"\nscore (mean over {len(cells)} cells): {np.mean(cells):.6f}")


if __name__ == "__main__":
    main()
