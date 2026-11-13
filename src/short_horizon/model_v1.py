r"""CatBoost features/model from notebooks/btc/500ms/btc_500_boost_v9.ipynb.

By default, fit separate models for all four target instruments and all three
horizons. Sampling covers all requested training days, with at most 500,000
training rows per model. Validation evaluates every usable row day by day.
Own-market inputs are imbalance, its third/fifth powers, Kalman imbalance,
residual, 60-second volatility and price activity. Other target perpetuals
contribute current imbalance; BTC/ETH/SOL also contribute past 500 ms return
and imbalance change. Self inputs are excluded from cross-market features.
PEPE return/change inputs remain disabled, matching the notebook selection.
The filter resets each UTC day; rolling features warm up from prior book data.

    python src/short_horizon/model_v1.py --data-dir ./data \
        --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14

Use --instruments BTCUSDT_PERP --horizons y_500ms for the notebook's scope.
This script evaluates models; it does not change predict.py or save weights.
"""
import argparse
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRegressor

from common import HORIZONS, TARGET_INSTRUMENTS
from experiments import day_range, estimate_clip, evaluate_model, fit_model, iter_batches
from kalman import filter_imbalance
from regime_features import build_regime_features
from book_activity_features import build_activity_features, load_market_history
from cross_asset_features import load_cross_features

BASE_FEATURES = ("imbalance", "imbalance_cubic", "imbalance_fifth",
                 "imbalance_kalman", "imbalance_residual",
                 "volatility_60s_bps", "mid_change_rate_60s")
DYNAMIC_INSTRUMENTS = ("BTCUSDT_PERP", "ETHUSDT_PERP", "SOLUSDT_PERP")
BOOK_COLUMNS = ("ts", "bid_qty", "ask_qty", "bid_px", "ask_px")
CLIP_QUANTILES = (.001, .999)
MIN_DAILY_PAIRS = 10_000
KALMAN_PARAMS = dict(q=.3, r=1., initial_variance=1., step_ms=500.)
REGIME_PARAMS = dict(window_ms=60_000, min_returns=100, step_ms=500)
ACTIVITY_PARAMS = dict(activity_window_ms=60_000, min_pairs=100,
                      stability_window_ms=5_000, min_observations=8, step_ms=500)
CATBOOST_PARAMS = dict(
    iterations=150, learning_rate=.05, depth=4,
    grow_policy="Depthwise", min_data_in_leaf=100, l2_leaf_reg=1.,
    loss_function="RMSE", random_seed=42, thread_count=4,
    use_best_model=False, verbose=False, allow_writing_files=False,
)


def features_for(instrument):
    """Apply the notebook selection to this target and its other markets."""
    if instrument not in TARGET_INSTRUMENTS:
        raise ValueError(f"Unknown target instrument: {instrument}")
    others = [other for other in TARGET_INSTRUMENTS if other != instrument]
    return (BASE_FEATURES + tuple(f"imbalance_{other}" for other in others)
            + tuple(f"{kind}_{other}" for other in others if other in DYNAMIC_INSTRUMENTS
                    for kind in ("return_500ms_bps", "imbalance_change_500ms")))


# BTC reference list; other targets get their own ordered selection.
FEATURES = features_for("BTCUSDT_PERP")


def build_features(book, history=None):
    """The notebook's seven selected own-market features, in the same order.

    Sort before filtering, process every book row, and start a fresh filter
    on every call. Sampling and target alignment happen later in iter_batches.
    """
    book = book.sort("ts")
    bid = book["bid_qty"].to_numpy().astype("float64")
    ask = book["ask_qty"].to_numpy().astype("float64")
    total = bid + ask
    x = np.where(total > 0, (bid-ask) / np.where(total > 0, total, 1.), 0.)
    filtered, residual = filter_imbalance(book["ts"].to_numpy(), x, **KALMAN_PARAMS)
    core = pl.DataFrame({"ts": book["ts"], "imbalance": x,
                         "imbalance_cubic": x**3, "imbalance_fifth": x**5,
                         "imbalance_kalman": filtered, "imbalance_residual": residual})
    regime = build_regime_features(book, history=history, **REGIME_PARAMS)
    activity = build_activity_features(book, history=history, **ACTIVITY_PARAMS)
    return (core.join(regime, on="ts", how="left", validate="1:1")
            .join(activity, on="ts", how="left", validate="1:1")
            .sort("ts").select("ts", *BASE_FEATURES))


def make_model(seed=42, threads=4):
    if threads < 1:
        raise ValueError("threads must be positive")
    return CatBoostRegressor(**{**CATBOOST_PARAMS, "random_seed": seed, "thread_count": threads})


@dataclass
class FittedModel:
    model: CatBoostRegressor
    clip: tuple
    fit_rows: int
    features: tuple = ()


def _batches(data_dir, instrument, days, horizon, clip, features=None):
    root = Path(data_dir)
    names = features_for(instrument) if features is None else tuple(features)
    others = [other for other in TARGET_INSTRUMENTS if other != instrument
              and any(name.endswith(f"_{other}") for name in names)]
    cross_names = [name for name in names if any(name.endswith(f"_{other}") for other in others)]

    def with_history(book):
        if not book.height:
            return build_features(book).with_columns(
                [pl.lit(0., dtype=pl.Float64).alias(name) for name in cross_names])
        if book['ts'].null_count():
            raise ValueError("Book timestamps must not be null")
        day = dt.datetime.fromtimestamp(int(book['ts'].min())/1000, dt.timezone.utc).date().isoformat()
        history = load_market_history(root, instrument, day,
                                      window_ms=max(REGIME_PARAMS['window_ms'],
                                                    ACTIVITY_PARAMS['activity_window_ms'],
                                                    ACTIVITY_PARAMS['stability_window_ms']),
                                      step_ms=REGIME_PARAMS['step_ms'])
        own = build_features(book, history=history)
        cross = load_cross_features(root, others, day, own['ts'])
        return own.join(cross.select('ts', *cross_names), on='ts', how='left', validate='1:1')

    return iter_batches(root, instrument, days, horizon, names, with_history, BOOK_COLUMNS, clip)


def fit(data_dir, instrument, train, horizons=None, max_fit_rows=500_000, seed=42, threads=4):
    """Return {horizon: FittedModel}, using a fresh notebook model per target.

    Clipping limits are estimated from this instrument's training targets
    only. Sampling and boundary purging match the notebook's shared helpers.
    Missing own-market books or target files raise an error. Unavailable
    cross-market observations are zero-filled, as in the notebook.
    """
    horizons = HORIZONS if horizons is None else list(horizons)
    if not horizons or any(h not in HORIZONS for h in horizons):
        raise ValueError("Select at least one known target horizon")
    days = day_range(*train)
    if max_fit_rows < len(days):
        raise ValueError("max_fit_rows must allow at least one row per training day")
    fitted = {}
    names = features_for(instrument)
    for h in horizons:
        clip = estimate_clip(Path(data_dir), instrument, days, h, CLIP_QUANTILES)
        model, n_rows = fit_model(
            make_model(seed, threads),
            _batches(data_dir, instrument, days, h, clip, features=names),
            n_days=len(days), max_fit_rows=max_fit_rows, seed=seed,
        )
        fitted[h] = FittedModel(model, clip, n_rows, names)
    return fitted


def score(data_dir, instrument, valid, fitted):
    """Return finite daily Pearson correlations per fitted horizon."""
    days = day_range(*valid)
    rho = {}
    for h, result in fitted.items():
        daily = evaluate_model(
            result.model,
            _batches(data_dir, instrument, days, h, result.clip,
                     features=result.features or features_for(instrument)),
            min_pairs=MIN_DAILY_PAIRS,
        )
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
