r"""Final btc_500_boost_v12 setup, applied to all four target perpetuals.

Fit a separate model for each instrument/horizon using the notebook's 31
selected features and fixed CatBoost parameters. Own-market book, quote,
trade, research and Hawkes features follow the selected instrument. Cross
book imbalances use the other three perpetuals; ETH return/count signals
remain the reference except for ETH models, which use BTC instead.
Kalman resets each day; rolling features use causal previous-day history.

    python src/short_horizon/model_v1.py --data-dir ./data \
        --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14

Defaults cover all four currencies and all three horizons. Use
--instruments BTCUSDT_PERP --horizons y_500ms for the notebook's scope.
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
from multitable_features import EXTRA_FEATURE_METADATA
from research_features import RESEARCH_FEATURE_METADATA, load_research_pack
from hawkes_features import HAWKES_FEATURE_METADATA, load_hawkes_features

BASE_FEATURES = ("imbalance", "imbalance_kalman", "imbalance_residual",
                 "volatility_60s_bps", "mid_change_rate_60s")
BOOK_COLUMNS = ("ts", "bid_qty", "ask_qty", "bid_px", "ask_px") + tuple(
    f"{side}_v{i:02d}" for side in ("bid", "ask") for i in range(1, 12))
CLIP_QUANTILES = (.001, .999)
MIN_DAILY_PAIRS = 10_000
KALMAN_PARAMS = dict(q=.3, r=1., initial_variance=1., step_ms=500.)
REGIME_PARAMS = dict(window_ms=60_000, min_returns=100, step_ms=500)
ACTIVITY_PARAMS = dict(activity_window_ms=60_000, min_pairs=100,
                      stability_window_ms=5_000, min_observations=8, step_ms=500)
CATBOOST_PARAMS = dict(
    iterations=600, learning_rate=0.026359847572268943, depth=7,
    grow_policy="Depthwise", min_data_in_leaf=438, l2_leaf_reg=0.12968438578745126,
    loss_function="RMSE", random_seed=42, thread_count=4,
    use_best_model=False, verbose=False, allow_writing_files=False,
    random_strength=1.9997901092199892, rsm=0.9021441658600717,
)

# Frozen BTC reference selection from the final v12 notebook.
FEATURES = (
    'imbalance',
    'imbalance_kalman',
    'imbalance_residual',
    'volatility_60s_bps',
    'mid_change_rate_60s',
    'depth_imbalance_1',
    'microprice_offset_bps',
    'trade_vwap_gap_500ms_bps',
    'return_100ms_bps',
    'return_500ms_bps',
    'imbalance_ETHUSDT_PERP',
    'imbalance_SOLUSDT_PERP',
    'imbalance_1000PEPEUSDT_PERP',
    'return_500ms_bps_ETHUSDT_PERP',
    'realized_vol_30s_bps',
    'depth_imbalance_2',
    'depth_divergence_1_11',
    'depth_change_500ms',
    'trade_flow_100ms',
    'vwap_gap_100ms_bps',
    'vwap_gap_2s_bps',
    'log_trade_count_500ms',
    'hawkes_count_imbalance_100ms',
    'hawkes_log_trade_rate_100ms',
    'hawkes_log_trade_rate_10000ms',
    'hawkes_volume_imbalance_100ms',
    'hawkes_count_burst_100_2000ms',
    'hawkes_signed_burst_100_2000ms',
    'hawkes_count_burst_500_10000ms',
    'hawkes_count_imbalance_500ms_ETHUSDT_PERP',
    'hawkes_log_trade_rate_500ms_ETHUSDT_PERP',
)


def features_for(instrument):
    """Keep the v12 selection, swapping BTC and the target's market roles.

    For example, ETH's explicit cross-market signals become BTC signals in
    an ETH model. SOL/PEPE models retain ETH as their reference market.
    """
    if instrument not in TARGET_INSTRUMENTS:
        raise ValueError(f"Unknown target instrument: {instrument}")
    if instrument == "BTCUSDT_PERP":
        return FEATURES
    return tuple(name.removesuffix(instrument) + "BTCUSDT_PERP"
                 if name.endswith(f"_{instrument}") else name for name in FEATURES)


def build_features(book, history=None):
    """The notebook's five selected core own-market features.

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


def build_market_features(data_dir, instrument, day, book, features=None):
    """Build the complete v12 input table, also usable without target labels."""
    root = Path(data_dir)
    names = features_for(instrument) if features is None else tuple(features)
    cross_names = [name for name in names if any(
        name == f"{kind}_{other}"
        for other in TARGET_INSTRUMENTS if other != instrument
        for kind in ("imbalance", "return_500ms_bps", "imbalance_change_500ms"))]
    others = [other for other in TARGET_INSTRUMENTS if other != instrument
              and any(name.endswith(f"_{other}") for name in cross_names)]
    extra_names = [name for name in names if name in EXTRA_FEATURE_METADATA]
    research_names = [name for name in names if name in RESEARCH_FEATURE_METADATA]
    hawkes_names = [name for name in names if name in HAWKES_FEATURE_METADATA]
    known = set(BASE_FEATURES) | set(cross_names) | set(extra_names) | set(research_names) | set(hawkes_names)
    if len(set(names)) != len(names) or not names or any(name not in known for name in names):
        raise ValueError("Select unique known features for this instrument")
    if not book.height:
        return pl.DataFrame(schema={"ts": pl.Int64, **{name: pl.Float64 for name in names}})
    if book['ts'].null_count():
        raise ValueError("Book timestamps must not be null")
    history = load_market_history(root, instrument, day,
                                  window_ms=max(REGIME_PARAMS['window_ms'],
                                                ACTIVITY_PARAMS['activity_window_ms'],
                                                ACTIVITY_PARAMS['stability_window_ms']),
                                  step_ms=REGIME_PARAMS['step_ms'])
    result = build_features(book, history=history)
    if cross_names:
        cross = load_cross_features(root, others, day, result['ts'])
        result = result.join(cross.select('ts', *cross_names), on='ts', how='left', validate='1:1')
    if extra_names or research_names:
        extra = load_research_pack(root, instrument, day, book, extra_names, research_names, history=history)
        result = result.join(extra, on='ts', how='left', validate='1:1')
    if hawkes_names:
        hawkes = load_hawkes_features(root, instrument, day, book, hawkes_names)
        result = result.join(hawkes, on='ts', how='left', validate='1:1')
    return result.select('ts', *names)


def _batches(data_dir, instrument, days, horizon, clip, features=None):
    root = Path(data_dir)
    names = features_for(instrument) if features is None else tuple(features)

    def with_history(book):
        if book['ts'].null_count():
            raise ValueError("Book timestamps must not be null")
        day = (dt.datetime.fromtimestamp(int(book['ts'].min())/1000, dt.timezone.utc).date().isoformat()
               if book.height else days[0])
        return build_market_features(root, instrument, day, book, features=names)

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
