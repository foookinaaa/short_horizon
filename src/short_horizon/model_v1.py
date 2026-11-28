r"""Train and evaluate model_v1 with settings per currency and horizon.

Edit model_v1_config.py to change features or model parameters. BTC uses
the 500ms v12, 2s v12 and 8s v11 notebooks. ETH uses 500ms v11, 2s v3 and
8s v3. SOL and PEPE each use 500ms v3, 2s v3 and 8s v3.
Kalman resets daily; rolling features use causal previous-day history.

    python src/short_horizon/model_v1.py --data-dir ./data \
        --train 2025-09-15 2026-07-14 --valid 2026-07-15 2026-09-14

Defaults cover all four currencies and all three horizons.
This script evaluates models; it does not change predict.py or save weights.
"""
import argparse
import datetime as dt
from dataclasses import dataclass
from copy import deepcopy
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
from eth_500ms_features import ETH_FEATURE_METADATA, eth_features
from sol_500ms_features import SOL_FEATURE_METADATA, sol_features
from pepe_500ms_features import PEPE_FEATURE_METADATA, pepe_features

from model_v1_config import (
    FEATURES, CATBOOST_PARAMS, KALMAN_PARAMS, REGIME_PARAMS, ACTIVITY_PARAMS,
    MODEL_CONFIGS, model_config_for,
)

BASE_FEATURES = ("imbalance", "imbalance_kalman", "imbalance_residual",
                 "volatility_60s_bps", "mid_change_rate_60s")
BOOK_COLUMNS = ("ts", "bid_qty", "ask_qty", "bid_px", "ask_px") + tuple(
    f"{side}_v{i:02d}" for side in ("bid", "ask") for i in range(1, 12))
CLIP_QUANTILES = (.001, .999)
MIN_DAILY_PAIRS = 10_000

def features_for(instrument, horizon="y_500ms"):
    """Ordered input features for one currency and horizon."""
    return tuple(model_config_for(instrument, horizon)["features"])


CORE_FEATURES = (*BASE_FEATURES, "imbalance_cubic", "imbalance_fifth",
                 "spread_bps", "log_total_qty", "imbalance_std_5s")


def build_features(book, history=None, *, config=None, features=BASE_FEATURES):
    """Build core own-market features with the selected preprocessing settings.

    Sort before filtering, process every book row, and start a fresh filter
    on every call. Sampling and target alignment happen later in iter_batches.
    """
    config = config or dict(kalman_params=KALMAN_PARAMS, regime_params=REGIME_PARAMS,
                            activity_params=ACTIVITY_PARAMS)
    book = book.sort("ts")
    bid = book["bid_qty"].to_numpy().astype("float64")
    ask = book["ask_qty"].to_numpy().astype("float64")
    total = bid + ask
    x = np.where(total > 0, (bid-ask) / np.where(total > 0, total, 1.), 0.)
    filtered, residual = filter_imbalance(book["ts"].to_numpy(), x, **config["kalman_params"])
    core = pl.DataFrame({"ts": book["ts"], "imbalance": x, "imbalance_cubic": x**3, "imbalance_fifth": x**5,
                         "imbalance_kalman": filtered, "imbalance_residual": residual})
    regime = build_regime_features(book, history=history, **config["regime_params"])
    activity = build_activity_features(book, history=history, **config["activity_params"])
    return (core.join(regime, on="ts", how="left", validate="1:1")
            .join(activity, on="ts", how="left", validate="1:1")
            .sort("ts").select("ts", *features))


def make_model(seed=None, threads=None, params=None):
    settings = dict(CATBOOST_PARAMS if params is None else params)
    if seed is not None:
        settings["random_seed"] = seed
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        settings["thread_count"] = threads
    return CatBoostRegressor(**settings)


@dataclass
class FittedModel:
    model: CatBoostRegressor
    clip: tuple
    fit_rows: int
    features: tuple = ()
    config: dict | None = None


def build_market_features(data_dir, instrument, day, book, features=None, *,
                          horizon="y_500ms", config=None):
    """Build configured inputs with each market's notebook feature definitions."""
    root = Path(data_dir)
    config = model_config_for(instrument, horizon) if config is None else config
    names = tuple(config["features"] if features is None else features)
    cross_names = [name for name in names if any(
        name == f"{kind}_{other}"
        for other in TARGET_INSTRUMENTS if other != instrument
        for kind in ("imbalance", "return_500ms_bps", "imbalance_change_500ms"))]
    others = [other for other in TARGET_INSTRUMENTS if other != instrument
              and any(name.endswith(f"_{other}") for name in cross_names)]
    eth_names = [name for name in names if instrument == 'ETHUSDT_PERP'
                 and name in ETH_FEATURE_METADATA]
    sol_names = [name for name in names if instrument == 'SOLUSDT_PERP'
                 and name in SOL_FEATURE_METADATA]
    pepe_names = [name for name in names if instrument == '1000PEPEUSDT_PERP'
                  and name in PEPE_FEATURE_METADATA]
    custom_names = eth_names + sol_names + pepe_names
    extra_names = [name for name in names if name in EXTRA_FEATURE_METADATA and name not in custom_names]
    research_names = [name for name in names if name in RESEARCH_FEATURE_METADATA and name not in custom_names]
    hawkes_names = [name for name in names if name in HAWKES_FEATURE_METADATA]
    known = (set(CORE_FEATURES) | set(cross_names) | set(extra_names) | set(research_names)
             | set(hawkes_names) | set(custom_names))
    if len(set(names)) != len(names) or not names or any(name not in known for name in names):
        raise ValueError("Select unique known features for this instrument")
    if not book.height:
        return pl.DataFrame(schema={"ts": pl.Int64, **{name: pl.Float64 for name in names}})
    if book['ts'].null_count():
        raise ValueError("Book timestamps must not be null")
    regime, activity = config["regime_params"], config["activity_params"]
    history = load_market_history(root, instrument, day,
                                  window_ms=max(regime['window_ms'],
                                                activity['activity_window_ms'],
                                                activity['stability_window_ms']),
                                  step_ms=regime['step_ms'])
    result = build_features(book, history=history, config=config,
                            features=[name for name in names if name in CORE_FEATURES])
    if cross_names:
        cross = load_cross_features(root, others, day, result['ts'])
        result = result.join(cross.select('ts', *cross_names), on='ts', how='left', validate='1:1')
    if extra_names or research_names:
        extra = load_research_pack(root, instrument, day, book, extra_names, research_names, history=history)
        result = result.join(extra, on='ts', how='left', validate='1:1')
    if hawkes_names:
        hawkes = load_hawkes_features(root, instrument, day, book, hawkes_names)
        result = result.join(hawkes, on='ts', how='left', validate='1:1')
    if eth_names:
        # ETH spot basis and relative statistics use ETH as the reference market.
        # Reuse the notebook definitions, including their neutral missing-data fallback.
        eth_book = book.sort('ts')
        values = eth_features(root, day, eth_book, eth_names)
        custom = pl.DataFrame({'ts': eth_book['ts'], **{
            name: np.where(np.isfinite(value), value, 0.) for name, value in values.items()}})
        result = result.join(custom, on='ts', how='left', validate='1:1')
    if sol_names:
        # SOL basis and relative returns must use SOL prices as their reference.
        sol_book = book.sort('ts')
        values = sol_features(root, day, sol_book, sol_names)
        custom = pl.DataFrame({'ts': sol_book['ts'], **{
            name: np.where(np.isfinite(value), value, 0.) for name, value in values.items()}})
        result = result.join(custom, on='ts', how='left', validate='1:1')
    if pepe_names:
        # Keep PEPE units and USDC conversion identical to the notebook definitions.
        pepe_book = book.sort('ts')
        values = pepe_features(root, day, pepe_book, pepe_names)
        custom = pl.DataFrame({'ts': pepe_book['ts'], **{
            name: np.where(np.isfinite(value), value, 0.) for name, value in values.items()}})
        result = result.join(custom, on='ts', how='left', validate='1:1')
    return result.select('ts', *names)


def _batches(data_dir, instrument, days, horizon, clip, features=None, *, config=None):
    root = Path(data_dir)
    config = model_config_for(instrument, horizon) if config is None else config
    names = tuple(config["features"] if features is None else features)

    def with_history(book):
        if book['ts'].null_count():
            raise ValueError("Book timestamps must not be null")
        day = (dt.datetime.fromtimestamp(int(book['ts'].min())/1000, dt.timezone.utc).date().isoformat()
               if book.height else days[0])
        return build_market_features(root, instrument, day, book, features=names,
                                     horizon=horizon, config=config)

    return iter_batches(root, instrument, days, horizon, names, with_history, BOOK_COLUMNS, clip)


def fit(data_dir, instrument, train, horizons=None, max_fit_rows=500_000, seed=None, threads=None):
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
    for h in horizons:
        config = model_config_for(instrument, h)
        names = tuple(config["features"])
        estimator = make_model(seed, threads, params=config["catboost_params"])
        config["catboost_params"] = estimator.get_params()
        config["features"] = names
        sample_seed = config["catboost_params"].get("random_seed", 42)
        clip = estimate_clip(Path(data_dir), instrument, days, h, CLIP_QUANTILES)
        model, n_rows = fit_model(
            estimator,
            _batches(data_dir, instrument, days, h, clip, features=names, config=config),
            n_days=len(days), max_fit_rows=max_fit_rows, seed=sample_seed,
        )
        fitted[h] = FittedModel(model, clip, n_rows, names, deepcopy(config))
    return fitted


def score(data_dir, instrument, valid, fitted):
    """Return finite daily Pearson correlations per fitted horizon."""
    days = day_range(*valid)
    rho = {}
    for h, result in fitted.items():
        daily = evaluate_model(
            result.model,
            _batches(data_dir, instrument, days, h, result.clip,
                     features=result.features or features_for(instrument, h),
                     config=result.config),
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
    ap.add_argument("--seed", type=int, default=None, help="Override each model's configured seed")
    ap.add_argument("--threads", type=int, default=None, help="Override each model's configured thread count")
    args = ap.parse_args()
    try:
        days = day_range(*args.train)
        day_range(*args.valid)
    except ValueError as error:
        ap.error(str(error))
    if args.train[1] >= args.valid[0]:
        ap.error("Training must end before validation starts")
    if args.max_fit_rows < len(days) or (args.threads is not None and args.threads < 1):
        ap.error("Need positive threads and at least one allowed fit row per training day")
    if len(set(args.instruments)) != len(args.instruments) or len(set(args.horizons)) != len(args.horizons):
        ap.error("Instrument and horizon selections must not contain duplicates")

    cells = []
    print(f"{'instrument':20} {'horizon':9} {'fit_rows':>9} {'corr':>9} {'SE':>9} {'days':>5}", flush=True)
    for instrument in args.instruments:
        for h in args.horizons:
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
