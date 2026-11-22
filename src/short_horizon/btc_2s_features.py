"""Selectable causal feature catalogue for the BTC 2 s feature experiment.

Reuse the existing loaders; do not fit preprocessing or read target labels.
The original seven-feature model uses q=0.1, independently of the 500 ms model.
"""
import numpy as np
import polars as pl

from book_activity_features import build_activity_features, load_market_history
from cross_asset_features import load_cross_features
from hawkes_features import HAWKES_FEATURE_METADATA, load_hawkes_features
from kalman import filter_imbalance
from multitable_features import EXTRA_FEATURE_METADATA
from regime_features import build_regime_features
from research_features import RESEARCH_FEATURE_METADATA, load_research_pack

INSTRUMENT = 'BTCUSDT_PERP'
BASE_FEATURES = ('imbalance', 'imbalance_cubic', 'imbalance_fifth',
                 'imbalance_kalman', 'imbalance_residual', 'volatility_60s_bps',
                 'spread_bps', 'log_total_qty', 'mid_change_rate_60s', 'imbalance_std_5s')
BASELINE_FEATURES = ('imbalance', 'imbalance_kalman', 'imbalance_residual',
                     'volatility_60s_bps', 'log_total_qty', 'mid_change_rate_60s', 'imbalance_std_5s')
CROSS_MARKETS = ('ETHUSDT_PERP', 'SOLUSDT_PERP', '1000PEPEUSDT_PERP')
CROSS_FEATURES = tuple(f'{kind}_{market}' for market in CROSS_MARKETS
                       for kind in ('imbalance', 'return_500ms_bps', 'imbalance_change_500ms'))
BOOK_COLUMNS = ('ts', 'bid_qty', 'ask_qty', 'bid_px', 'ask_px') + tuple(
    f'{side}_v{i:02d}' for side in ('bid', 'ask') for i in range(1, 12))
CANDIDATE_FEATURES = tuple(dict.fromkeys(
    (*BASE_FEATURES, *CROSS_FEATURES, *EXTRA_FEATURE_METADATA,
     *RESEARCH_FEATURE_METADATA,
     *(name for name in HAWKES_FEATURE_METADATA if not name.endswith('_BTCUSDT_PERP')))))
KALMAN_PARAMS = dict(q=.1, r=1., initial_variance=1., step_ms=500.)


def build_core_features(book, history=None, kalman_params=None):
    book = book.sort('ts')
    bid, ask = (book[c].to_numpy().astype(float) for c in ('bid_qty', 'ask_qty'))
    total = bid + ask
    x = np.where(total > 0, (bid-ask)/np.where(total > 0, total, 1.), 0.)
    filtered, residual = filter_imbalance(book['ts'].to_numpy(), x,
                                          **(KALMAN_PARAMS if kalman_params is None else kalman_params))
    core = pl.DataFrame({'ts': book['ts'], 'imbalance': x, 'imbalance_cubic': x**3,
                         'imbalance_fifth': x**5, 'imbalance_kalman': filtered,
                         'imbalance_residual': residual})
    regime = build_regime_features(book, history, window_ms=60_000, min_returns=100, step_ms=500)
    activity = build_activity_features(book, history, activity_window_ms=60_000,
                                       min_pairs=100, stability_window_ms=5_000,
                                       min_observations=8, step_ms=500)
    return core.join(regime, on='ts', how='left', validate='1:1').join(
        activity, on='ts', how='left', validate='1:1').sort('ts')


def build_feature_table(root, day, book, selected, kalman_params=None, coverage_records=None):
    """Selected columns in requested order; preserve the original missingness rules."""
    selected = tuple(selected)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(CANDIDATE_FEATURES):
        raise ValueError('Select unique known BTC 2 s features')
    if not book.height:
        return pl.DataFrame(schema={'ts': pl.Int64, **{name: pl.Float64 for name in selected}})
    history = load_market_history(root, INSTRUMENT, day, window_ms=60_000, step_ms=500)
    result = build_core_features(book, history, kalman_params)
    cross_names = [f for f in selected if f in CROSS_FEATURES]
    if cross_names:
        markets = [m for m in CROSS_MARKETS if any(f.endswith('_'+m) for f in cross_names)]
        cross = load_cross_features(root, markets, day, result['ts'])
        result = result.join(cross.select('ts', *cross_names), on='ts', how='left', validate='1:1')
    extra = [f for f in selected if f in EXTRA_FEATURE_METADATA]
    research = [f for f in selected if f in RESEARCH_FEATURE_METADATA]
    if extra or research:
        table = load_research_pack(root, INSTRUMENT, day, book, extra, research,
                                   history=history, coverage_records=coverage_records)
        result = result.join(table, on='ts', how='left', validate='1:1')
    hawkes = [f for f in selected if f in HAWKES_FEATURE_METADATA]
    if hawkes:
        table = load_hawkes_features(root, INSTRUMENT, day, book, hawkes, coverage_records)
        result = result.join(table, on='ts', how='left', validate='1:1')
    return result.select('ts', *selected)
