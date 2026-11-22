"""Editable model settings for each currency and prediction horizon.

Edit MODEL_CONFIGS[instrument][horizon]["features"] or ["catboost_params"]
to customize one model. Feature order is the model's input order. Each entry
has independent dictionaries; editing one entry does not change another.
The defaults preserve the original model_v1. Only BTC y_2s uses btc_2_boost_v12.
CLI --seed and --threads override the corresponding configured parameters.
"""
from copy import deepcopy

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

BTC_2S_FEATURES = (
    'imbalance',
    'imbalance_kalman',
    'imbalance_residual',
    'volatility_60s_bps',
    'mid_change_rate_60s',
    'depth_imbalance_1',
    'microprice_offset_bps',
    'trade_vwap_gap_500ms_bps',
    'return_500ms_bps',
    'sampled_ofi_1s',
    'spot_imbalance_BTCUSDT_SPOT',
    'spot_basis_bps_BTCUSDC_SPOT',
    'spot_basis_bps_BTCFDUSD_SPOT',
    'imbalance_ETHUSDT_PERP',
    'imbalance_SOLUSDT_PERP',
    'imbalance_1000PEPEUSDT_PERP',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'imbalance_change_500ms_SOLUSDT_PERP',
    'deviation_5s__imbalance',
    'deviation_5s__depth_imbalance_1',
    'deviation_5s__trade_vwap_gap_500ms_bps',
    'realized_vol_30s_bps',
    'depth_imbalance_2',
    'depth_imbalance_3',
    'depth_ring_2_4',
    'depth_divergence_1_11',
    'depth_change_500ms',
    'trade_flow_100ms',
    'vwap_gap_100ms_bps',
    'vwap_gap_2s_bps',
    'vwap_gap_5s_bps',
    'venue_imbalance_BTCUSDC_SPOT',
    'venue_imbalance_BTCUSD1_SPOT',
    'venue_return_500ms_bps_BTCUSD1_SPOT',
    'venue_return_500ms_bps_ETHUSD1_SPOT',
    'venue_imbalance_SOLUSDT_SPOT',
    'relative_return_eth_btc_2s_bps',
    'hawkes_count_imbalance_500ms',
    'hawkes_log_trade_rate_10000ms',
    'hawkes_signed_burst_100_2000ms',
    'hawkes_log_trade_rate_2000ms_ETHUSDT_PERP',
)

BTC_2S_CATBOOST_PARAMS = dict(
    iterations=500,
    learning_rate=0.016693279762358588,
    depth=6,
    grow_policy='Depthwise',
    min_data_in_leaf=83,
    l2_leaf_reg=0.1449241238991687,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=1.8977710745066665,
    rsm=0.9862528132298237,
)

BTC_2S_KALMAN_PARAMS = dict(q=0.1, r=1.0, initial_variance=1.0, step_ms=500.0)


def default_config(instrument):
    """Original model, with own-market and cross-market roles preserved."""
    names = tuple(name.removesuffix(instrument) + "BTCUSDT_PERP"
                  if name.endswith(f"_{instrument}") else name for name in FEATURES)
    return dict(features=names, catboost_params=CATBOOST_PARAMS.copy(),
                kalman_params=KALMAN_PARAMS.copy(), regime_params=REGIME_PARAMS.copy(),
                activity_params=ACTIVITY_PARAMS.copy())


# Replace a features tuple or update a params dictionary in the desired entry.
# Example: MODEL_CONFIGS["ETHUSDT_PERP"]["y_2s"]["catboost_params"]["depth"] = 6
MODEL_CONFIGS = {
    "BTCUSDT_PERP": {
        "y_500ms": default_config("BTCUSDT_PERP"),
        "y_2s": {
            **default_config("BTCUSDT_PERP"),
            "features": tuple(BTC_2S_FEATURES),
            "catboost_params": BTC_2S_CATBOOST_PARAMS.copy(),
            "kalman_params": BTC_2S_KALMAN_PARAMS.copy(),
        },
        "y_8s": default_config("BTCUSDT_PERP"),
    },
    "ETHUSDT_PERP": {
        "y_500ms": default_config("ETHUSDT_PERP"),
        "y_2s": default_config("ETHUSDT_PERP"),
        "y_8s": default_config("ETHUSDT_PERP"),
    },
    "SOLUSDT_PERP": {
        "y_500ms": default_config("SOLUSDT_PERP"),
        "y_2s": default_config("SOLUSDT_PERP"),
        "y_8s": default_config("SOLUSDT_PERP"),
    },
    "1000PEPEUSDT_PERP": {
        "y_500ms": default_config("1000PEPEUSDT_PERP"),
        "y_2s": default_config("1000PEPEUSDT_PERP"),
        "y_8s": default_config("1000PEPEUSDT_PERP"),
    },
}


def model_config_for(instrument, horizon="y_500ms"):
    """Return an independent snapshot, suitable for training and later scoring."""
    if instrument not in MODEL_CONFIGS:
        raise ValueError(f"Unknown target instrument: {instrument}")
    if horizon not in MODEL_CONFIGS[instrument]:
        raise ValueError(f"Unknown target horizon: {horizon}")
    return deepcopy(MODEL_CONFIGS[instrument][horizon])
