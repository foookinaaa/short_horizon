"""Editable model settings for each currency and prediction horizon.

Edit MODEL_CONFIGS[instrument][horizon]["features"] or ["catboost_params"]
to customize one model. Feature order is the model's input order. Each entry
has independent dictionaries; editing one entry does not change another.
BTC uses the latest 500ms v12, 2s v12 and 8s v11 notebook settings.
ETH uses the 500ms v11, 2s v3 and 8s v3 notebook settings.
SOL uses the 500ms v3, 2s v3 and 8s v3 notebook settings.
PEPE uses the 500ms v3, 2s v3 and 8s v3 notebook settings.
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

# Snapshot of notebooks/btc/500ms/btc_500_boost_v12.ipynb.
BTC_500MS_FEATURES = (
    'vwap_gap_100ms_bps',
    'depth_imbalance_1',
    'imbalance_residual',
    'microprice_offset_bps',
    'deviation_5s__depth_imbalance_1',
    'imbalance',
    'imbalance_ETHUSDT_PERP',
    'depth_imbalance_2',
    'trade_flow_100ms',
    'depth_change_500ms',
    'mid_change_rate_60s',
    'trade_vwap_gap_500ms_bps',
    'hawkes_log_trade_rate_100ms',
    'venue_imbalance_SOLUSDT_SPOT',
    'imbalance_1000PEPEUSDT_PERP',
    'hawkes_log_trade_rate_10000ms',
    'depth_x_vol_ratio',
    'depth_ring_2_4',
    'venue_imbalance_BTCUSDC_SPOT',
    'imbalance_SOLUSDT_PERP',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'volatility_60s_bps',
    'depth_imbalance_3',
    'hawkes_log_trade_rate_500ms_ETHUSDT_PERP',
    'venue_return_500ms_bps_BTCUSD1_SPOT',
    'deviation_5s__imbalance',
    'deviation_5s__trade_vwap_gap_500ms_bps',
    'return_500ms_bps',
    'realized_vol_30s_bps',
    'venue_return_500ms_bps_ETHUSD1_SPOT',
    'hawkes_log_trade_rate_2000ms_ETHUSDT_PERP',
    'relative_return_eth_btc_2s_bps',
    'hawkes_log_volume_rate_100ms',
    'hawkes_count_imbalance_100ms',
    'log_depth_4',
    'hawkes_signed_burst_100_2000ms',
    'hawkes_volume_imbalance_100ms',
)

BTC_500MS_CATBOOST_PARAMS = dict(
    iterations=650,
    learning_rate=0.02453849290634947,
    depth=7,
    grow_policy='Depthwise',
    min_data_in_leaf=183,
    l2_leaf_reg=0.06334935128380313,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.3523988629007677,
    rsm=0.7390551720567696,
)

BTC_500MS_KALMAN_PARAMS = {'q': 0.3, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}

# Snapshot of notebooks/btc/2s/btc_2_boost_v12.ipynb.
BTC_2S_FEATURES = (
    'vwap_gap_100ms_bps',
    'depth_imbalance_1',
    'imbalance_residual',
    'microprice_offset_bps',
    'deviation_5s__depth_imbalance_1',
    'imbalance',
    'imbalance_ETHUSDT_PERP',
    'depth_imbalance_2',
    'trade_flow_100ms',
    'depth_change_500ms',
    'mid_change_rate_60s',
    'trade_vwap_gap_500ms_bps',
    'hawkes_log_trade_rate_100ms',
    'venue_imbalance_SOLUSDT_SPOT',
    'imbalance_1000PEPEUSDT_PERP',
    'hawkes_log_trade_rate_10000ms',
    'depth_x_vol_ratio',
    'depth_ring_2_4',
    'venue_imbalance_BTCUSDC_SPOT',
    'imbalance_SOLUSDT_PERP',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'volatility_60s_bps',
    'depth_imbalance_3',
    'hawkes_log_trade_rate_500ms_ETHUSDT_PERP',
    'venue_return_500ms_bps_BTCUSD1_SPOT',
    'deviation_5s__imbalance',
    'deviation_5s__trade_vwap_gap_500ms_bps',
    'return_500ms_bps',
    'realized_vol_30s_bps',
    'hawkes_log_trade_rate_2000ms_ETHUSDT_PERP',
    'relative_return_eth_btc_2s_bps',
    'hawkes_log_volume_rate_100ms',
    'hawkes_count_imbalance_100ms',
    'hawkes_volume_imbalance_100ms',
    'spot_basis_bps_BTCUSDC_SPOT',
    'spot_basis_bps_BTCFDUSD_SPOT',
)

BTC_2S_CATBOOST_PARAMS = dict(
    iterations=550,
    learning_rate=0.020704073761301168,
    depth=7,
    grow_policy='Depthwise',
    min_data_in_leaf=403,
    l2_leaf_reg=0.07965867548440317,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.1496329224424264,
    rsm=0.88995634674519,
)

BTC_2S_KALMAN_PARAMS = {'q': 0.1, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}

# Snapshot of notebooks/btc/8s/btc_8_boost_v11.ipynb.
BTC_8S_FEATURES = (
    'imbalance',
    'depth_imbalance_1',
    'depth_imbalance_2',
    'imbalance_residual',
    'microprice_offset_bps',
    'imbalance_ETHUSDT_PERP',
    'venue_imbalance_BTCUSDC_SPOT',
    'depth_ring_2_4',
    'depth_change_500ms',
    'deviation_5s__depth_imbalance_1',
    'spot_basis_bps_BTCFDUSD_SPOT',
    'sampled_ofi_1s',
    'depth_imbalance_3',
    'venue_imbalance_SOLUSDT_SPOT',
    'imbalance_1000PEPEUSDT_PERP',
    'venue_imbalance_ETHUSDC_SPOT',
    'vwap_gap_100ms_bps',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'relative_return_eth_btc_2s_bps',
    'spot_basis_bps_BTCUSDC_SPOT',
    'depth_change_2s',
)

BTC_8S_CATBOOST_PARAMS = dict(
    iterations=600,
    learning_rate=0.01592851657711025,
    depth=5,
    grow_policy='Depthwise',
    min_data_in_leaf=640,
    l2_leaf_reg=6.986052973989148,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=1.0657073799240928,
    rsm=0.8269293228705024,
)

BTC_8S_KALMAN_PARAMS = {'q': 0.01, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}


# Snapshot of notebooks/eth/500ms/eth_500_boost_v11.ipynb.
ETH_500MS_FEATURES = (
    'microprice_offset_bps',
    'depth_imbalance_1',
    'imbalance_residual',
    'vwap_gap_100ms_bps',
    'trade_flow_100ms',
    'imbalance',
    'deviation_5s__depth_imbalance_1',
    'trade_vwap_gap_500ms_bps',
    'depth_imbalance_2',
    'imbalance_1000PEPEUSDT_PERP',
    'deviation_5s__imbalance',
    'depth_change_500ms',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'mid_change_rate_60s',
    'depth_x_vol_ratio',
    'imbalance_BTCUSDT_PERP',
    'hawkes_log_trade_rate_100ms',
    'depth_ring_2_4',
    'venue_imbalance_SOLUSDT_SPOT',
    'imbalance_SOLUSDT_PERP',
    'hawkes_log_trade_rate_10000ms',
    'deviation_5s__trade_vwap_gap_500ms_bps',
    'volatility_60s_bps',
    'imbalance_change_500ms_SOLUSDT_PERP',
    'depth_imbalance_3',
    'hawkes_log_trade_rate_2000ms',
    'realized_vol_30s_bps',
    'venue_imbalance_SOLUSDC_SPOT',
    'vwap_gap_2s_bps',
    'hawkes_count_imbalance_100ms',
    'venue_imbalance_ETHUSDC_SPOT',
    'deviation_5s__microprice_offset_bps',
    'return_500ms_bps',
    'spot_basis_bps_ETHUSDC_SPOT',
    'hawkes_volume_imbalance_100ms',
    'hawkes_log_trade_rate_500ms',
    'depth_imbalance_4',
)

ETH_500MS_CATBOOST_PARAMS = dict(
    iterations=500,
    learning_rate=0.018418489195014535,
    depth=6,
    grow_policy='Depthwise',
    min_data_in_leaf=390,
    l2_leaf_reg=0.5162211035361028,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=1.9865171830758124,
    rsm=0.7459120701049644,
)

ETH_500MS_KALMAN_PARAMS = {'q': 0.3, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}

# Snapshot of notebooks/eth/2s/eth_2_v3.ipynb.
ETH_2S_FEATURES = (
    'microprice_offset_bps',
    'depth_imbalance_1',
    'imbalance',
    'depth_imbalance_2',
    'imbalance_residual',
    'depth_change_500ms',
    'deviation_5s__depth_imbalance_1',
    'vwap_gap_100ms_bps',
    'imbalance_1000PEPEUSDT_PERP',
    'venue_imbalance_ETHUSDC_SPOT',
    'depth_ring_2_4',
    'trade_flow_100ms',
    'depth_divergence_1_11',
    'imbalance_SOLUSDT_PERP',
    'imbalance_change_500ms_SOLUSDT_PERP',
    'depth_imbalance_3',
    'imbalance_BTCUSDT_PERP',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'venue_imbalance_SOLUSDT_SPOT',
    'deviation_5s__microprice_offset_bps',
    'deviation_5s__imbalance',
    'spot_basis_bps_ETHUSDC_SPOT',
    'venue_imbalance_SOLUSDC_SPOT',
    'spot_basis_bps_ETHFDUSD_SPOT',
    'volatility_60s_bps',
    'hawkes_log_trade_rate_100ms',
    'hawkes_count_burst_500_10000ms',
    'trade_vwap_gap_500ms_bps',
    'return_500ms_bps',
    'mid_change_rate_60s',
    'sampled_ofi_1s',
    'depth_change_2s',
    'hawkes_log_trade_rate_10000ms',
    'hawkes_log_trade_rate_2000ms',
    'hawkes_log_trade_rate_2000ms_BTCUSDT_PERP',
    'hawkes_log_volume_rate_100ms',
    'hawkes_direction_change_500_10000ms',
)

ETH_2S_CATBOOST_PARAMS = dict(
    iterations=550,
    learning_rate=0.02123510654106782,
    depth=6,
    grow_policy='Depthwise',
    min_data_in_leaf=694,
    l2_leaf_reg=0.3687173289050276,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.31741173273542,
    rsm=0.8558966518495418,
)

ETH_2S_KALMAN_PARAMS = {'q': 0.1, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}

# Snapshot of notebooks/eth/8s/eth_8_v3.ipynb.
ETH_8S_FEATURES = (
    'microprice_offset_bps',
    'depth_imbalance_1',
    'imbalance',
    'depth_imbalance_2',
    'imbalance_residual',
    'depth_change_500ms',
    'deviation_5s__depth_imbalance_1',
    'vwap_gap_100ms_bps',
    'imbalance_1000PEPEUSDT_PERP',
    'venue_imbalance_ETHUSDC_SPOT',
    'depth_ring_2_4',
    'trade_flow_100ms',
    'depth_divergence_1_11',
    'imbalance_SOLUSDT_PERP',
    'imbalance_change_500ms_SOLUSDT_PERP',
    'depth_imbalance_3',
    'imbalance_BTCUSDT_PERP',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'venue_imbalance_SOLUSDT_SPOT',
    'deviation_5s__microprice_offset_bps',
    'deviation_5s__imbalance',
    'spot_basis_bps_ETHUSDC_SPOT',
    'venue_imbalance_SOLUSDC_SPOT',
    'spot_basis_bps_ETHFDUSD_SPOT',
    'hawkes_log_trade_rate_100ms',
    'sampled_ofi_1s',
    'hawkes_log_trade_rate_10000ms',
    'hawkes_log_trade_rate_2000ms',
    'hawkes_log_volume_rate_100ms',
    'hawkes_direction_change_500_10000ms',
)

ETH_8S_CATBOOST_PARAMS = dict(
    iterations=500,
    learning_rate=0.01835571094706807,
    depth=7,
    grow_policy='Depthwise',
    min_data_in_leaf=50,
    l2_leaf_reg=13.166155548104681,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=1.9222674242264213,
    rsm=0.933712839060492,
)

ETH_8S_KALMAN_PARAMS = {'q': 0.01, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}


# Snapshot of notebooks/sol/500ms/sol_500_v3.ipynb.
SOL_500MS_FEATURES = (
    'imbalance',
    'microprice_offset_bps',
    'imbalance_residual',
    'deviation_5s__imbalance',
    'deviation_5s__microprice_offset_bps',
    'imbalance_ETHUSDT_PERP',
    'venue_imbalance_SOLUSDT_SPOT',
    'trade_flow_100ms',
    'vwap_gap_100ms_bps',
    'imbalance_1000PEPEUSDT_PERP',
    'trade_vwap_gap_500ms_bps',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'spot_basis_bps_SOLUSDT_SPOT',
    'imbalance_BTCUSDT_PERP',
    'volatility_60s_bps',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'hawkes_log_trade_rate_100ms',
    'relative_return_eth_sol_2s_bps',
    'spot_basis_bps_SOLUSDC_SPOT',
    'return_500ms_bps',
    'depth_imbalance_1',
    'mid_change_rate_60s',
    'venue_imbalance_SOLUSDC_SPOT',
    'deviation_5s__depth_imbalance_1',
    'hawkes_log_trade_rate_500ms_ETHUSDT_PERP',
    'hawkes_log_trade_rate_2000ms_ETHUSDT_PERP',
    'vwap_gap_2s_bps',
    'realized_vol_30s_bps',
    'depth_change_500ms',
    'hawkes_log_volume_rate_100ms',
    'hawkes_log_trade_rate_2000ms_BTCUSDT_PERP',
    'hawkes_log_trade_rate_500ms_BTCUSDT_PERP',
    'hawkes_signed_burst_100_2000ms',
    'hawkes_log_trade_rate_500ms',
    'hawkes_log_trade_rate_2000ms',
    'hawkes_log_trade_rate_10000ms',
    'hawkes_log_trade_rate_500ms_1000PEPEUSDT_PERP',
)

SOL_500MS_CATBOOST_PARAMS = dict(
    iterations=400,
    learning_rate=0.016390294609183995,
    depth=7,
    grow_policy='Depthwise',
    min_data_in_leaf=121,
    l2_leaf_reg=0.10208361114083343,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.138909396809381,
    rsm=0.9060339856946787,
)

SOL_500MS_KALMAN_PARAMS = {'q': 0.3, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}

# Snapshot of notebooks/sol/2s/sol_2_v3.ipynb.
SOL_2S_FEATURES = (
    'deviation_5s__imbalance',
    'microprice_offset_bps',
    'deviation_5s__microprice_offset_bps',
    'imbalance_residual',
    'imbalance',
    'imbalance_ETHUSDT_PERP',
    'imbalance_1000PEPEUSDT_PERP',
    'deviation_5s__depth_imbalance_1',
    'depth_imbalance_1',
    'venue_imbalance_SOLUSDT_SPOT',
    'depth_change_500ms',
    'relative_return_eth_sol_2s_bps',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'venue_imbalance_SOLUSDC_SPOT',
    'imbalance_BTCUSDT_PERP',
    'vwap_gap_100ms_bps',
    'mid_change_rate_60s',
    'spot_basis_bps_SOLUSDC_SPOT',
    'vwap_gap_2s_bps',
    'trade_vwap_gap_500ms_bps',
    'trade_flow_100ms',
    'spot_basis_bps_SOLUSDT_SPOT',
    'volatility_60s_bps',
    'realized_vol_30s_bps',
    'hawkes_log_trade_rate_2000ms_ETHUSDT_PERP',
    'return_500ms_bps',
    'hawkes_log_trade_rate_2000ms_BTCUSDT_PERP',
    'hawkes_log_trade_rate_500ms_BTCUSDT_PERP',
    'hawkes_log_trade_rate_500ms_ETHUSDT_PERP',
    'hawkes_log_volume_rate_100ms',
    'hawkes_log_trade_rate_10000ms',
    'hawkes_log_trade_rate_100ms',
    'hawkes_log_volume_rate_10000ms',
)

SOL_2S_CATBOOST_PARAMS = dict(
    iterations=550,
    learning_rate=0.02123510654106782,
    depth=6,
    grow_policy='Depthwise',
    min_data_in_leaf=694,
    l2_leaf_reg=0.3687173289050276,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.31741173273542,
    rsm=0.8558966518495418,
)

SOL_2S_KALMAN_PARAMS = {'q': 0.1, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}

# Snapshot of notebooks/sol/8s/sol_8_v3.ipynb.
SOL_8S_FEATURES = (
    'microprice_offset_bps',
    'imbalance',
    'deviation_5s__microprice_offset_bps',
    'depth_divergence_1_11',
    'imbalance_residual',
    'deviation_5s__imbalance',
    'depth_imbalance_1',
    'deviation_5s__depth_imbalance_1',
    'imbalance_ETHUSDT_PERP',
    'imbalance_1000PEPEUSDT_PERP',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'depth_change_500ms',
    'mean_2s__microprice_offset_bps',
    'venue_imbalance_SOLUSDT_SPOT',
    'spot_basis_bps_SOLUSDT_SPOT',
    'spot_basis_bps_SOLUSDC_SPOT',
    'relative_return_eth_sol_2s_bps',
    'venue_imbalance_SOLUSDC_SPOT',
    'imbalance_BTCUSDT_PERP',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'venue_imbalance_ETHUSDC_SPOT',
    'depth_imbalance_2',
    'venue_return_500ms_bps_ETHUSD1_SPOT',
    'depth_ring_2_4',
    'depth_change_2s',
    'depth_imbalance_3',
    'spot_basis_bps_SOLFDUSD_SPOT',
    'vwap_gap_100ms_bps',
    'trade_flow_100ms',
    'hawkes_volume_imbalance_10000ms',
)

SOL_8S_CATBOOST_PARAMS = dict(
    iterations=600,
    learning_rate=0.012155280850942082,
    depth=7,
    grow_policy='Depthwise',
    min_data_in_leaf=913,
    l2_leaf_reg=6.448161209975376,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.2797974437642003,
    rsm=0.8171662536972392,
)

SOL_8S_KALMAN_PARAMS = {'q': 0.01, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}



# notebooks/pepe/500ms/pepe_500_v3.ipynb
PEPE_500MS_FEATURES = (
    'trade_flow_100ms',
    'imbalance_residual',
    'imbalance',
    'microprice_offset_bps',
    'vwap_gap_100ms_bps',
    'imbalance_ETHUSDT_PERP',
    'depth_imbalance_1',
    'deviation_5s__depth_imbalance_1',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'imbalance_change_500ms_SOLUSDT_PERP',
    'depth_imbalance_2',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'depth_divergence_1_11',
    'imbalance_SOLUSDT_PERP',
    'venue_imbalance_SOLUSDT_SPOT',
    'deviation_5s__imbalance',
    'depth_ring_2_4',
    'depth_x_vol_ratio',
    'depth_imbalance_3',
    'depth_imbalance_4',
    'depth_change_500ms',
    'mid_change_rate_60s',
    'imbalance_BTCUSDT_PERP',
    'hawkes_log_trade_rate_100ms',
    'trade_vwap_gap_500ms_bps',
    'deviation_5s__trade_vwap_gap_500ms_bps',
    'return_500ms_bps',
    'venue_imbalance_SOLUSDC_SPOT',
    'volatility_60s_bps',
    'hawkes_log_trade_rate_10000ms',
    'realized_vol_30s_bps',
    'deviation_5s__microprice_offset_bps',
    'venue_imbalance_1000PEPEUSDC_PERP',
    'hawkes_log_trade_rate_500ms',
    'venue_return_500ms_bps_1000PEPEUSDC_PERP',
    'hawkes_log_trade_rate_2000ms_ETHUSDT_PERP',
    'hawkes_log_trade_rate_500ms_ETHUSDT_PERP',
)

PEPE_500MS_CATBOOST_PARAMS = dict(
    iterations=550,
    learning_rate=0.018792394717818812,
    depth=6,
    grow_policy='Depthwise',
    min_data_in_leaf=1117,
    l2_leaf_reg=0.6952135296871266,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.4720483416729926,
    rsm=0.8483516507559017,
)

PEPE_500MS_KALMAN_PARAMS = {'q': 0.1, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}


# notebooks/pepe/2s/pepe_2_v3.ipynb
PEPE_2S_FEATURES = (
    'trade_flow_100ms',
    'imbalance_residual',
    'imbalance',
    'microprice_offset_bps',
    'vwap_gap_100ms_bps',
    'imbalance_ETHUSDT_PERP',
    'depth_imbalance_1',
    'deviation_5s__depth_imbalance_1',
    'imbalance_change_500ms_ETHUSDT_PERP',
    'imbalance_change_500ms_SOLUSDT_PERP',
    'depth_imbalance_2',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'depth_divergence_1_11',
    'imbalance_SOLUSDT_PERP',
    'venue_imbalance_SOLUSDT_SPOT',
    'deviation_5s__imbalance',
    'depth_ring_2_4',
    'depth_x_vol_ratio',
    'depth_imbalance_3',
    'depth_imbalance_4',
    'depth_change_500ms',
    'mid_change_rate_60s',
    'imbalance_BTCUSDT_PERP',
    'hawkes_log_trade_rate_100ms',
    'trade_vwap_gap_500ms_bps',
    'deviation_5s__trade_vwap_gap_500ms_bps',
    'return_500ms_bps',
    'venue_imbalance_SOLUSDC_SPOT',
    'volatility_60s_bps',
    'hawkes_log_trade_rate_10000ms',
    'deviation_5s__microprice_offset_bps',
    'venue_imbalance_1000PEPEUSDC_PERP',
    'hawkes_log_trade_rate_500ms',
    'venue_return_500ms_bps_1000PEPEUSDC_PERP',
    'hawkes_log_trade_rate_2000ms_ETHUSDT_PERP',
    'hawkes_log_trade_rate_500ms_ETHUSDT_PERP',
    'hawkes_log_volume_rate_100ms',
    'hawkes_log_trade_rate_2000ms_BTCUSDT_PERP',
    'hawkes_log_trade_rate_500ms_SOLUSDT_PERP',
)

PEPE_2S_CATBOOST_PARAMS = dict(
    iterations=550,
    learning_rate=0.02052091874125625,
    depth=7,
    grow_policy='Depthwise',
    min_data_in_leaf=620,
    l2_leaf_reg=2.2468764997739927,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.4951714141638277,
    rsm=0.8372996070372588,
)

PEPE_2S_KALMAN_PARAMS = {'q': 0.003, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}


# notebooks/pepe/8s/pepe_8_v3.ipynb
PEPE_8S_FEATURES = (
    'imbalance',
    'depth_imbalance_1',
    'depth_imbalance_2',
    'imbalance_residual',
    'imbalance_BTCUSDT_PERP',
    'venue_imbalance_1000PEPEUSDC_PERP',
    'depth_ring_2_4',
    'depth_change_500ms',
    'deviation_5s__depth_imbalance_1',
    'depth_imbalance_3',
    'venue_imbalance_SOLUSDT_SPOT',
    'imbalance_ETHUSDT_PERP',
    'vwap_gap_100ms_bps',
    'imbalance_change_500ms_BTCUSDT_PERP',
    'quote_basis_bps_1000PEPEUSDC_PERP',
    'hawkes_count_burst_100_2000ms',
    'hawkes_log_trade_rate_100ms',
    'hawkes_direction_change_500_10000ms',
    'hawkes_count_imbalance_10000ms',
)

PEPE_8S_CATBOOST_PARAMS = dict(
    iterations=750,
    learning_rate=0.015489682048973996,
    depth=5,
    grow_policy='Depthwise',
    min_data_in_leaf=1263,
    l2_leaf_reg=2.39166565772096,
    loss_function='RMSE',
    random_seed=42,
    thread_count=4,
    use_best_model=False,
    verbose=False,
    allow_writing_files=False,
    random_strength=2.0561342969680227,
    rsm=0.6526198234141619,
)

PEPE_8S_KALMAN_PARAMS = {'q': 0.001, 'r': 1.0, 'initial_variance': 1.0, 'step_ms': 500.0}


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
        "y_500ms": {
            **default_config("BTCUSDT_PERP"),
            "features": BTC_500MS_FEATURES,
            "catboost_params": BTC_500MS_CATBOOST_PARAMS.copy(),
            "kalman_params": BTC_500MS_KALMAN_PARAMS.copy(),
        },
        "y_2s": {
            **default_config("BTCUSDT_PERP"),
            "features": BTC_2S_FEATURES,
            "catboost_params": BTC_2S_CATBOOST_PARAMS.copy(),
            "kalman_params": BTC_2S_KALMAN_PARAMS.copy(),
        },
        "y_8s": {
            **default_config("BTCUSDT_PERP"),
            "features": BTC_8S_FEATURES,
            "catboost_params": BTC_8S_CATBOOST_PARAMS.copy(),
            "kalman_params": BTC_8S_KALMAN_PARAMS.copy(),
        },
    },
    "ETHUSDT_PERP": {
        "y_500ms": {
            **default_config("ETHUSDT_PERP"),
            "features": ETH_500MS_FEATURES,
            "catboost_params": ETH_500MS_CATBOOST_PARAMS.copy(),
            "kalman_params": ETH_500MS_KALMAN_PARAMS.copy(),
        },
        "y_2s": {
            **default_config("ETHUSDT_PERP"),
            "features": ETH_2S_FEATURES,
            "catboost_params": ETH_2S_CATBOOST_PARAMS.copy(),
            "kalman_params": ETH_2S_KALMAN_PARAMS.copy(),
        },
        "y_8s": {
            **default_config("ETHUSDT_PERP"),
            "features": ETH_8S_FEATURES,
            "catboost_params": ETH_8S_CATBOOST_PARAMS.copy(),
            "kalman_params": ETH_8S_KALMAN_PARAMS.copy(),
        },
    },
    "SOLUSDT_PERP": {
        "y_500ms": {
            **default_config("SOLUSDT_PERP"),
            "features": SOL_500MS_FEATURES,
            "catboost_params": SOL_500MS_CATBOOST_PARAMS.copy(),
            "kalman_params": SOL_500MS_KALMAN_PARAMS.copy(),
        },
        "y_2s": {
            **default_config("SOLUSDT_PERP"),
            "features": SOL_2S_FEATURES,
            "catboost_params": SOL_2S_CATBOOST_PARAMS.copy(),
            "kalman_params": SOL_2S_KALMAN_PARAMS.copy(),
        },
        "y_8s": {
            **default_config("SOLUSDT_PERP"),
            "features": SOL_8S_FEATURES,
            "catboost_params": SOL_8S_CATBOOST_PARAMS.copy(),
            "kalman_params": SOL_8S_KALMAN_PARAMS.copy(),
        },
    },
    "1000PEPEUSDT_PERP": {
        "y_500ms": {
            **default_config("1000PEPEUSDT_PERP"),
            "features": PEPE_500MS_FEATURES,
            "catboost_params": PEPE_500MS_CATBOOST_PARAMS.copy(),
            "kalman_params": PEPE_500MS_KALMAN_PARAMS.copy(),
        },
        "y_2s": {
            **default_config("1000PEPEUSDT_PERP"),
            "features": PEPE_2S_FEATURES,
            "catboost_params": PEPE_2S_CATBOOST_PARAMS.copy(),
            "kalman_params": PEPE_2S_KALMAN_PARAMS.copy(),
        },
        "y_8s": {
            **default_config("1000PEPEUSDT_PERP"),
            "features": PEPE_8S_FEATURES,
            "catboost_params": PEPE_8S_CATBOOST_PARAMS.copy(),
            "kalman_params": PEPE_8S_KALMAN_PARAMS.copy(),
        },
    },
}


def model_config_for(instrument, horizon="y_500ms"):
    """Return an independent snapshot, suitable for training and later scoring."""
    if instrument not in MODEL_CONFIGS:
        raise ValueError(f"Unknown target instrument: {instrument}")
    if horizon not in MODEL_CONFIGS[instrument]:
        raise ValueError(f"Unknown target horizon: {horizon}")
    return deepcopy(MODEL_CONFIGS[instrument][horizon])
