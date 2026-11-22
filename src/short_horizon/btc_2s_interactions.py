"""Simple causal interactions: direction scaled by volatility or activity.

No coefficients or normalization statistics are learned. Base inputs are
rounded to CatBoost's float32 precision before products so fresh and cached
experiments produce the same feature values.
"""
import numpy as np
import polars as pl

INTERACTIONS = {
    'imbalance_x_volatility_60s': ('imbalance', 'volatility_60s_bps'),
    'residual_x_volatility_60s': ('imbalance_residual', 'volatility_60s_bps'),
    'depth_1_x_volatility_60s': ('depth_imbalance_1', 'volatility_60s_bps'),
    'microprice_x_volatility_60s': ('microprice_offset_bps', 'volatility_60s_bps'),
    'imbalance_x_activity_60s': ('imbalance', 'mid_change_rate_60s'),
    'residual_x_activity_60s': ('imbalance_residual', 'mid_change_rate_60s'),
    'depth_1_x_activity_60s': ('depth_imbalance_1', 'mid_change_rate_60s'),
    'imbalance_x_trade_rate_10s': ('imbalance', 'hawkes_log_trade_rate_10000ms'),
}


def required_inputs(selected):
    return list(dict.fromkeys(source for name in selected
                               for source in INTERACTIONS.get(name, (name,))))


def select_matrix(matrix, base_names, selected):
    """Select cached base columns or compute the named two-input products."""
    index={name:i for i,name in enumerate(base_names)}
    columns=[]
    for name in selected:
        if name in INTERACTIONS:
            a,b=INTERACTIONS[name]
            value=(matrix[:,index[a]].astype(np.float32).astype(float)
                   *matrix[:,index[b]].astype(np.float32).astype(float)).astype(np.float32)
        else:
            value=matrix[:,index[name]]
        columns.append(value)
    return np.column_stack(columns)


def add_interactions(frame, selected):
    expressions=[]
    for name in selected:
        if name in INTERACTIONS:
            a,b=INTERACTIONS[name]
            expressions.append((pl.col(a).cast(pl.Float32).cast(pl.Float64)
                                 *pl.col(b).cast(pl.Float32).cast(pl.Float64)).cast(pl.Float32).alias(name))
    return frame.with_columns(expressions).select('ts',*selected)
