"""Causal exponential-kernel trade excitation from completed 100 ms bars.

These are fixed Hawkes kernel states, not fitted point-process intensities:
individual execution timestamps are unavailable. No targets enter this module.
"""
from pathlib import Path

import numpy as np
import polars as pl
from scipy.signal import lfilter

from common import TARGET_INSTRUMENTS

from multitable_features import _read_tail, _start, _ratio
from regime_features import _validate_timestamps

TAUS_MS = (100, 500, 2000, 10000)
WARMUP_MS = 120_000  # Twelve longest-kernel decay constants.
CROSS_MARKETS = tuple(TARGET_INSTRUMENTS)
GROUPS = {
    'btc_count': [name for tau in TAUS_MS for name in
                  (f'hawkes_count_imbalance_{tau}ms', f'hawkes_log_trade_rate_{tau}ms')],
    'btc_volume': [name for tau in TAUS_MS for name in
                   (f'hawkes_volume_imbalance_{tau}ms', f'hawkes_log_volume_rate_{tau}ms')],
    'btc_burst': [f'hawkes_{kind}_{fast}_{slow}ms'
                  for fast, slow in [(100, 2000), (500, 10000)]
                  for kind in ['count_burst', 'direction_change', 'signed_burst']],
    'cross_count': [f'hawkes_{kind}_{tau}ms_{market}' for market in CROSS_MARKETS
                    for tau in (500, 2000) for kind in ['count_imbalance', 'log_trade_rate']],
}
HAWKES_FEATURE_METADATA = {
    name: (next((market for market in CROSS_MARKETS if name.endswith(market)), 'BTCUSDT_PERP')+' trades', group)
    for group, names in GROUPS.items() for name in names
}


def excitation(ts, marks, grid, tau_ms, start_ms):
    """Sum marks * exp(-(t-s)/tau) / tau_seconds for all bar ends s <= t.

    Missing bars are zero. Dense 100ms recurrence avoids Python event loops;
    the result decays continuously to arbitrary millisecond query timestamps.
    The finite history starts at start_ms; no later observations affect a prefix.
    """
    ts = np.asarray(ts, dtype=np.int64)
    marks = np.asarray(marks, dtype=float)
    grid = np.asarray(grid, dtype=np.int64)
    if tau_ms <= 0 or start_ms % 100:
        raise ValueError('Need positive tau and a 100ms-aligned history start')
    if len(ts) != len(marks) or (len(ts)>1 and np.any(np.diff(ts)<=0)) or np.any(ts % 100):
        raise ValueError('Trade bar ends must be unique, increasing and 100ms-aligned')
    if not np.isfinite(marks).all() or np.any(marks<0):
        raise ValueError('Excitation marks must be finite and nonnegative')
    if not len(grid):
        return np.empty(0)
    if np.any(grid<start_ms) or (len(grid)>1 and np.any(np.diff(grid)<=0)):
        raise ValueError('Query timestamps must increase and follow history start')
    last = int(grid[-1]//100*100)
    impulses = np.zeros((last-start_ms)//100+1)
    valid = (ts>=start_ms)&(ts<=last)
    impulses[(ts[valid]-start_ms)//100] = marks[valid]
    state = lfilter([1000./tau_ms], [1., -np.exp(-100./tau_ms)], impulses)
    index = (grid-start_ms)//100
    age = grid-(start_ms+index*100)
    return state[index]*np.exp(-age/tau_ms)


def _states(root, market, day, grid, taus, volume=False):
    columns = ['ts', 'buy_n', 'sell_n']+(['buy_qty', 'sell_qty'] if volume else [])
    # A missing current file is unavailable data, not an observed no-trade day.
    if not (Path(root)/'trades'/market/f'{day}.parquet').is_file():
        return None
    frame = _read_tail(root, 'trades', market, day, columns, WARMUP_MS)
    _validate_timestamps(frame)
    ts = frame['ts'].to_numpy()
    start = _start(day)-WARMUP_MS
    results = {}
    kinds = [('count', 'buy_n', 'sell_n')]+([('volume', 'buy_qty', 'sell_qty')] if volume else [])
    for kind, buy_name, sell_name in kinds:
        buy, sell = (frame[name].to_numpy().astype(float) for name in [buy_name, sell_name])
        good = np.isfinite(buy)&np.isfinite(sell)&(buy>=0)&(sell>=0)
        # Invalid bars mark the following finite-history window unavailable.
        bad_ts = ts[~good]
        invalid = (np.searchsorted(bad_ts, grid, side='right')
                   -np.searchsorted(bad_ts, grid-WARMUP_MS, side='left'))>0
        for tau in taus:
            b = excitation(ts, np.where(good,buy,0.), grid, tau, start)
            s = excitation(ts, np.where(good,sell,0.), grid, tau, start)
            imbalance = _ratio(b-s,b+s)
            rate = np.log1p(b+s)
            imbalance[invalid] = np.nan
            rate[invalid] = np.nan
            results[kind, tau] = (imbalance, rate)
    return results


def load_hawkes_features(root, instrument, day, book, selected, coverage_records=None):
    """Kernel states on the target's book grid; unsuffixed names use its trades.

    The legacy btc_* group names are retained for notebook compatibility.
    Explicit market suffixes always read the named market's trades.
    """
    selected = list(selected)
    if len(set(selected)) != len(selected) or any(n not in HAWKES_FEATURE_METADATA for n in selected):
        raise ValueError('Select unique known Hawkes features')
    if instrument not in TARGET_INSTRUMENTS:
        raise ValueError(f'Unknown target instrument: {instrument}')
    book = book.sort('ts')
    _validate_timestamps(book)
    grid = book['ts'].to_numpy()
    output = pl.DataFrame({'ts':book['ts']})
    if not len(grid):
        return output.with_columns([pl.Series(n,[],dtype=pl.Float64) for n in selected])
    if np.any((grid<_start(day))|(grid>=_start(day)+86_400_000)):
        raise ValueError('Book timestamps must belong to the requested UTC day')
    active = {g for g,names in GROUPS.items() if set(selected)&set(names)}
    values = {}
    if active & {'btc_count','btc_volume','btc_burst'}:
        states = _states(root, instrument, day, grid, TAUS_MS, 'btc_volume' in active)
        if states is not None:
            for (kind,tau),(imbalance,rate) in states.items():
                values[f'hawkes_{kind}_imbalance_{tau}ms'] = imbalance
                values[f'hawkes_log_{"trade" if kind=="count" else "volume"}_rate_{tau}ms'] = rate
            for fast, slow in [(100,2000),(500,10000)]:
                fast_imb, fast_rate = states['count',fast]
                slow_imb, slow_rate = states['count',slow]
                burst = fast_rate-slow_rate
                values[f'hawkes_count_burst_{fast}_{slow}ms'] = burst
                values[f'hawkes_direction_change_{fast}_{slow}ms'] = fast_imb-slow_imb
                values[f'hawkes_signed_burst_{fast}_{slow}ms'] = fast_imb*burst
    for market in CROSS_MARKETS:
        if not any(name.endswith(market) for name in selected):
            continue
        states = _states(root, market, day, grid, (500,2000))
        if states is None:
            continue
        for (_,tau),(imbalance,rate) in states.items():
            values[f'hawkes_count_imbalance_{tau}ms_{market}'] = imbalance
            values[f'hawkes_log_trade_rate_{tau}ms_{market}'] = rate
    for name in selected:
        value = values.get(name, np.full(len(grid),np.nan))
        if coverage_records is not None:
            coverage_records.append(dict(date=day,feature=name,rows=len(grid),
                                         missing_rows=int((~np.isfinite(value)).sum())))
        output = output.with_columns(pl.Series(name,np.where(np.isfinite(value),value,0.)))
    return output
