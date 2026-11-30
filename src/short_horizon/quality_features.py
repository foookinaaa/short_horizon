"""Small, selectable research blocks inspired by the reference decks.

No targets, fitted preprocessing, or whole-day statistics are read here.
Missing-value indicators accompany neutral zero fallbacks. All exponential
states start at a fixed clock boundary in the preceding day, so truncation
does not change their initialization.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from scipy.signal import lfilter

from common import TARGET_INSTRUMENTS
from multitable_features import (BASIC, _lookup, _prices, _quantities, _ratio,
                                _read_tail, _returns, _start, _window_sum)
from regime_features import _validate_timestamps

LEADERS = {
    'BTCUSDT_PERP': ('BTCUSD1_SPOT', 'ETHUSD1_SPOT'),
    'ETHUSDT_PERP': ('ETHUSD1_SPOT', 'BTCUSD1_SPOT'),
    'SOLUSDT_PERP': ('ETHUSD1_SPOT', 'SOLUSDT_SPOT', 'SOLUSDC_SPOT'),
    '1000PEPEUSDT_PERP': ('1000PEPEUSDC_PERP', 'ETHUSD1_SPOT'),
}


def feature_groups(instrument):
    peers = [m for m in TARGET_INSTRUMENTS if m != instrument]
    return {
        'fast_cross': tuple(f'q2_{kind}_{m}' for m in (*peers, *LEADERS[instrument])
                            for kind in ('return_100ms', 'return_200ms', 'return_300ms',
                                         'imbalance_step_100ms', 'ofi_100ms',
                                         'refresh_asymmetry_300ms', 'quote_age_ms', 'missing')),
        'timing': ('q2_quote_age_ms', 'q2_move_age_ms', 'q2_last_move_sign',
                   'q2_move_run', 'q2_trade_age_ms', 'q2_quote_inactive_2s',
                   'q2_trade_inactive_2s', 'q2_trade_missing', 'q2_spread_ticks'),
        'basis': tuple(f'q2_basis_residual_{seconds}s' for seconds in (5, 15, 60))
                 + ('q2_basis_missing',),
        'move_probability': tuple(f'q2_{kind}_{seconds}s' for seconds in (.5, 2, 10, 60)
                                  for kind in ('move_rate', 'move_direction', 'move_probability',
                                               'imbalance_x_probability')),
        'slow_flow': tuple(f'q2_{kind}_{seconds}s' for seconds in (10, 60, 300, 3600)
                           for kind in ('flow', 'ofi')),
        'fill_cost': ('q2_fill_cost_small', 'q2_fill_cost_large', 'q2_fill_incomplete'),
        'autocov': ('q2_signed_autocov_50', 'q2_signed_autocov_500', 'q2_ar1_forecast'),
        'adaptive': ('q2_adaptive_500ms', 'q2_adaptive_2s', 'q2_adaptive_8s'),
    }


def ew_sum(x, half_life_ms, step_ms):
    """Unnormalized exponentially weighted sum on a regular clock grid."""
    return lfilter([1.], [1., -np.exp(-np.log(2)*step_ms/half_life_ms)], x)


def ew_mean(x, half_life_ms, step_ms):
    finite = np.isfinite(x)
    return _ratio(ew_sum(np.where(finite, x, 0.), half_life_ms, step_ms),
                  ew_sum(finite.astype(float), half_life_ms, step_ms))


def quote_path(root, market, day, end_ms, warmup_ms=120_000):
    """Dense 100ms states; quote age measures changes, not collector health."""
    start = _start(day)-warmup_ms
    grid = np.arange(start, end_ms+1, 100, dtype=np.int64)
    frames = [_read_tail(root, t, market, day, BASIC, warmup_ms) for t in ('book', 'bbo')]
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    frame = pl.concat([f.cast({c: pl.Int64 if c == 'ts' else pl.Float64 for c in BASIC})
                       for f in frames]).sort('ts')
    _validate_timestamps(frame)
    ts = frame['ts'].to_numpy()
    values = {c: _lookup(ts, frame[c].to_numpy(), grid, backward=True) for c in BASIC[1:]}
    dense = pl.DataFrame({'ts': grid, **values})
    mid, bp, ap = _prices(dense)
    imb, total, bq, aq = _quantities(dense)
    valid = np.isfinite(mid) & np.isfinite(total)
    pair = valid[1:] & valid[:-1]
    flow = np.zeros(len(grid))
    flow[1:] = np.where(pair,
        (bp[1:] >= bp[:-1])*bq[1:] - (bp[1:] <= bp[:-1])*bq[:-1]
        - (ap[1:] <= ap[:-1])*aq[1:] + (ap[1:] >= ap[:-1])*aq[:-1], 0.)
    bid_refresh = np.r_[False, pair & ((bp[1:] != bp[:-1]) | (bq[1:] != bq[:-1]))]
    ask_refresh = np.r_[False, pair & ((ap[1:] != ap[:-1]) | (aq[1:] != aq[:-1]))]
    changes = bid_refresh | ask_refresh
    # The first valid quote establishes a known state, even if no change follows.
    first = valid & ~np.r_[False, valid[:-1]]
    last_quote = np.maximum.accumulate(np.where(changes | first, grid, start))
    move = np.r_[0., np.where(pair, np.sign(mid[1:]-mid[:-1]), 0.)]
    last_move = np.maximum.accumulate(np.where(move != 0, grid, start))
    indices = np.maximum.accumulate(np.where(move != 0, np.arange(len(grid)), 0))
    sign = move[indices]
    # Run is over observed nonzero moves, not repeated snapshots.
    events = np.flatnonzero(move)
    run = np.zeros(len(grid))
    if len(events):
        signs = move[events]
        boundaries = np.maximum.accumulate(np.where(np.r_[True, signs[1:] != signs[:-1]],
                                                    np.arange(len(events)), 0))
        lengths = np.arange(len(events))-boundaries+1
        run[events] = lengths
        run = run[indices]
    return dict(ts=grid, mid=mid, imbalance=imb, total=total, ofi=flow,
                refresh=bid_refresh.astype(float)-ask_refresh.astype(float),
                quote_age=grid-last_quote, move_age=grid-last_move, move=move,
                move_sign=sign, move_run=run, valid=valid)


def _sample(path, key, grid):
    return _lookup(path['ts'], path[key], grid)


@lru_cache(maxsize=8)
def _edges(path, modified_ns):
    # The version argument prevents stale metadata after a file replacement.
    frame = pl.read_parquet(path)
    return {(r['instrument'], r['date']): np.array(r['bucket_edges_bps'].split(','), float)
            for r in frame.iter_rows(named=True)}


def fill_cost(book, edges, notional):
    """Conservative bucket-upper-edge cost, in bps; no fictitious L2 prices."""
    costs, complete = [], []
    for side in ('bid', 'ask'):
        volume = book.select([f'{side}_v{i:02d}' for i in range(1, 12)]).to_numpy()
        good = np.isfinite(volume).all(axis=1) & (volume >= 0).all(axis=1)
        before = np.cumsum(np.nan_to_num(volume), axis=1)-np.nan_to_num(volume)
        take = np.minimum(np.maximum(notional-before, 0.), np.maximum(volume, 0.))
        done = good & (np.sum(volume, axis=1) >= notional)
        costs.append(np.where(done, np.sum(take*edges, axis=1)/notional, np.nan))
        complete.append(done)
    # Both sides are positive distances from mid. Difference is in bps.
    return costs[1]-costs[0], ~(complete[0] & complete[1])


def build_quality_features(root, instrument, day, book, selected, horizon_ms=500):
    groups = feature_groups(instrument)
    allowed = {n for names in groups.values() for n in names}
    if len(set(selected)) != len(selected) or not set(selected) <= allowed:
        raise ValueError('Select unique known quality features')
    book = book.sort('ts')
    _validate_timestamps(book)
    grid = book['ts'].to_numpy()
    if not len(grid):
        return pl.DataFrame(schema={'ts': pl.Int64, **{n: pl.Float64 for n in selected}})
    if np.any((grid < _start(day)) | (grid >= _start(day)+86_400_000)):
        raise ValueError('Book must belong to the requested UTC day')
    active = {g for g, names in groups.items() if set(names) & set(selected)}
    values = {}
    own = None
    if active & {'timing', 'move_probability', 'slow_flow', 'autocov', 'adaptive'}:
        # Feature values must not change when an unrelated block is selected.
        own = quote_path(root, instrument, day, int(grid[-1]), 120_000)
    if 'fast_cross' in active:
        for market in (*[m for m in TARGET_INSTRUMENTS if m != instrument], *LEADERS[instrument]):
            suffix = '_'+market
            if not any(n.endswith(suffix) for n in selected):
                continue
            path = quote_path(root, market, day, int(grid[-1]))
            if path is None:
                values[f'q2_missing_{market}'] = np.ones(len(grid))
                continue
            for lag in (100, 200, 300):
                values[f'q2_return_{lag}ms_{market}'] = _returns(
                    _sample(path, 'mid', grid), _sample(path, 'mid', grid-lag))
            values[f'q2_imbalance_step_100ms_{market}'] = (
                _sample(path, 'imbalance', grid)-_sample(path, 'imbalance', grid-100))
            values[f'q2_ofi_100ms_{market}'] = _ratio(
                _sample(path, 'ofi', grid), _sample(path, 'total', grid))
            values[f'q2_refresh_asymmetry_300ms_{market}'] = _window_sum(
                path['ts'], path['refresh'], grid, 300)/3
            values[f'q2_quote_age_ms_{market}'] = _sample(path, 'quote_age', grid)
            values[f'q2_missing_{market}'] = 1-_sample(path, 'valid', grid)
    if own is not None:
        if 'adaptive' in active:
            from adaptive_linear import adaptive_predictions
            clock = own['ts'][own['ts'] % 500 == 0]
            clock = clock[_sample(own, 'valid', clock).astype(bool)]
            imb = _sample(own, 'imbalance', clock)
            returns = _returns(_sample(own, 'mid', clock), _sample(own, 'mid', clock-500))
            design = np.nan_to_num(np.column_stack((np.ones(len(clock)), imb, imb**3,
                                                   np.clip(returns, -20, 20))), nan=0.)
            for label, horizon in [('500ms', 500), ('2s', 2000), ('8s', 8000)]:
                prediction = adaptive_predictions(clock, design, own['ts'], own['mid'], horizon)
                values[f'q2_adaptive_{label}'] = _lookup(clock, prediction, grid)
        if 'timing' in active:
            for key in ('quote_age', 'move_age', 'move_run'):
                values['q2_'+key+('_ms' if key.endswith('age') else '')] = _sample(own, key, grid)
            values['q2_last_move_sign'] = _sample(own, 'move_sign', grid)
            values['q2_quote_inactive_2s'] = (values['q2_quote_age_ms'] > 2000).astype(float)
            meta = Path(root)/'meta/daily.parquet'
            if meta.exists():
                ticks = pl.read_parquet(meta).filter((pl.col('instrument') == instrument)
                                                    & (pl.col('date') == day))['tick_size']
                if len(ticks) == 1 and ticks[0] > 0:
                    values['q2_spread_ticks'] = (book['ask_px']-book['bid_px']).to_numpy()/ticks[0]
        if 'move_probability' in active:
            for seconds in (.5, 2, 10, 60):
                decay = np.exp(-np.log(2)*100/(seconds*1000))
                # Per-second event rate using half-life, rather than e-fold time.
                up = ew_sum((own['move'] > 0).astype(float), seconds*1000, 100)*(1-decay)*10
                down = ew_sum((own['move'] < 0).astype(float), seconds*1000, 100)*(1-decay)*10
                rate = _lookup(own['ts'], up+down, grid)
                probability = -np.expm1(-rate*horizon_ms/1000)
                values[f'q2_move_rate_{seconds}s'] = rate
                values[f'q2_move_direction_{seconds}s'] = _lookup(own['ts'], _ratio(up-down, up+down), grid)
                values[f'q2_move_probability_{seconds}s'] = probability
                values[f'q2_imbalance_x_probability_{seconds}s'] = _sample(own, 'imbalance', grid)*probability
        if 'slow_flow' in active:
            long_path = quote_path(root, instrument, day, int(grid[-1]), 43_200_000)
            for seconds in (10, 60, 300, 3600):
                weighted = ew_sum(long_path['ofi'], seconds*1000, 100)
                depth = ew_mean(long_path['total'], seconds*1000, 100)
                values[f'q2_ofi_{seconds}s'] = _lookup(long_path['ts'], _ratio(weighted, depth), grid)
        if 'autocov' in active:
            events = np.flatnonzero(own['move'])
            if len(events):
                delta = np.diff(own['mid'], prepend=own['mid'][0])[events]
                delta = delta/own['mid'][events]*10_000
                previous = np.r_[0., delta[:-1]]
                for count in (50, 500):
                    covariance = (ew_mean(delta*previous, count, 1)
                                  - ew_mean(delta, count, 1)*ew_mean(previous, count, 1))
                    variance = np.maximum(ew_mean(previous**2, count, 1)
                                          - ew_mean(previous, count, 1)**2, 0.)
                    event_grid = own['ts'][events]
                    values[f'q2_signed_autocov_{count}'] = _lookup(
                        event_grid, covariance*np.sign(delta), grid, backward=True)
                    last_cov, last_var = covariance, variance
                values['q2_ar1_forecast'] = _lookup(event_grid,
                    np.clip(_ratio(last_cov, last_var), -1, 1)*delta, grid, backward=True)
    if active & {'timing', 'slow_flow'}:
        # Timing uses the same history irrespective of slow-flow selection.
        warmup = 43_200_000
        trades = _read_tail(root, 'trades', instrument, day, ['ts', 'buy_qty', 'sell_qty'], warmup)
        current_exists = (Path(root)/'trades'/instrument/f'{day}.parquet').is_file()
        values['q2_trade_missing'] = np.full(len(grid), float(not current_exists))
        if trades is not None and current_exists:
            _validate_timestamps(trades)
            ts = trades['ts'].to_numpy()
            buy, sell = (trades[c].to_numpy().astype(float) for c in ('buy_qty', 'sell_qty'))
            good = np.isfinite(buy) & np.isfinite(sell) & (buy >= 0) & (sell >= 0)
            event = good & (buy+sell > 0)
            age = grid-_lookup(ts[event], ts[event], grid, backward=True)
            values['q2_trade_age_ms'] = age
            values['q2_trade_inactive_2s'] = np.where(np.isfinite(age), age > 2000, 1.).astype(float)
            if 'slow_flow' in active:
                clock = np.arange(_start(day)-warmup, grid[-1]+1, 500, dtype=np.int64)
                b, s = (_window_sum(ts, np.where(good, v, 0.), clock, 500) for v in (buy, sell))
                for seconds in (10, 60, 300, 3600):
                    values[f'q2_flow_{seconds}s'] = _lookup(clock, _ratio(
                        ew_sum(b-s, seconds*1000, 500), ew_sum(b+s, seconds*1000, 500)), grid)
        else:
            values['q2_trade_inactive_2s'] = np.ones(len(grid))
    if 'basis' in active:
        venue = {'BTCUSDT_PERP': 'BTCUSDC_SPOT', 'ETHUSDT_PERP': 'ETHUSDC_SPOT',
                 'SOLUSDT_PERP': 'SOLUSDC_SPOT', '1000PEPEUSDT_PERP': '1000PEPEUSDC_PERP'}[instrument]
        warmup = 720_000
        spot = _read_tail(root, 'book', venue, day, BASIC, warmup)
        perp = _read_tail(root, 'book', instrument, day, BASIC, warmup)
        stable = _read_tail(root, 'stable', None, day,
                            ['ts', 'pair', 'bid_px', 'ask_px', 'stale_ms'], warmup)
        if spot is not None and perp is not None and stable is not None:
            clock = np.arange(_start(day)-warmup, grid[-1]+1, 500, dtype=np.int64)
            stable = stable.filter(pl.col('pair') == 'USDCUSDT')
            for f in (spot, perp, stable):
                _validate_timestamps(f)
            rate = _prices(stable)[0]
            stale = stable['stale_ms'].to_numpy()
            rate = np.where((stale >= 0) & (stale <= 5000) & (np.abs(rate-1) <= .005), rate, np.nan)
            rate = _lookup(stable['ts'].to_numpy(), rate, clock, backward=True, tolerance=1500)
            gap = _returns(_lookup(spot['ts'].to_numpy(), _prices(spot)[0], clock)*rate,
                           _lookup(perp['ts'].to_numpy(), _prices(perp)[0], clock))
            values['q2_basis_missing'] = (~np.isfinite(_lookup(clock, gap, grid))).astype(float)
            for seconds in (5, 15, 60):
                values[f'q2_basis_residual_{seconds}s'] = _lookup(clock,
                    gap-ew_mean(gap, seconds*1000, 500), grid)
        else:
            values['q2_basis_missing'] = np.ones(len(grid))
    if 'fill_cost' in active:
        values['q2_fill_incomplete'] = np.ones(len(grid))
        meta = Path(root)/'meta/daily.parquet'
        if meta.exists():
            edges = _edges(str(meta.resolve()), meta.stat().st_mtime_ns).get((instrument, day))
            if edges is not None:
                sizes = (100_000, 500_000) if instrument.startswith(('BTC', 'ETH')) else (20_000, 100_000)
                incomplete = np.zeros(len(grid), bool)
                for label, amount in zip(('small', 'large'), sizes):
                    values[f'q2_fill_cost_{label}'], bad = fill_cost(book, edges, amount)
                    incomplete |= bad
                values['q2_fill_incomplete'] = incomplete.astype(float)
    return pl.DataFrame({'ts': grid, **{n: np.nan_to_num(values.get(n, np.zeros(len(grid))),
                                                       nan=0., posinf=0., neginf=0.) for n in selected}})
