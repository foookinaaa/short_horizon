"""Causal peer order flow and liquidity candidates; never reads targets."""
from pathlib import Path

import numpy as np
import polars as pl

from common import TARGET_INSTRUMENTS
from multitable_features import (_lookup, _quantities, _ratio,
                                _read_tail, _returns, _start, _window_sum)
from quality_features import quote_path, ew_mean
from regime_features import _validate_timestamps


def names_for(instrument):
    peers = [p for p in TARGET_INSTRUMENTS if p != instrument]
    return tuple(f'q3_{kind}_{peer}' for peer in peers for kind in (
        'ofi_500ms', 'ofi_2s', 'depth_imbalance_1', 'depth_change_500ms',
        'taker_flow_500ms', 'taker_flow_2s', 'return_2s', 'trade_inactive_2s', 'missing')) + (
        'q3_peer_ofi_mean_500ms', 'q3_peer_ofi_strength_500ms', 'q3_peer_ofi_agreement_500ms',
        'q3_log_thin_notional', 'q3_log_total_notional', 'q3_thin_deviation_60s',
        'q3_executed_vs_queue_500ms')


def _trades(root, market, day, grid):
    columns = ['ts', 'buy_qty', 'sell_qty']
    path = Path(root)/'trades'/market/f'{day}.parquet'
    if not path.exists():
        return None
    frame = _read_tail(root, 'trades', market, day, columns, 120_000)
    if frame is None:
        return None
    _validate_timestamps(frame)
    ts = frame['ts'].to_numpy()
    buy, sell = (frame[c].to_numpy().astype(float) for c in columns[1:])
    good = np.isfinite(buy) & np.isfinite(sell) & (buy >= 0) & (sell >= 0)
    result = {}
    for window, label in ((500, '500ms'), (2000, '2s')):
        b, s = (_window_sum(ts, np.where(good, v, 0.), grid, window) for v in (buy, sell))
        bad = _window_sum(ts, (~good).astype(float), grid, window) > 0
        result[label] = np.where(bad, np.nan, _ratio(b-s, b+s))
        result['buy_'+label], result['sell_'+label] = b, s
    active = good & (buy+sell > 0)
    age = grid-_lookup(ts[active], ts[active], grid, backward=True)
    result['inactive'] = np.where(np.isfinite(age), age > 2000, 1.).astype(float)
    return result


def build_peer_pressure(root, instrument, day, book, selected=None):
    """Window endpoints are right-closed; sizes/flows share base-asset units."""
    names = names_for(instrument)
    selected = names if selected is None else tuple(selected)
    if len(set(selected)) != len(selected) or not set(selected) <= set(names):
        raise ValueError('Select unique known peer-pressure features')
    book = book.sort('ts')
    _validate_timestamps(book)
    grid = book['ts'].to_numpy()
    if not len(grid):
        return pl.DataFrame(schema={'ts': pl.Int64, **{n: pl.Float64 for n in selected}})
    if np.any((grid < _start(day)) | (grid >= _start(day)+86_400_000)):
        raise ValueError('Book timestamps must belong to the requested day')
    output, consensus, available = {}, [], []
    for peer in TARGET_INSTRUMENTS:
        if peer == instrument:
            continue
        path = quote_path(root, peer, day, int(grid[-1]))
        valid = np.zeros(len(grid), bool)
        ofi500 = np.zeros(len(grid))
        if path is not None:
            ts = path['ts']
            valid = _lookup(ts, path['valid'], grid) > 0
            for window, label in ((500, '500ms'), (2000, '2s')):
                depth = _ratio(_window_sum(ts, np.where(path['valid'], path['total'], 0.), grid, window),
                               _window_sum(ts, path['valid'].astype(float), grid, window))
                flow = _ratio(_window_sum(ts, path['ofi'], grid, window), depth)
                output[f'q3_ofi_{label}_{peer}'] = flow
                if window == 500:
                    ofi500 = np.clip(np.nan_to_num(flow), -5., 5.)
            output[f'q3_return_2s_{peer}'] = _returns(
                _lookup(ts, path['mid'], grid), _lookup(ts, path['mid'], grid-2000))
        near = _read_tail(root, 'book', peer, day, ['ts', 'bid_v01', 'ask_v01'], 500)
        if near is not None:
            _validate_timestamps(near)
            ts = near['ts'].to_numpy()
            bid, ask = (near[c].to_numpy().astype(float) for c in ('bid_v01', 'ask_v01'))
            good = np.isfinite(bid) & np.isfinite(ask) & (bid >= 0) & (ask >= 0)
            imbalance = np.where(good, _ratio(bid-ask, bid+ask), np.nan)
            current = _lookup(ts, imbalance, grid)
            previous = _lookup(ts, imbalance, grid-500)
            output[f'q3_depth_imbalance_1_{peer}'] = current
            output[f'q3_depth_change_500ms_{peer}'] = current-previous
            valid &= np.isfinite(current) & np.isfinite(previous)
        else:
            valid[:] = False
        trades = _trades(root, peer, day, grid)
        if trades is not None:
            for label in ('500ms', '2s'):
                output[f'q3_taker_flow_{label}_{peer}'] = trades[label]
            output[f'q3_trade_inactive_2s_{peer}'] = trades['inactive']
        else:
            output[f'q3_trade_inactive_2s_{peer}'] = np.ones(len(grid))
            valid[:] = False
        output[f'q3_missing_{peer}'] = (~valid).astype(float)
        consensus.append(np.where(valid, ofi500, 0.))
        available.append(valid.astype(float))
    count = np.sum(available, axis=0)
    mean = _ratio(np.sum(consensus, axis=0), count)
    output['q3_peer_ofi_mean_500ms'] = mean
    output['q3_peer_ofi_strength_500ms'] = np.abs(mean)
    output['q3_peer_ofi_agreement_500ms'] = _ratio(np.sum(np.sign(consensus), axis=0), count)
    own = quote_path(root, instrument, day, int(grid[-1]), 720_000)
    if own is not None:
        ts = own['ts']
        total = own['total']*own['mid']
        thin = .5*total*(1-np.abs(own['imbalance']))
        log_thin = np.log1p(np.maximum(thin, 0.))
        output['q3_log_thin_notional'] = _lookup(ts, log_thin, grid)
        output['q3_log_total_notional'] = _lookup(ts, np.log1p(np.maximum(total, 0.)), grid)
        output['q3_thin_deviation_60s'] = _lookup(ts, log_thin-ew_mean(log_thin, 60_000, 100), grid)
    trades = _trades(root, instrument, day, grid)
    if trades is not None:
        _, _, bid, ask = _quantities(book)
        output['q3_executed_vs_queue_500ms'] = (
            np.arcsinh(_ratio(trades['buy_500ms'], ask))
            - np.arcsinh(_ratio(trades['sell_500ms'], bid)))
    return pl.DataFrame({'ts': grid, **{n: np.nan_to_num(output.get(n, np.zeros(len(grid))),
                                                       nan=0., posinf=0., neginf=0.) for n in selected}})
