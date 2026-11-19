"""Causal multi-table features for BTC's v10 notebook (local data only)."""
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from regime_features import _validate_timestamps

DEPTH_FEATURES = ["depth_imbalance_1", "depth_imbalance_4", "depth_imbalance_5", "microprice_offset_bps"]
QUOTE_FEATURES = ["return_100ms_bps", "return_500ms_bps", "sampled_ofi_1s"]
TRADE_FEATURES = ["trade_imbalance_500ms", "trade_imbalance_2s", "log_trade_notional_2s",
                  "trade_pressure_500ms", "trade_vwap_gap_500ms_bps"]
SPOT_FEATURES = ["spot_imbalance_BTCUSDT_SPOT", "spot_return_500ms_bps_BTCUSDT_SPOT",
                 "spot_basis_bps_BTCUSDT_SPOT", "spot_basis_bps_BTCUSDC_SPOT",
                 "spot_basis_bps_BTCFDUSD_SPOT"]
EXTRA_FEATURE_METADATA = {**{f: ("book", "depth / microprice") for f in DEPTH_FEATURES},
                          **{f: ("book + bbo", "100 ms quote dynamics") for f in QUOTE_FEATURES},
                          **{f: ("trades", "executed flow") for f in TRADE_FEATURES},
                          "trade_imbalance_500ms_ETHUSDT_PERP": ("ETH trades", "cross-market executed flow"),
                          **{f: ("spot book + stable", "spot/perpetual context") for f in SPOT_FEATURES},
                          "stable_deviation_bps_USDCUSDT": ("stable", "quote-currency deviation"),
                          "stable_deviation_bps_FDUSDUSDT": ("stable", "quote-currency deviation")}
BASIC = ["ts", "bid_px", "ask_px", "bid_qty", "ask_qty"]


def _start(day):
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp())*1000


def _read_tail(root, table, instrument, day, columns, warmup_ms):
    start = _start(day)
    folder = Path(root)/table if instrument is None else Path(root)/table/instrument
    frames = []
    for date, lower, upper in [(str(dt.date.fromisoformat(day)-dt.timedelta(days=1)), start-warmup_ms, start),
                               (day, start, start+86_400_000)]:
        path = folder/f"{date}.parquet"
        if path.is_file():
            frames.append(pl.read_parquet(path, columns=columns).filter(
                (pl.col("ts") >= lower) & (pl.col("ts") < upper)))
    if not frames:
        return None
    return pl.concat(frames).sort("ts")


def _prices(frame):
    bid, ask = (frame[c].to_numpy().astype(float) for c in ["bid_px", "ask_px"])
    with np.errstate(invalid="ignore", over="ignore"):
        mid = (bid+ask)/2
    good = np.isfinite(bid) & np.isfinite(ask) & np.isfinite(mid) & (bid > 0) & (ask >= bid) & (mid > 0)
    return np.where(good, mid, np.nan), bid, ask


def _quantities(frame):
    bid, ask = (frame[c].to_numpy().astype(float) for c in ["bid_qty", "ask_qty"])
    with np.errstate(invalid="ignore", over="ignore"):
        total = bid+ask
    good = np.isfinite(bid) & np.isfinite(ask) & np.isfinite(total) & (bid >= 0) & (ask >= 0)
    imbalance = np.full(len(bid), np.nan)
    imbalance[good & (total == 0)] = 0.
    np.divide(bid-ask, total, out=imbalance, where=good & (total > 0))
    return imbalance, np.where(good, total, np.nan), bid, ask


def _lookup(ts, values, grid, backward=False, tolerance=None):
    result = np.full(len(grid), np.nan)
    if not len(ts):
        return result
    index = np.searchsorted(ts, grid, side="right" if backward else "left") - (1 if backward else 0)
    ok = (index >= 0) & (index < len(ts))
    clipped = np.clip(index, 0, len(ts)-1)
    if not backward:
        ok &= ts[clipped] == grid
    elif tolerance is not None:
        ok &= grid-ts[clipped] <= tolerance
    result[ok] = values[clipped[ok]]
    return result


def _window_sum(ts, values, grid, window_ms):
    """Sum values with timestamps in (t-window_ms, t], including no-trade zeros."""
    prefix = np.r_[0., np.cumsum(values, dtype=float)]
    return prefix[np.searchsorted(ts, grid, side="right")] - prefix[np.searchsorted(ts, grid-window_ms, side="right")]


def _ratio(numerator, denominator):
    out = np.zeros_like(np.asarray(numerator, dtype=float))
    np.divide(numerator, denominator, out=out, where=np.isfinite(denominator) & (denominator > 0))
    out[~np.isfinite(numerator) | ~np.isfinite(denominator)] = np.nan
    return out


def _returns(current, previous):
    result = np.full(len(current), np.nan)
    good = np.isfinite(current) & np.isfinite(previous) & (current > 0) & (previous > 0)
    result[good] = 10_000*(np.log(current[good])-np.log(previous[good]))
    return result


def depth_features(book, selected_features=None):
    selected = DEPTH_FEATURES if selected_features is None else selected_features
    mid, bid_px, ask_px = _prices(book)
    imbalance, total, _, _ = _quantities(book)
    output = {}
    if 'microprice_offset_bps' in selected:
        output['microprice_offset_bps'] = .5*(ask_px-bid_px)/mid*10_000*imbalance
    for count in [1, 4, 5]:
        if f'depth_imbalance_{count}' not in selected:
            continue
        bid = book.select([f"bid_v{i:02d}" for i in range(1,count+1)]).to_numpy().astype(float)
        ask = book.select([f"ask_v{i:02d}" for i in range(1,count+1)]).to_numpy().astype(float)
        good = np.isfinite(bid).all(axis=1) & np.isfinite(ask).all(axis=1) & (bid >= 0).all(axis=1) & (ask >= 0).all(axis=1)
        value = _ratio(bid.sum(axis=1)-ask.sum(axis=1), bid.sum(axis=1)+ask.sum(axis=1))
        output[f"depth_imbalance_{count}"] = np.where(good, value, np.nan)
    return output


def trade_features(frame, grid, mid=None, depth=None):
    names = TRADE_FEATURES
    if frame is None:
        return {name: np.full(len(grid), np.nan) for name in names}
    _validate_timestamps(frame)
    ts = frame['ts'].to_numpy()
    buy, sell = (frame[c].to_numpy().astype(float) for c in ['buy_qty','sell_qty'])
    good = np.isfinite(buy) & np.isfinite(sell) & (buy >= 0) & (sell >= 0)
    buy, sell = np.where(good,buy,0.), np.where(good,sell,0.)
    b500, s500 = (_window_sum(ts,v,grid,500) for v in [buy,sell])
    b2, s2 = (_window_sum(ts,v,grid,2000) for v in [buy,sell])
    buy_px, sell_px = (frame[c].to_numpy().astype(float) for c in ['buy_vwap','sell_vwap'])
    valid_notional = good & ((buy == 0) | (np.isfinite(buy_px) & (buy_px > 0))) & ((sell == 0) | (np.isfinite(sell_px) & (sell_px > 0)))
    notional = np.where((buy > 0) & valid_notional, buy*np.nan_to_num(buy_px), 0.) + np.where((sell > 0) & valid_notional, sell*np.nan_to_num(sell_px), 0.)
    n500 = _window_sum(ts,notional,grid,500)
    n2 = _window_sum(ts,notional,grid,2000)
    invalid500 = _window_sum(ts,(~valid_notional).astype(float),grid,500) > 0
    invalid2 = _window_sum(ts,(~valid_notional).astype(float),grid,2000) > 0
    invalid_qty500 = _window_sum(ts,(~good).astype(float),grid,500) > 0
    invalid_qty2 = _window_sum(ts,(~good).astype(float),grid,2000) > 0
    output = {'trade_imbalance_500ms': np.where(invalid_qty500,np.nan,_ratio(b500-s500,b500+s500)),
              'trade_imbalance_2s': np.where(invalid_qty2,np.nan,_ratio(b2-s2,b2+s2)),
              'log_trade_notional_2s': np.where(invalid2,np.nan,np.log1p(np.maximum(n2,0.)))}
    if depth is None:
        output['trade_pressure_500ms'] = np.zeros(len(grid))
    else:
        output['trade_pressure_500ms'] = np.where(invalid_qty500,np.nan,_ratio(b500-s500,b500+s500+depth))
    gap = np.zeros(len(grid))
    active = b500+s500 > 0
    if mid is not None:
        gap[active] = _returns(_ratio(n500,b500+s500)[active],mid[active])
    gap[invalid500] = np.nan
    output['trade_vwap_gap_500ms_bps'] = gap
    return output


def quote_features(book, history, bbo, grid):
    frames = [book.select(BASIC).cast({c: pl.Int64 if c == 'ts' else pl.Float64 for c in BASIC})]
    if history is not None and history.height:
        frames.append(history.select(BASIC).cast({c: pl.Int64 if c == 'ts' else pl.Float64 for c in BASIC}))
    if bbo is not None:
        frames.append(bbo.select(BASIC).cast({c: pl.Int64 if c == 'ts' else pl.Float64 for c in BASIC}))
    quotes = pl.concat(frames).sort('ts')
    _validate_timestamps(quotes)
    ts = quotes['ts'].to_numpy()
    mid,bid_px,ask_px = _prices(quotes)
    imb,total,bid,ask = _quantities(quotes)
    current = _lookup(ts,mid,grid,backward=True)
    output = {f'return_{lag}ms_bps': _returns(current,_lookup(ts,mid,grid-lag,backward=True)) for lag in [100,500]}
    good = np.isfinite(mid) & np.isfinite(total)
    valid = good[1:] & good[:-1]
    flow = np.zeros(len(ts))
    flow[1:] = np.where(valid,
        (bid_px[1:] >= bid_px[:-1])*bid[1:] - (bid_px[1:] <= bid_px[:-1])*bid[:-1]
        - (ask_px[1:] <= ask_px[:-1])*ask[1:] + (ask_px[1:] >= ask_px[:-1])*ask[:-1],0.)
    numerator = _window_sum(ts,flow,grid,1000)
    denominator = _ratio(_window_sum(ts,np.where(good,total,0.),grid,1000),
                         _window_sum(ts,good.astype(float),grid,1000))
    output['sampled_ofi_1s'] = _ratio(numerator,denominator)
    return output


def load_extra_features(root, instrument, day, book, selected_features, history=None, coverage_records=None,
                        required_warmup_ms=0):
    """Build only selected source groups; return finite features on the BTC grid.

    Previous-day tails warm windows. Spot rows match exact timestamps; stable
    rates use backward matching with <=1500 ms sample age and <=5000 ms quote
    staleness, and deviations beyond 50 bps invalidate converted spot features.
    Missingness stays in diagnostics, never extra model flags.
    """
    selected = list(selected_features)
    if any(name not in EXTRA_FEATURE_METADATA for name in selected):
        raise ValueError('Unknown extra feature')
    book = book.sort('ts'); _validate_timestamps(book)
    grid = book['ts'].to_numpy(); output = {}
    mid,_,_ = _prices(book)
    _,depth,_,_ = _quantities(book)
    if any(name in DEPTH_FEATURES for name in selected):
        output.update(depth_features(book, selected))
    if any(name in QUOTE_FEATURES for name in selected):
        start = _start(day)
        bbo = _read_tail(root,'bbo',instrument,day,BASIC,required_warmup_ms+2000)
        tail = history.filter(pl.col('ts') >= start-2000) if history is not None else None
        output.update(quote_features(book,tail,bbo,grid))
    trade_columns = ['ts','buy_qty','sell_qty','buy_vwap','sell_vwap']
    if any(name in TRADE_FEATURES for name in selected):
        trades = _read_tail(root,'trades',instrument,day,trade_columns,required_warmup_ms+2000)
        output.update(trade_features(trades,grid,mid,depth))
    name = 'trade_imbalance_500ms_ETHUSDT_PERP'
    if name in selected:
        trades = _read_tail(root,'trades','ETHUSDT_PERP',day,trade_columns,required_warmup_ms+500)
        output[name] = trade_features(trades,grid)['trade_imbalance_500ms']
    for spot, pair in [('BTCUSDT_SPOT',None),('BTCUSDC_SPOT','USDCUSDT'),('BTCFDUSD_SPOT','FDUSDUSDT')]:
        names = [f'spot_basis_bps_{spot}']
        if pair is None:
            names += [f'spot_imbalance_{spot}', f'spot_return_500ms_bps_{spot}']
        stable_name = f'stable_deviation_bps_{pair}'
        if not any(name in selected for name in names+[stable_name]):
            continue
        source = _read_tail(root,'book',spot,day,BASIC,required_warmup_ms+500)
        spot_mid = np.full(len(grid),np.nan)
        if source is not None:
            _validate_timestamps(source)
            spot_mid_raw,_,_ = _prices(source)
            spot_mid = _lookup(source['ts'].to_numpy(),spot_mid_raw,grid)
            if pair is None:
                output[f'spot_imbalance_{spot}'] = _lookup(source['ts'].to_numpy(),_quantities(source)[0],grid)
                past = _lookup(source['ts'].to_numpy(),spot_mid_raw,grid-500)
                output[f'spot_return_500ms_bps_{spot}'] = _returns(spot_mid,past)
        elif pair is None:
            output[f'spot_imbalance_{spot}'] = np.full(len(grid),np.nan)
            output[f'spot_return_500ms_bps_{spot}'] = np.full(len(grid),np.nan)
        if pair is not None:
            stable = _read_tail(root,'stable',None,day,['ts','pair','bid_px','ask_px','stale_ms'],required_warmup_ms+2000)
            rates = np.full(len(grid),np.nan)
            if stable is not None:
                stable = stable.filter(pl.col('pair') == pair); _validate_timestamps(stable)
                raw,_,_ = _prices(stable)
                stale = stable['stale_ms'].to_numpy()
                valid = np.isfinite(stale) & (stale >= 0) & (stale <= 5000) & (np.abs(raw-1.) <= .005)
                raw = np.where(valid,raw,np.nan)
                rates = _lookup(stable['ts'].to_numpy(),raw,grid,backward=True,tolerance=1500)
            output[stable_name] = (rates-1.)*10_000
            spot_mid = spot_mid*rates
        output[f'spot_basis_bps_{spot}'] = _returns(spot_mid,mid)
    result = pl.DataFrame({'ts': book['ts']})
    for name in selected:
        values = output[name]
        if coverage_records is not None:
            coverage_records.append(dict(date=day,feature=name,rows=len(grid),missing_rows=int((~np.isfinite(values)).sum())))
        result = result.with_columns(pl.Series(name,np.where(np.isfinite(values),values,0.)))
    return result
