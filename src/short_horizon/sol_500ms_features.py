"""Causal SOL 500ms candidates; no targets or fitted preprocessing are used.

Shared own-market depth/trade/history calculations keep their original rules.
Spot basis and relative returns are defined against SOL, never BTC prices.
"""
import numpy as np
import polars as pl

from btc_2s_features import BASE_FEATURES, BOOK_COLUMNS, build_core_features
from book_activity_features import load_market_history
from cross_asset_features import load_cross_features
from hawkes_features import HAWKES_FEATURE_METADATA, load_hawkes_features
from multitable_features import (EXTRA_FEATURE_METADATA, BASIC, _read_tail, _prices,
                                 _lookup, _returns, _quantities, _window_sum, _ratio)
from research_features import (RESEARCH_FEATURE_METADATA, GROUPS, load_research_pack,
                               rolling_correlation, _read_prior_book, _cast)
from regime_features import _validate_timestamps

INSTRUMENT = 'SOLUSDT_PERP'
KALMAN_PARAMS = dict(q=.3, r=1., initial_variance=1., step_ms=500.)
CROSS_MARKETS = ('BTCUSDT_PERP', 'ETHUSDT_PERP', '1000PEPEUSDT_PERP')
CROSS_FEATURES = tuple(f'{kind}_{market}' for market in CROSS_MARKETS
                      for kind in ('imbalance', 'return_500ms_bps', 'imbalance_change_500ms'))
EXTRA_FEATURES = tuple(n for n in EXTRA_FEATURE_METADATA
                       if not n.startswith('spot_') and n != 'trade_imbalance_500ms_SOLUSDT_PERP')
RESEARCH_FEATURES = tuple(n for n in RESEARCH_FEATURE_METADATA
                          if n not in GROUPS['cross_statistics'] and n != 'trade_flow_500ms_SOLUSDT_PERP')
SOL_FEATURE_METADATA = {
    **{f'spot_basis_bps_{venue}': (venue+' / SOLUSDT_PERP', 'quote-converted spot basis')
       for venue in ('SOLUSDT_SPOT', 'SOLUSDC_SPOT', 'SOLFDUSD_SPOT')},
    **{f'{kind}_{coin}_sol_{window}': (coin.upper()+' / SOL books', 'cross-market statistics')
       for coin in ('btc', 'eth') for kind,window in
       [('return_corr','30s'), ('lead_corr','30s'), ('relative_return','2s_bps')]},
    **{f'trade_flow_{window}_BTCUSDT_PERP': ('BTC trades', 'cross-market executed flow')
       for window in ('500ms','2s')},
}
CANDIDATE_FEATURES = tuple(dict.fromkeys((*BASE_FEATURES, *CROSS_FEATURES, *EXTRA_FEATURES,
    *RESEARCH_FEATURES, *(n for n in HAWKES_FEATURE_METADATA if not n.endswith('_'+INSTRUMENT)),
    *SOL_FEATURE_METADATA)))


def sol_features(root, day, book, selected):
    """SOL basis, BTC/ETH returns relative to SOL, and completed BTC trade flow."""
    grid = book['ts'].to_numpy()
    mid,_,_ = _prices(book)
    values = {}
    for venue,pair in [('SOLUSDT_SPOT',None), ('SOLUSDC_SPOT','USDCUSDT'),
                       ('SOLFDUSD_SPOT','FDUSDUSDT')]:
        name = f'spot_basis_bps_{venue}'
        if name not in selected:
            continue
        source = _read_tail(root,'book',venue,day,BASIC,500)
        spot_mid = np.full(len(grid),np.nan)
        if source is not None:
            _validate_timestamps(source)
            spot_mid = _lookup(source['ts'].to_numpy(),_prices(source)[0],grid)
        if pair is not None:
            stable = _read_tail(root,'stable',None,day,
                                ['ts','pair','bid_px','ask_px','stale_ms'],2000)
            rate = np.full(len(grid),np.nan)
            if stable is not None:
                stable = stable.filter(pl.col('pair') == pair)
                _validate_timestamps(stable)
                raw = _prices(stable)[0]
                stale = stable['stale_ms'].to_numpy()
                valid = np.isfinite(stale)&(stale>=0)&(stale<=5000)&(np.abs(raw-1.)<=.005)
                rate = _lookup(stable['ts'].to_numpy(),np.where(valid,raw,np.nan),grid,
                               backward=True,tolerance=1500)
            spot_mid *= rate
        values[name] = _returns(spot_mid,mid)
    stats = [n for n in selected if n.startswith(('return_corr_', 'lead_corr_', 'relative_return_'))]
    if stats:
        prior = _read_prior_book(root,INSTRUMENT,day,book.columns)
        combined = pl.concat([_cast(prior),_cast(book)]) if prior is not None else _cast(book)
        ts = combined['ts'].to_numpy()
        own = _prices(combined)[0]
        r = _returns(own,_lookup(ts,own,ts-500))
        current = np.searchsorted(ts,grid)
        for coin in ('btc','eth'):
            names = [n for n in stats if f'_{coin}_sol_' in n]
            if not names:
                continue
            frame = _read_tail(root,'book',coin.upper()+'USDT_PERP',day,BASIC,61_000)
            if frame is None:
                values.update({n:np.full(len(grid),np.nan) for n in names})
                continue
            _validate_timestamps(frame)
            other = _lookup(frame['ts'].to_numpy(),_prices(frame)[0],ts)
            vr = _returns(other,_lookup(ts,other,ts-500))
            computed = {
                f'return_corr_{coin}_sol_30s': rolling_correlation(ts,r,vr,30000,20),
                f'lead_corr_{coin}_sol_30s': rolling_correlation(ts,_lookup(ts,vr,ts-500),r,30000,20),
                f'relative_return_{coin}_sol_2s_bps':
                    _returns(other,_lookup(ts,other,ts-2000))-_returns(own,_lookup(ts,own,ts-2000)),
            }
            values.update({n:computed[n][current] for n in names})
    flow = [n for n in selected if n.startswith('trade_flow_') and n.endswith('_BTCUSDT_PERP')]
    if flow:
        trades = _read_tail(root,'trades','BTCUSDT_PERP',day,['ts','buy_qty','sell_qty'],2000)
        for name in flow:
            x = np.full(len(grid),np.nan)
            if trades is not None:
                _validate_timestamps(trades)
                b,a = (trades[c].to_numpy().astype(float) for c in ('buy_qty','sell_qty'))
                valid = np.isfinite(b)&np.isfinite(a)&(b>=0)&(a>=0)
                window = 500 if '_500ms_' in name else 2000
                b,a = (_window_sum(trades['ts'].to_numpy(),np.where(valid,v,0.),grid,window) for v in (b,a))
                x = _ratio(b-a,b+a)
            values[name] = x
    return values


def build_feature_table(root, day, book, selected, kalman_params=None, coverage_records=None):
    """Ordered SOL inputs with exact-time book joins and causal history tails."""
    selected = tuple(selected)
    if not selected or len(set(selected)) != len(selected) or not set(selected)<=set(CANDIDATE_FEATURES):
        raise ValueError('Select unique known SOL features')
    if not book.height:
        return pl.DataFrame(schema={'ts':pl.Int64,**{n:pl.Float64 for n in selected}})
    book = book.sort('ts')
    _validate_timestamps(book)
    history = load_market_history(root,INSTRUMENT,day,window_ms=60_000,step_ms=500)
    result = build_core_features(book,history,KALMAN_PARAMS if kalman_params is None else kalman_params)
    cross = [n for n in selected if n in CROSS_FEATURES]
    if cross:
        markets = [m for m in CROSS_MARKETS if any(n.endswith('_'+m) for n in cross)]
        frame = load_cross_features(root,markets,day,result['ts'])
        result = result.join(frame.select('ts',*cross),on='ts',how='left',validate='1:1')
    extra = [n for n in selected if n in EXTRA_FEATURES]
    research = [n for n in selected if n in RESEARCH_FEATURES]
    if extra or research:
        frame = load_research_pack(root,INSTRUMENT,day,book,extra,research,history,coverage_records)
        result = result.join(frame,on='ts',how='left',validate='1:1')
    hawkes = [n for n in selected if n in HAWKES_FEATURE_METADATA]
    if hawkes:
        frame = load_hawkes_features(root,INSTRUMENT,day,book,hawkes,coverage_records)
        result = result.join(frame,on='ts',how='left',validate='1:1')
    custom = [n for n in selected if n in SOL_FEATURE_METADATA]
    for n,x in sol_features(root,day,book,custom).items():
        if coverage_records is not None:
            coverage_records.append(dict(date=day,feature=n,rows=len(x),missing_rows=int((~np.isfinite(x)).sum())))
        result = result.with_columns(pl.Series(n,np.where(np.isfinite(x),x,0.)))
    return result.select('ts',*selected)
