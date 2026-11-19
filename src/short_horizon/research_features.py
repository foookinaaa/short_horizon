"""Causal v10 candidate catalogue: history, microstructure and linked markets.

All rolling calculations are timestamp-based, right-closed and use observed
prices/quotes/trades only. No target labels or full-day normalization appear.
"""
import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from multitable_features import (BASIC, _start, _read_tail, _prices, _quantities,
                                _lookup, _ratio, _returns, _window_sum, load_extra_features)
from regime_features import _validate_timestamps

SIGNALS = ['imbalance', 'depth_imbalance_1', 'trade_vwap_gap_500ms_bps',
           'microprice_offset_bps', 'sampled_ofi_1s']
VENUES = ['BTCUSDC_SPOT','BTCFDUSD_SPOT','BTCUSD1_SPOT',
          'ETHUSDT_SPOT','ETHUSDC_SPOT','ETHFDUSD_SPOT','ETHUSD1_SPOT',
          'SOLUSDT_SPOT','SOLUSDC_SPOT','SOLFDUSD_SPOT',
          'PEPEUSDT_SPOT','1000PEPEUSDC_PERP']
GROUPS = {'history': [], 'return_statistics': [], 'depth_shape': [],
          'trade_detail': [], 'venues_btc': [], 'venues_alt': [],
          'cross_statistics': [], 'interactions': []}
for signal in SIGNALS:
    GROUPS['history'] += [f'lag_{lag}ms__{signal}' for lag in [500,1000,2000]]
    GROUPS['history'] += [f'{stat}__{signal}' for stat in ['mean_2s','mean_5s','std_5s','deviation_5s']]
GROUPS['return_statistics'] = ['momentum_2s_bps','momentum_5s_bps','momentum_10s_bps',
    'return_lag_500ms_bps','return_lag_1000ms_bps','realized_vol_5s_bps','realized_vol_30s_bps',
    'vol_ratio_5s_60s','return_autocorr_5s','return_autocorr_30s','return_skew_30s',
    'return_efficiency_30s','positive_return_fraction_5s','log_mid_zscore_30s']
GROUPS['depth_shape'] = [f'depth_imbalance_{n}' for n in [2,3,6,8,11]] + [
    'depth_ring_2_4','depth_ring_5_8','depth_ring_9_11','log_depth_1','log_depth_4','log_depth_11',
    'depth_share_1_11','depth_share_4_11','depth_divergence_1_11',
    'depth_change_500ms','depth_change_2s','liquidity_change_500ms','spread_bps_research']
GROUPS['trade_detail'] = ['trade_flow_100ms','trade_flow_1s','trade_flow_5s',
    'vwap_gap_100ms_bps','vwap_gap_2s_bps','vwap_gap_5s_bps','trade_count_imbalance_500ms',
    'trade_count_imbalance_2s','log_trade_count_500ms','log_trade_count_2s',
    'log_mean_trade_qty_2s','largest_trade_imbalance_2s','largest_trade_share_2s',
    'trade_flow_500ms_SOLUSDT_PERP','trade_flow_500ms_1000PEPEUSDT_PERP',
    'trade_flow_2s_ETHUSDT_PERP']
for venue in VENUES:
    group = 'venues_btc' if venue.startswith('BTC') else 'venues_alt'
    GROUPS[group] += [f'venue_imbalance_{venue}',f'venue_return_500ms_bps_{venue}']
for coin in ['ETH','SOL']:
    GROUPS['cross_statistics'] += [f'return_corr_btc_{coin.lower()}_30s',
        f'lead_corr_{coin.lower()}_btc_30s', f'relative_return_{coin.lower()}_btc_2s_bps']
GROUPS['interactions'] = ['depth_x_trade_pressure','vwap_gap_x_imbalance','microprice_x_return',
                          'depth_x_vol_ratio','vwap_gap_x_residual_proxy']
RESEARCH_FEATURE_METADATA = {name: ('local observations', group)
                             for group,names in GROUPS.items() for name in names}


def rolling_stats(ts, x, window_ms, min_count=2):
    valid = np.isfinite(x)
    # The first observed value is already known at every query with valid data.
    # Centering avoids catastrophic cancellation for nearly constant log prices.
    offset = x[np.flatnonzero(valid)[0]] if valid.any() else 0.
    centered = x-offset
    count = _window_sum(ts,valid.astype(float),ts,window_ms)
    total = _window_sum(ts,np.where(valid,centered,0.),ts,window_ms)
    square = _window_sum(ts,np.where(valid,centered*centered,0.),ts,window_ms)
    centered_mean = _ratio(total,count)
    mean = centered_mean+offset
    variance = np.maximum(_ratio(square,count)-centered_mean*centered_mean,0.)
    variance *= _ratio(count,np.maximum(count-1,0))
    mean[count < min_count] = np.nan
    variance[count < min_count] = np.nan
    return mean,np.sqrt(variance),count


def rolling_correlation(ts,x,y,window_ms,min_count):
    valid = np.isfinite(x)&np.isfinite(y)
    n = _window_sum(ts,valid.astype(float),ts,window_ms)
    x=np.where(valid,x,0.);y=np.where(valid,y,0.)
    sx=_window_sum(ts,x,ts,window_ms);sy=_window_sum(ts,y,ts,window_ms)
    sxx=_window_sum(ts,x*x,ts,window_ms);syy=_window_sum(ts,y*y,ts,window_ms)
    sxy=_window_sum(ts,x*y,ts,window_ms)
    vx=np.maximum(sxx-_ratio(sx*sx,n),0.);vy=np.maximum(syy-_ratio(sy*sy,n),0.)
    rho=_ratio(sxy-_ratio(sx*sy,n),np.sqrt(vx*vy))
    rho[n < min_count]=np.nan
    return np.clip(rho,-1,1)


def _read_prior_book(root,instrument,day,columns):
    start=_start(day)
    previous=str(dt.date.fromisoformat(day)-dt.timedelta(days=1))
    path=Path(root)/'book'/instrument/f'{previous}.parquet'
    if not path.is_file():return None
    return pl.read_parquet(path,columns=columns).filter(
        (pl.col('ts') >= start-60_500)&(pl.col('ts') < start))


def _cast(frame):
    return frame.select([pl.col(c).cast(pl.Int64 if c=='ts' else pl.Float64) for c in frame.columns])


def trade_candidates(root,instrument,day,grid,mid):
    columns=['ts','buy_qty','sell_qty','buy_vwap','sell_vwap','buy_n','sell_n','buy_max_qty','sell_max_qty']
    frame=_read_tail(root,'trades',instrument,day,columns,5000)
    result={}
    if frame is None:
        return {name:np.full(len(grid),np.nan) for name in GROUPS['trade_detail']}
    _validate_timestamps(frame);ts=frame['ts'].to_numpy()
    buy,sell,bpx,spx,bn,sn,bmax,smax=(frame[c].to_numpy().astype(float) for c in columns[1:])
    valid=np.isfinite(buy)&np.isfinite(sell)&(buy>=0)&(sell>=0)
    buy=np.where(valid,buy,0.);sell=np.where(valid,sell,0.)
    price_valid=valid&((buy==0)|(np.isfinite(bpx)&(bpx>0)))&((sell==0)|(np.isfinite(spx)&(spx>0)))
    notional=buy*np.where(price_valid&np.isfinite(bpx),bpx,0.)+sell*np.where(price_valid&np.isfinite(spx),spx,0.)
    for window,label in [(100,'100ms'),(1000,'1s'),(5000,'5s')]:
        b,s=(_window_sum(ts,v,grid,window) for v in [buy,sell])
        result[f'trade_flow_{label}']=_ratio(b-s,b+s)
    for window,label in [(100,'100ms'),(2000,'2s'),(5000,'5s')]:
        qty=_window_sum(ts,buy+sell,grid,window)
        value=_window_sum(ts,notional,grid,window)
        bad=_window_sum(ts,(~price_valid).astype(float),grid,window)>0
        gap=np.zeros(len(grid));active=qty>0
        gap[active]=_returns(_ratio(value,qty)[active],mid[active]);gap[bad]=np.nan
        result[f'vwap_gap_{label}_bps']=gap
    counts_valid=np.isfinite(bn)&np.isfinite(sn)&(bn>=0)&(sn>=0)
    bn,sn=np.where(counts_valid,bn,0.),np.where(counts_valid,sn,0.)
    for window,label in [(500,'500ms'),(2000,'2s')]:
        b,s=(_window_sum(ts,v,grid,window) for v in [bn,sn])
        result[f'trade_count_imbalance_{label}']=_ratio(b-s,b+s)
        result[f'log_trade_count_{label}']=np.log1p(np.maximum(b+s,0.))
    qty=_window_sum(ts,buy+sell,grid,2000)
    count=_window_sum(ts,bn+sn,grid,2000)
    result['log_mean_trade_qty_2s']=np.log1p(np.maximum(_ratio(qty,count),0.))
    # Include evaluation timestamps as null observations so maxima expire even
    # when no trade bars arrive at a query timestamp.
    events=pl.DataFrame({'ts':ts,'b':np.where(np.isfinite(bmax)&(bmax>=0),bmax,0.),
                        's':np.where(np.isfinite(smax)&(smax>=0),smax,0.)})
    queries=pl.DataFrame({'ts':grid,'b':pl.Series([None]*len(grid),dtype=pl.Float64),
                         's':pl.Series([None]*len(grid),dtype=pl.Float64)})
    merged=pl.concat([events,queries]).group_by('ts').agg(pl.col('b').max(),pl.col('s').max()).sort('ts')
    maxima=merged.rolling(index_column='ts',period='2000i',closed='right').agg(pl.col('b').max(),pl.col('s').max())
    b=_lookup(maxima['ts'].to_numpy(),maxima['b'].fill_null(0.).to_numpy(),grid)
    s=_lookup(maxima['ts'].to_numpy(),maxima['s'].fill_null(0.).to_numpy(),grid)
    result['largest_trade_imbalance_2s']=_ratio(b-s,b+s)
    result['largest_trade_share_2s']=np.clip(_ratio(np.maximum(b,s),qty),0,1)
    for other,window in [('SOLUSDT_PERP',500),('1000PEPEUSDT_PERP',500),('ETHUSDT_PERP',2000)]:
        bars=_read_tail(root,'trades',other,day,['ts','buy_qty','sell_qty'],window)
        name=f'trade_flow_{"500ms" if window==500 else "2s"}_{other}'
        if bars is None:result[name]=np.full(len(grid),np.nan);continue
        _validate_timestamps(bars)
        b,s=(bars[c].to_numpy().astype(float) for c in ['buy_qty','sell_qty'])
        good=np.isfinite(b)&np.isfinite(s)&(b>=0)&(s>=0)
        b,s=np.where(good,b,0.),np.where(good,s,0.)
        b,s=(_window_sum(bars['ts'].to_numpy(),v,grid,window) for v in [b,s])
        result[name]=_ratio(b-s,b+s)
    return result


def load_research_pack(root,instrument,day,book,extra_features,research_features,history=None,coverage_records=None):
    """Return selected old extra features and selected research candidates.

    History is at most the preceding 60.5 seconds of book data, and underlying
    table windows are warmed consistently. Unavailable candidates map to zero;
    missingness remains diagnostic. The default original feature calculations
    are unchanged when no research candidates are selected.
    """
    selected=list(research_features)
    if any(name not in RESEARCH_FEATURE_METADATA for name in selected):raise ValueError('Unknown research feature')
    if not selected:
        return load_extra_features(root,instrument,day,book,extra_features,history,coverage_records)
    book=book.sort('ts');_validate_timestamps(book)
    if not book.height:
        return pl.DataFrame(schema={'ts':pl.Int64,**{n:pl.Float64 for n in list(extra_features)+selected}})
    prior=_read_prior_book(root,instrument,day,book.columns)
    combined=pl.concat([_cast(prior),_cast(book)]) if prior is not None else _cast(book)
    ts=combined['ts'].to_numpy();grid=book['ts'].to_numpy();current=ts>=_start(day)
    # Keep the original features bit-for-bit: their short-tail cumulative sums
    # must not change merely because candidate histories use longer tails.
    original=load_extra_features(root,instrument,day,book,extra_features,history)
    needed=set()
    active_groups={g for g,names in GROUPS.items() if set(names)&set(selected)}
    if active_groups&{'history','interactions'}:
        needed.update(n for n in SIGNALS if n!='imbalance')
        needed.add('trade_pressure_500ms')
    extra=load_extra_features(root,instrument,day,combined,list(needed),history=None,required_warmup_ms=60_500)
    values={name:extra[name].to_numpy() for name in extra.columns if name!='ts'}
    mid,bid_px,ask_px=_prices(combined)
    imb,total,_,_=_quantities(combined);values['imbalance']=imb
    r=_returns(mid,_lookup(ts,mid,ts-500))
    if active_groups&{'return_statistics','cross_statistics','interactions'}:
        mean5,vol5,n5=rolling_stats(ts,r,5000,5)
        mean30,vol30,n30=rolling_stats(ts,r,30000,20)
        _,vol60,_=rolling_stats(ts,r,60000,30)
        values['realized_vol_5s_bps']=vol5;values['realized_vol_30s_bps']=vol30
        values['vol_ratio_5s_60s']=_ratio(vol5,vol60)
        past_r=_lookup(ts,r,ts-500)
        values['return_autocorr_5s']=rolling_correlation(ts,r,past_r,5000,6)
        values['return_autocorr_30s']=rolling_correlation(ts,r,past_r,30000,20)
        for lag in [2000,5000,10000]:values[f'momentum_{lag//1000}s_bps']=_returns(mid,_lookup(ts,mid,ts-lag))
        values['return_lag_500ms_bps']=past_r
        values['return_lag_1000ms_bps']=_lookup(ts,r,ts-1000)
        valid=np.isfinite(r);clean=np.where(valid,r,0.)
        mean_population=_ratio(_window_sum(ts,clean,ts,30000),n30)
        e2=_ratio(_window_sum(ts,clean*clean,ts,30000),n30)
        e3=_ratio(_window_sum(ts,clean**3,ts,30000),n30)
        variance=np.maximum(e2-mean_population**2,0.)
        skew=_ratio(e3-3*mean_population*e2+2*mean_population**3,variance**1.5)
        skew[n30<20]=np.nan;values['return_skew_30s']=skew
        values['return_efficiency_30s']=_ratio(_window_sum(ts,clean,ts,30000),_window_sum(ts,np.abs(clean),ts,30000))
        values['positive_return_fraction_5s']=_ratio(_window_sum(ts,(valid&(r>0)).astype(float),ts,5000),n5)
        log_mid=np.log(mid);mean,std,_=rolling_stats(ts,log_mid,30000,20)
        values['log_mid_zscore_30s']=_ratio(log_mid-mean,std)
    if 'history' in active_groups:
        for signal in SIGNALS:
            x=values[signal]
            for lag in [500,1000,2000]:values[f'lag_{lag}ms__{signal}']=_lookup(ts,x,ts-lag)
            mean2,_,_=rolling_stats(ts,x,2000,2)
            mean5,std5,_=rolling_stats(ts,x,5000,5)
            values[f'mean_2s__{signal}']=mean2;values[f'mean_5s__{signal}']=mean5
            values[f'std_5s__{signal}']=std5;values[f'deviation_5s__{signal}']=x-mean5
    if 'depth_shape' in active_groups:
        bid=combined.select([f'bid_v{i:02d}' for i in range(1,12)]).to_numpy().astype(float)
        ask=combined.select([f'ask_v{i:02d}' for i in range(1,12)]).to_numpy().astype(float)
        good=np.isfinite(bid).all(axis=1)&np.isfinite(ask).all(axis=1)&(bid>=0).all(axis=1)&(ask>=0).all(axis=1)
        totals={}
        for n in [1,2,3,4,6,8,11]:
            b,s=bid[:,:n].sum(axis=1),ask[:,:n].sum(axis=1)
            values[f'depth_imbalance_{n}']=np.where(good,_ratio(b-s,b+s),np.nan)
            totals[n]=np.where(good,b+s,np.nan)
        for low,high in [(2,4),(5,8),(9,11)]:
            b,s=bid[:,low-1:high].sum(axis=1),ask[:,low-1:high].sum(axis=1)
            values[f'depth_ring_{low}_{high}']=np.where(good,_ratio(b-s,b+s),np.nan)
        for n in [1,4,11]:values[f'log_depth_{n}']=np.log1p(totals[n])
        for n in [1,4]:values[f'depth_share_{n}_11']=_ratio(totals[n],totals[11])
        values['depth_divergence_1_11']=values['depth_imbalance_1']-values['depth_imbalance_11']
        values['depth_change_500ms']=values['depth_imbalance_1']-_lookup(ts,values['depth_imbalance_1'],ts-500)
        values['depth_change_2s']=values['depth_imbalance_1']-_lookup(ts,values['depth_imbalance_1'],ts-2000)
        values['liquidity_change_500ms']=values['log_depth_1']-_lookup(ts,values['log_depth_1'],ts-500)
        values['spread_bps_research']=(ask_px-bid_px)/mid*10_000
    if 'trade_detail' in active_groups:values.update(trade_candidates(root,instrument,day,grid,mid[current]))
    for venue in VENUES:
        group='venues_btc' if venue.startswith('BTC') else 'venues_alt'
        if group not in active_groups:continue
        frame=_read_tail(root,'book',venue,day,BASIC,500)
        names=[f'venue_imbalance_{venue}',f'venue_return_500ms_bps_{venue}']
        if frame is None:
            values.update({n:np.full(len(grid),np.nan) for n in names});continue
        _validate_timestamps(frame);vts=frame['ts'].to_numpy();vmid,_,_=_prices(frame)
        now=_lookup(vts,vmid,grid);past=_lookup(vts,vmid,grid-500)
        values[names[0]]=_lookup(vts,_quantities(frame)[0],grid)
        values[names[1]]=_returns(now,past)
    if 'cross_statistics' in active_groups:
        for coin in ['ETH','SOL']:
            frame=_read_tail(root,'book',f'{coin}USDT_PERP',day,BASIC,61_000)
            if frame is None:
                values.update({name:np.full(len(ts),np.nan) for name in GROUPS['cross_statistics'] if coin.lower() in name});continue
            _validate_timestamps(frame);vts=frame['ts'].to_numpy();vmid,_,_=_prices(frame)
            vmid=_lookup(vts,vmid,ts);vr=_returns(vmid,_lookup(ts,vmid,ts-500))
            values[f'return_corr_btc_{coin.lower()}_30s']=rolling_correlation(ts,r,vr,30000,20)
            values[f'lead_corr_{coin.lower()}_btc_30s']=rolling_correlation(ts,_lookup(ts,vr,ts-500),r,30000,20)
            values[f'relative_return_{coin.lower()}_btc_2s_bps']=_returns(vmid,_lookup(ts,vmid,ts-2000))-_returns(mid,_lookup(ts,mid,ts-2000))
    if 'interactions' in active_groups:
        values['depth_x_trade_pressure']=values['depth_imbalance_1']*values['trade_pressure_500ms']
        values['vwap_gap_x_imbalance']=values['trade_vwap_gap_500ms_bps']*imb
        values['microprice_x_return']=values['microprice_offset_bps']*r
        values['depth_x_vol_ratio']=values['depth_imbalance_1']*values['vol_ratio_5s_60s']
        mean,_,_=rolling_stats(ts,imb,2000,2)
        values['vwap_gap_x_residual_proxy']=values['trade_vwap_gap_500ms_bps']*(imb-mean)
    output=pl.DataFrame({'ts':book['ts']})
    for name in list(extra_features)+selected:
        x=original[name].to_numpy() if name in extra_features else values[name]
        if len(x)==len(ts):x=x[current]
        if coverage_records is not None:
            coverage_records.append(dict(date=day,feature=name,rows=len(grid),missing_rows=int((~np.isfinite(x)).sum())))
        output=output.with_columns(pl.Series(name,np.where(np.isfinite(x),x,0.)))
    return output
