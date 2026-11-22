"""Development-only BTC 2 s feature selection with reusable observation caches.

Run with POLARS_MAX_THREADS=2 to bound preprocessing threads:
  .venv/bin/python src/short_horizon/run_btc_2s_feature_search.py --stage prepare
  .venv/bin/python src/short_horizon/run_btc_2s_feature_search.py --stage screen
  .venv/bin/python src/short_horizon/run_btc_2s_feature_search.py --stage interactions
  .venv/bin/python src/short_horizon/run_btc_2s_feature_search.py --stage refine
  .venv/bin/python src/short_horizon/run_btc_2s_feature_search.py --stage full

The July--September test is never loaded. Screening uses a fixed common-row
training pool and 10,000 validation rows/day. Final confirmation rebuilds
selection-specific row masks/sampling and scores every eligible row/day.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import polars as pl
from catboost import CatBoostRegressor

from btc_2s_features import (BASELINE_FEATURES, CANDIDATE_FEATURES, BOOK_COLUMNS,
                             build_feature_table)
from experiments import expanding_folds, estimate_clip, target_stays_before
from model_v1 import FEATURES as V12_FEATURES
from btc_2s_interactions import INTERACTIONS, required_inputs, select_matrix, add_interactions

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data'
REPORT = ROOT/'src/short_horizon/notebooks/btc/2s/btc_2_feature_search_results.json'
PARAMS = dict(iterations=150, learning_rate=.05, depth=4, grow_policy='Depthwise',
              min_data_in_leaf=100, l2_leaf_reg=1., loss_function='RMSE', random_seed=42,
              thread_count=4, use_best_model=False, verbose=False, allow_writing_files=False)
FOLDS = expanding_folds('2025-09-15', '2026-07-14', n_splits=3, validation_days=30)
NAMES = list(CANDIDATE_FEATURES)
FILES = ('btc_2s_features.py', 'research_features.py', 'multitable_features.py',
         'hawkes_features.py', 'kalman.py', 'regime_features.py', 'book_activity_features.py',
         'cross_asset_features.py', 'experiments.py')
CODE_HASH = hashlib.sha256(b''.join((Path(__file__).parent/f).read_bytes() for f in FILES)).hexdigest()[:12]
CACHE = DATA/'feature_search_btc_2s'/CODE_HASH
MAX_FIT_ROWS = 500_000
VALID_ROWS = 10_000
SEED = 42


def development_days():
    return sorted(set(day for fold in FOLDS for phase in ('train','valid') for day in fold[phase]))


def verify_observation_cache():
    for day in development_days():
        meta=CACHE/'days'/f'{day}.json'
        if not meta.exists() or json.loads(meta.read_text())['sources']!=source_signature(day):
            raise ValueError(f'Stale observation cache for {day}; run prepare first')


def log(message):
    print(message, flush=True)


def read_report():
    if REPORT.exists():
        result = json.loads(REPORT.read_text())
        if (result['code_hash'] != CODE_HASH or result['catboost_params'] != PARAMS
                or result['seed'] != SEED or result['training_row_cap'] != MAX_FIT_ROWS
                or result['screening_validation_rows_per_day'] != VALID_ROWS or result['folds'] != FOLDS):
            raise ValueError('Source/settings changed; start a new report explicitly')
        interaction_hash=result.get('interaction_code_sha256')
        if interaction_hash and interaction_hash!=hashlib.sha256(
                (Path(__file__).parent/'btc_2s_interactions.py').read_bytes()).hexdigest():
            raise ValueError('Interaction formulas changed; start a new report explicitly')
        metadata=[CACHE/'days'/f'{day}.json' for day in development_days()]
        if all(path.exists() for path in metadata):
            signature=hashlib.sha256(b''.join(path.read_bytes() for path in metadata)).hexdigest()
            if result.get('data_sha256',signature)!=signature:
                raise ValueError('Input data changed; start a new report explicitly')
            result['data_sha256']=signature
        return result
    return dict(code_hash=CODE_HASH, target='y_2s', instrument='BTCUSDT_PERP',
                catboost_params=PARAMS, kalman_params=dict(q=.1,r=1.,initial_variance=1.,step_ms=500.),
                training_row_cap=MAX_FIT_ROWS, screening_validation_rows_per_day=VALID_ROWS,
                seed=SEED, candidate_features=NAMES, folds=FOLDS, trials=[],
                test_evaluated=False)


def save_report(report):
    pending=REPORT.with_suffix('.json.tmp')
    pending.write_text(json.dumps(report, indent=2)+'\n')
    pending.replace(REPORT)


def source_signature(day):
    # Invalidate when any current/prior market source changes; never inspect test dates.
    previous = str(dt.date.fromisoformat(day)-dt.timedelta(days=1))
    records = []
    for date in (previous, day):
        for table in ('book','bbo','trades'):
            for path in sorted((DATA/table).glob(f'*/{date}.parquet')):
                stat = path.stat()
                records.append((str(path.relative_to(DATA)),stat.st_size,stat.st_mtime_ns))
        for path in (DATA/'stable'/f'{date}.parquet', DATA/'targets/BTCUSDT_PERP'/f'{date}.parquet'):
            if path.exists():
                stat=path.stat();records.append((str(path.relative_to(DATA)),stat.st_size,stat.st_mtime_ns))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def cache_day(day):
    if day > '2026-07-14':
        raise ValueError('Do not read the test period during feature selection')
    folder=CACHE/'days';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{day}.parquet';meta=path.with_suffix('.json')
    signature=source_signature(day)
    if path.exists() and meta.exists() and json.loads(meta.read_text())['sources']==signature:
        return day,False
    book=pl.read_parquet(DATA/'book/BTCUSDT_PERP'/f'{day}.parquet',columns=list(BOOK_COLUMNS))
    values=build_feature_table(DATA,day,book,NAMES)
    # CatBoost's numerical input path uses float32. Targets retain float64.
    values=values.with_columns(pl.exclude('ts').cast(pl.Float32))
    target=pl.read_parquet(DATA/'targets/BTCUSDT_PERP'/f'{day}.parquet',columns=['ts','y_2s'])
    values=values.join(target,on='ts',how='inner',validate='1:1').sort('ts')
    values.write_parquet(path,compression='zstd')
    meta.write_text(json.dumps(dict(sources=signature,rows=values.height)))
    return day,True



def cached_feature_table(root, day, book, selected, kalman_params=None):
    """Reuse this search's float32 inputs for unchanged complete raw book days.

    Called by notebook batching after it reads the full original book file.
    Source/code changes or different Kalman settings fall back to fresh causal
    calculations. Only ts and requested inputs are read, never cached labels.
    """
    from btc_2s_features import KALMAN_PARAMS
    selected=tuple(selected)
    if any(name in INTERACTIONS for name in selected):
        base=cached_feature_table(root,day,book,required_inputs(selected),kalman_params)
        return add_interactions(base,selected)
    path=CACHE/'days'/f'{day}.parquet';meta=path.with_suffix('.json')
    params=KALMAN_PARAMS if kalman_params is None else kalman_params
    if (Path(root).resolve()==DATA.resolve() and params==KALMAN_PARAMS
            and path.exists() and meta.exists() and set(selected)<=set(NAMES)
            and json.loads(meta.read_text())['sources']==source_signature(day)):
        cached=pl.read_parquet(path,columns=['ts',*selected])
        if np.array_equal(cached['ts'].to_numpy(),book.sort('ts')['ts'].to_numpy()):
            return cached
    return build_feature_table(root,day,book,selected,kalman_params=params)


def phase_boundary(days):
    return int((dt.datetime.fromisoformat(days[-1]).replace(tzinfo=dt.timezone.utc)
                +dt.timedelta(days=1)).timestamp())*1000


def prepare(workers):
    start=time.perf_counter()
    days=sorted(set(day for fold in FOLDS for phase in ('train','valid') for day in fold[phase]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(day,built) in enumerate(pool.map(cache_day,days),1):
            if i%10==0 or i==len(days):
                log(f'Observation cache {i}/{len(days)} | {day} | {time.perf_counter()-start:.1f}s')
    report=read_report()
    for fold in FOLDS:
        fold_id=fold['fold'];folder=CACHE/f'fold_{fold_id}';folder.mkdir(exist_ok=True)
        train_sources=hashlib.sha256(''.join(
            (CACHE/'days'/f'{day}.json').read_text() for day in fold['train']).encode()).hexdigest()
        clip_meta=folder/'clip_sources.txt'
        if not (folder/'clip.json').exists() or not clip_meta.exists() or clip_meta.read_text()!=train_sources:
            clip=estimate_clip(DATA,'BTCUSDT_PERP',fold['train'],'y_2s',(.001,.999))
            (folder/'clip.json').write_text(json.dumps(clip))
            clip_meta.write_text(train_sources)
        clip=json.loads((folder/'clip.json').read_text())
        for phase in ('train','valid'):
            days=fold[phase]
            signature=hashlib.sha256(json.dumps(dict(
                sources=[(CACHE/'days'/f'{day}.json').read_text() for day in days],
                features=NAMES, baseline=list(BASELINE_FEATURES), clip=clip,
                row_cap=MAX_FIT_ROWS, valid_rows=VALID_ROWS, seed=SEED,
            ),sort_keys=True).encode()).hexdigest()
            sample_meta=folder/f'{phase}_sources.txt'
            if ((folder/f'{phase}_X.npy').exists() and sample_meta.exists()
                    and sample_meta.read_text()==signature):continue
            allowance=MAX_FIT_ROWS//len(days) if phase=='train' else VALID_ROWS
            rng=np.random.default_rng(SEED if phase=='train' else SEED+fold_id)
            xs=[];ys=[];counts=[]
            for day in days:
                frame=pl.read_parquet(CACHE/'days'/f'{day}.parquet')
                ts=frame['ts'].to_numpy();y=frame['y_2s'].to_numpy()
                valid=np.isfinite(frame.select(BASELINE_FEATURES).to_numpy()).all(axis=1)&np.isfinite(y)
                valid&=target_stays_before(ts,'y_2s',phase_boundary(days))
                index=np.flatnonzero(valid)
                if len(index)>allowance:index=np.sort(rng.choice(index,size=allowance,replace=False))
                xs.append(frame.select(NAMES).to_numpy()[index]);ys.append(np.clip(y[index],*clip));counts.append(len(index))
            np.save(folder/f'{phase}_X.npy',np.concatenate(xs))
            np.save(folder/f'{phase}_y.npy',np.concatenate(ys))
            np.save(folder/f'{phase}_counts.npy',np.asarray(counts))
            sample_meta.write_text(signature)
            log(f'Fold {fold_id} {phase}: {sum(counts):,} rows cached')
    report['fold_clips']={str(f['fold']): json.loads((CACHE/f"fold_{f['fold']}"/'clip.json').read_text()) for f in FOLDS}
    report['prepared_at_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    save_report(report)


def score_by_day(model,X,y,counts):
    predictions=model.predict(X,thread_count=4)
    offset=0;daily=[]
    for count in counts:
        end=offset+int(count);p=predictions[offset:end];actual=y[offset:end]
        if count<VALID_ROWS:rho=float('nan')
        else:rho=0. if p.std()==0 or actual.std()==0 else float(np.corrcoef(p,actual)[0,1])
        daily.append(rho);offset=end
    return daily


def evaluate(name,features,stage='screen'):
    report=read_report()
    for result in report['trials']:
        if result['features']==list(features) and result['stage']==stage:
            return result
    started=time.perf_counter()
    daily=[];folds=[];importances=[]
    for fold in FOLDS:
        folder=CACHE/f"fold_{fold['fold']}"
        X=select_matrix(np.load(folder/'train_X.npy',mmap_mode='r'),NAMES,features)
        y=np.load(folder/'train_y.npy')
        model=CatBoostRegressor(**PARAMS);model.fit(X,y)
        importances.append(model.feature_importances_.tolist())
        valid=select_matrix(np.load(folder/'valid_X.npy',mmap_mode='r'),NAMES,features)
        scores=score_by_day(model,valid,np.load(folder/'valid_y.npy'),np.load(folder/'valid_counts.npy'))
        daily.extend(scores);folds.append(float(np.nanmean(scores)))
    result=dict(name=name,stage=stage,features=list(features),n_features=len(features),
                mean_daily_corr=float(np.nanmean(daily)),fold_means=folds,
                se=float(np.nanstd(daily,ddof=1)/np.sqrt(np.isfinite(daily).sum())),
                daily_correlations=daily,feature_importance=np.mean(importances,axis=0).tolist(),
                seconds=time.perf_counter()-started)
    report['trials'].append(result);save_report(report)
    log(f'{name}: {result["mean_daily_corr"]:.6f} | folds {[round(x,6) for x in folds]} | {len(features)} features | {result["seconds"]:.1f}s')
    return result


def unique(features):return list(dict.fromkeys(features))


def screen():
    base=list(BASELINE_FEATURES)
    depth=['depth_imbalance_1','depth_imbalance_2','depth_imbalance_4','microprice_offset_bps',
           'depth_divergence_1_11','depth_change_500ms','depth_share_1_11']
    trades=['trade_flow_100ms','trade_imbalance_500ms','trade_imbalance_2s','trade_flow_5s',
            'vwap_gap_100ms_bps','trade_vwap_gap_500ms_bps','vwap_gap_2s_bps','log_trade_count_500ms']
    cross=[f for f in NAMES if f in __import__('btc_2s_features').CROSS_FEATURES]
    history=['mean_2s__imbalance','mean_5s__imbalance','lag_500ms__imbalance','deviation_5s__imbalance',
             'momentum_2s_bps','momentum_5s_bps','return_500ms_bps','realized_vol_30s_bps']
    hawkes=['hawkes_count_imbalance_100ms','hawkes_count_imbalance_500ms','hawkes_count_imbalance_2000ms',
            'hawkes_volume_imbalance_500ms','hawkes_volume_imbalance_2000ms',
            'hawkes_log_trade_rate_100ms','hawkes_count_burst_100_2000ms',
            'hawkes_count_imbalance_500ms_ETHUSDT_PERP','hawkes_count_imbalance_2000ms_ETHUSDT_PERP']
    spot=['spot_imbalance_BTCUSDT_SPOT','spot_basis_bps_BTCUSDT_SPOT',
          'spot_basis_bps_BTCUSDC_SPOT','venue_imbalance_ETHUSDT_SPOT','venue_imbalance_SOLUSDT_SPOT']
    evaluate('original_7',base)
    for name,group in [('depth',depth),('trades',trades),('cross',cross),('history',history),('hawkes',hawkes),('spot',spot)]:
        evaluate('original_plus_'+name,unique(base+group))
    evaluate('v12_features_fixed_v7_params',list(V12_FEATURES))
    evaluate('microstructure_combined',unique(base+depth+trades+cross+history+hawkes+spot))
    full=evaluate('all_candidates',NAMES)
    importance=np.asarray(full['feature_importance']);rank=np.argsort(-importance)
    for count in (5,8,12,16,24,32,48,64,96):
        evaluate(f'all_candidates_top_{count}',[NAMES[i] for i in rank[:count]])
    for count in (8,16,24,32,48):
        evaluate(f'baseline_plus_top_{count}',unique(base+[NAMES[i] for i in rank[:count]]))
    evaluate('all_without_polynomials',[f for f in NAMES if f not in ('imbalance_cubic','imbalance_fifth')])
    report=read_report();best=max((t for t in report['trials'] if t['stage']=='screen'),key=lambda t:t['mean_daily_corr'])
    report['screen_best']=best['name'];save_report(report)



def interactions():
    report=read_report()
    base=list(BASELINE_FEATURES)
    small=next(t for t in report['trials'] if t['name']=='all_candidates_top_32')['features']
    evaluate('original_plus_scaled_pressure',unique(base+list(INTERACTIONS)),stage='interactions')
    best=evaluate('top32_plus_scaled_pressure',unique(small+list(INTERACTIONS)),stage='interactions')
    for name in INTERACTIONS:
        evaluate('top32_plus__'+name,unique(small+[name]),stage='interactions')
    # Also test one compact set with the strongest local and linked-market inputs.
    compact=unique(base+['depth_imbalance_1','depth_imbalance_2','microprice_offset_bps',
                         'vwap_gap_100ms_bps','imbalance_ETHUSDT_PERP',
                         'imbalance_SOLUSDT_PERP','return_500ms_bps_ETHUSDT_PERP']+list(INTERACTIONS))
    evaluate('compact_scaled_pressure',compact,stage='interactions')
    report=read_report();report['new_candidate_features']={name:list(pair) for name,pair in INTERACTIONS.items()}
    report['interaction_code_sha256']=hashlib.sha256((Path(__file__).parent/'btc_2s_interactions.py').read_bytes()).hexdigest()
    save_report(report)


def refine():
    report=read_report();best=max((t for t in report['trials'] if t['stage']!='full'),key=lambda t:t['mean_daily_corr'])
    features=best['features']
    # A bounded ablation round, not an unrestricted search over validation labels.
    ranked=sorted(zip(best['feature_importance'],features))
    ablations=[]
    for _,feature in ranked[:12 if len(features)<=48 else 6]:
        trial=evaluate('drop__'+feature,[f for f in features if f!=feature],stage='refine')
        if trial['mean_daily_corr'] > best['mean_daily_corr'] + .0002:
            ablations.append(feature)
    if len(ablations)>1:
        evaluate('combined_helpful_removals',[f for f in features if f not in ablations],stage='refine')
    report=read_report();best=max(report['trials'],key=lambda t:t['mean_daily_corr'])
    catalogue=next(t for t in report['trials'] if t['name']=='all_candidates')
    additions=sorted(zip(catalogue['feature_importance'],catalogue['features']),reverse=True)
    for feature in [f for _,f in additions if f not in best['features']][:6]:
        evaluate('add__'+feature,best['features']+[feature],stage='refine')
    report=read_report();best=max(report['trials'],key=lambda t:t['mean_daily_corr'])
    ranked=sorted(zip(best['feature_importance'],best['features']),reverse=True)
    for count in (8,12,16,24):
        if count<len(ranked):evaluate(f'refined_top_{count}',[f for _,f in ranked[:count]],stage='refine')
    report=read_report();best=max(report['trials'],key=lambda t:t['mean_daily_corr'])
    report['sample_best']=best['name'];save_report(report)


def full_evaluate(trial):
    report=read_report()
    if any(t['stage']=='full' and t['features']==trial['features'] for t in report['trials']):return
    features=trial['features'];daily=[];fold_means=[];fit_rows=[];started=time.perf_counter()
    for fold in FOLDS:
        folder=CACHE/f"fold_{fold['fold']}";clip=json.loads((folder/'clip.json').read_text())
        rng=np.random.default_rng(SEED);xs=[];ys=[];allowance=MAX_FIT_ROWS//len(fold['train'])
        for day in fold['train']:
            frame=pl.read_parquet(CACHE/'days'/f'{day}.parquet',columns=['ts',*required_inputs(features),'y_2s'])
            ts=frame['ts'].to_numpy();X=add_interactions(frame,features).select(features).to_numpy();y=frame['y_2s'].to_numpy()
            valid=np.isfinite(X).all(axis=1)&np.isfinite(y)&target_stays_before(ts,'y_2s',phase_boundary(fold['train']))
            index=np.flatnonzero(valid)
            if len(index)>allowance:index=np.sort(rng.choice(index,size=allowance,replace=False))
            xs.append(X[index]);ys.append(np.clip(y[index],*clip))
        X=np.concatenate(xs);y=np.concatenate(ys)
        model=CatBoostRegressor(**PARAMS);model.fit(X,y);fit_rows.append(len(y))
        scores=[]
        for day in fold['valid']:
            frame=pl.read_parquet(CACHE/'days'/f'{day}.parquet',columns=['ts',*required_inputs(features),'y_2s'])
            ts=frame['ts'].to_numpy();X=add_interactions(frame,features).select(features).to_numpy();y=frame['y_2s'].to_numpy()
            valid=np.isfinite(X).all(axis=1)&np.isfinite(y)&target_stays_before(ts,'y_2s',phase_boundary(fold['valid']))
            prediction=model.predict(X[valid],thread_count=4);actual=np.clip(y[valid],*clip)
            rho=0. if prediction.std()==0 or actual.std()==0 else float(np.corrcoef(prediction,actual)[0,1])
            if len(actual)<VALID_ROWS:raise ValueError(f'Too few daily pairs on {day}')
            scores.append(rho)
            daily.append(dict(fold=fold['fold'],date=day,correlation=rho,n_pairs=int(valid.sum())))
        fold_means.append(float(np.mean(scores)))
        log(f'FULL {trial["name"]} fold {fold["fold"]}: {fold_means[-1]:.6f}')
    result=dict(name=trial['name'],stage='full',features=features,n_features=len(features),
                mean_daily_corr=float(np.mean([r['correlation'] for r in daily])),fold_means=fold_means,
                fit_rows=fit_rows,daily_scores=daily,seconds=time.perf_counter()-started)
    report=read_report();report['trials'].append(result);save_report(report)
    log(f'FULL {trial["name"]}: {result["mean_daily_corr"]:.6f} | {len(features)} features | {result["seconds"]:.1f}s')


def confirm():
    report=read_report();sample=[t for t in report['trials'] if t['stage']!='full']
    original=next(t for t in sample if t['name']=='original_7')
    candidates=sorted(sample,key=lambda t:t['mean_daily_corr'],reverse=True)
    chosen=[original]
    for trial in candidates:
        if trial['features'] not in [t['features'] for t in chosen]:chosen.append(trial)
        if len(chosen)==4:break
    for trial in chosen:full_evaluate(trial)
    report=read_report();full=[t for t in report['trials'] if t['stage']=='full']
    best=max(full,key=lambda t:t['mean_daily_corr']);report['selected']=best
    baseline=next(t for t in full if t['name']=='original_7')
    delta=np.array([row['correlation'] for row in best['daily_scores']])-np.array(
        [row['correlation'] for row in baseline['daily_scores']])
    report['comparison']=dict(absolute_gain=float(delta.mean()),
                              relative_gain_pct=float(100*delta.mean()/baseline['mean_daily_corr']),
                              improved_days=int((delta>0).sum()), validation_days=len(delta),
                              fold_gains=[a-b for a,b in zip(best['fold_means'],baseline['fold_means'])])
    report['fold_clips']={str(f['fold']):json.loads((CACHE/f"fold_{f['fold']}"/'clip.json').read_text()) for f in FOLDS}
    save_report(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','screen','interactions','refine','full'],required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    if args.stage=='prepare':prepare(args.workers)
    else:
        verify_observation_cache()
        if args.stage=='screen':screen()
        elif args.stage=='interactions':interactions()
        elif args.stage=='refine':refine()
        else:confirm()
