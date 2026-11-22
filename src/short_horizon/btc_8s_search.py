"""Development-only 8s feature/parameter research; no test targets are read.

Observation-only 2s research caches may be reused after source/hash checks:
feature definitions are horizon-independent. Both Kalman columns are rebuilt
with the 8s notebook's q=.01. Labels, clipping and purging always use y_8s.
"""
import datetime as dt
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
from catboost import CatBoostRegressor
from permutation_shap import permutation_interventional_shap
from experiments import expanding_folds, estimate_clip, target_stays_before
from btc_2s_features import CANDIDATE_FEATURES, BOOK_COLUMNS, build_feature_table
from kalman import filter_imbalance

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
REPORT = ROOT / 'src/short_horizon/notebooks/btc/8s/btc_8_boost_v11_research.json'
FOLDS = expanding_folds('2025-09-15', '2026-07-14', 3, 30)
NAMES = list(CANDIDATE_FEATURES)
ORIGINAL_FEATURES = ['imbalance',
 'imbalance_kalman',
 'imbalance_residual',
 'volatility_60s_bps',
 'mid_change_rate_60s',
 'depth_imbalance_1',
 'depth_imbalance_4',
 'depth_imbalance_5',
 'microprice_offset_bps',
 'trade_imbalance_500ms',
 'trade_imbalance_2s',
 'trade_pressure_500ms',
 'log_trade_notional_2s',
 'trade_vwap_gap_500ms_bps',
 'trade_imbalance_500ms_ETHUSDT_PERP',
 'return_100ms_bps',
 'return_500ms_bps',
 'sampled_ofi_1s',
 'spot_imbalance_BTCUSDT_SPOT',
 'spot_return_500ms_bps_BTCUSDT_SPOT',
 'spot_basis_bps_BTCUSDT_SPOT',
 'spot_basis_bps_BTCUSDC_SPOT',
 'spot_basis_bps_BTCFDUSD_SPOT',
 'stable_deviation_bps_USDCUSDT',
 'stable_deviation_bps_FDUSDUSDT',
 'imbalance_std_5s',
 'spread_bps',
 'log_total_qty',
 'imbalance_ETHUSDT_PERP',
 'imbalance_SOLUSDT_PERP',
 'imbalance_1000PEPEUSDT_PERP',
 'return_500ms_bps_ETHUSDT_PERP',
 'imbalance_change_500ms_ETHUSDT_PERP',
 'return_500ms_bps_SOLUSDT_PERP',
 'imbalance_change_500ms_SOLUSDT_PERP',
 'return_500ms_bps_1000PEPEUSDT_PERP',
 'imbalance_change_500ms_1000PEPEUSDT_PERP',
 'momentum_2s_bps',
 'momentum_5s_bps',
 'momentum_10s_bps',
 'return_lag_500ms_bps',
 'return_lag_1000ms_bps',
 'realized_vol_5s_bps',
 'realized_vol_30s_bps',
 'vol_ratio_5s_60s',
 'return_autocorr_5s',
 'return_autocorr_30s',
 'return_skew_30s',
 'return_efficiency_30s',
 'positive_return_fraction_5s',
 'log_mid_zscore_30s',
 'depth_imbalance_2',
 'depth_imbalance_3',
 'depth_imbalance_6',
 'depth_imbalance_8',
 'depth_imbalance_11',
 'depth_ring_2_4',
 'depth_ring_5_8',
 'depth_ring_9_11',
 'log_depth_1',
 'log_depth_4',
 'log_depth_11',
 'depth_share_1_11',
 'depth_share_4_11',
 'depth_divergence_1_11',
 'depth_change_500ms',
 'depth_change_2s',
 'liquidity_change_500ms',
 'spread_bps_research',
 'trade_flow_100ms',
 'trade_flow_1s',
 'trade_flow_5s',
 'vwap_gap_100ms_bps',
 'vwap_gap_2s_bps',
 'vwap_gap_5s_bps',
 'trade_count_imbalance_500ms',
 'trade_count_imbalance_2s',
 'log_trade_count_500ms',
 'log_trade_count_2s',
 'log_mean_trade_qty_2s',
 'largest_trade_imbalance_2s',
 'largest_trade_share_2s',
 'trade_flow_500ms_SOLUSDT_PERP',
 'trade_flow_500ms_1000PEPEUSDT_PERP',
 'trade_flow_2s_ETHUSDT_PERP',
 'return_corr_btc_eth_30s',
 'lead_corr_eth_btc_30s',
 'relative_return_eth_btc_2s_bps',
 'return_corr_btc_sol_30s',
 'lead_corr_sol_btc_30s',
 'relative_return_sol_btc_2s_bps',
 'depth_x_trade_pressure',
 'vwap_gap_x_imbalance',
 'microprice_x_return',
 'depth_x_vol_ratio',
 'vwap_gap_x_residual_proxy']
KALMAN = dict(q=.01, r=1., initial_variance=1., step_ms=500.)
BASE_PARAMS = dict(iterations=150, learning_rate=.05, depth=4, grow_policy='Depthwise',
                   min_data_in_leaf=100, l2_leaf_reg=1., loss_function='RMSE', random_seed=42,
                   thread_count=4, use_best_model=False, verbose=False, allow_writing_files=False)
SOURCE_FILES = ('btc_8s_search.py', 'btc_2s_features.py', 'research_features.py',
                'multitable_features.py', 'hawkes_features.py', 'kalman.py',
                'regime_features.py', 'book_activity_features.py', 'cross_asset_features.py', 'experiments.py',
                'permutation_shap.py', 'refine_btc_8s.py')


def log(s):
    print(s, flush=True)


class Search:
    def __init__(self):
        self.code_hash = hashlib.sha256(b''.join((Path(__file__).parent/f).read_bytes() for f in SOURCE_FILES)).hexdigest()
        self.cache = DATA/'feature_search_btc_8s'/self.code_hash[:12]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.report = dict(target='y_8s', instrument='BTCUSDT_PERP', code_hash=self.code_hash,
                           kalman_params=KALMAN, base_params=BASE_PARAMS, candidate_features=NAMES,
                           training_row_cap=500_000, screening_rows_per_day=10_000,
                           folds=FOLDS, experiments=[], test_evaluated=False)
        if REPORT.exists():
            previous = json.loads(REPORT.read_text())
            if previous['code_hash'] != self.code_hash:
                raise ValueError('Research code changed: archive the previous report before rerunning')
            self.report = previous
        self.models = {}

    def save(self):
        pending = REPORT.with_suffix('.json.tmp')
        pending.write_text(json.dumps(self.report, indent=2, allow_nan=False)+'\n')
        pending.replace(REPORT)

    def observations(self, day, selected):
        if day > '2026-07-14':
            raise ValueError('Search cannot read test dates')
        # This function verifies both causal feature code and all current/prior sources.
        from run_btc_2s_feature_search import CACHE, source_signature
        signature = source_signature(day)
        path = self.cache/'validation_observations'/f'{day}.parquet'
        meta = path.with_suffix('.json')
        if path.exists() and meta.exists():
            info = json.loads(meta.read_text())
            if info['sources'] == signature and set(selected) <= set(info['features']):
                return pl.read_parquet(path, columns=['ts', *selected])
        path = CACHE/'days'/f'{day}.parquet'
        meta = path.with_suffix('.json')
        if path.exists() and meta.exists() and json.loads(meta.read_text())['sources'] == signature:
            frame = pl.read_parquet(path, columns=['ts', *selected])
            if any(f in selected for f in ('imbalance_kalman', 'imbalance_residual')):
                book = pl.read_parquet(DATA/'book/BTCUSDT_PERP'/f'{day}.parquet', columns=['ts','bid_qty','ask_qty']).sort('ts')
                if not np.array_equal(book['ts'].to_numpy(), frame['ts'].to_numpy()):
                    raise ValueError('Observation cache timestamps differ from raw book')
                bid, ask = book['bid_qty'].to_numpy(), book['ask_qty'].to_numpy()
                x = np.divide(bid-ask, bid+ask, out=np.zeros(len(bid)), where=(bid+ask)>0)
                smooth, residual = filter_imbalance(book['ts'].to_numpy(), x, **KALMAN)
                frame = frame.with_columns([pl.Series(f, v.astype('float32')) for f,v in
                    [('imbalance_kalman',smooth), ('imbalance_residual',residual)] if f in selected])
            return frame
        book = pl.read_parquet(DATA/'book/BTCUSDT_PERP'/f'{day}.parquet', columns=list(BOOK_COLUMNS))
        return build_feature_table(DATA, day, book, selected, kalman_params=KALMAN).with_columns(pl.exclude('ts').cast(pl.Float32))

    def day(self, day, selected, clip, boundary):
        frame = self.observations(day, selected).join(
            pl.read_parquet(DATA/'targets/BTCUSDT_PERP'/f'{day}.parquet', columns=['ts','y_8s']),
            on='ts', how='inner', validate='1:1').sort('ts')
        ts = frame['ts'].to_numpy(); X = frame.select(selected).to_numpy(); y = frame['y_8s'].to_numpy()
        valid = np.isfinite(X).all(axis=1) & np.isfinite(y) & target_stays_before(ts, 'y_8s', boundary)
        return ts[valid], X[valid], np.clip(y[valid], *clip)

    def prepare(self):
        from run_btc_2s_feature_search import source_signature
        days = sorted(set(d for f in FOLDS for phase in ('train','valid') for d in f[phase]))
        signature = hashlib.sha256(json.dumps([source_signature(d) for d in days]).encode()).hexdigest()
        manifest = self.cache/'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text())['sources'] == signature:
            self.report['fold_clips'] = json.loads(manifest.read_text())['clips']
            self.report['data_signature'] = signature
            self.save()
            log('Reusing checked 8s training/validation samples')
            return
        clips = {str(f['fold']): estimate_clip(DATA,'BTCUSDT_PERP',f['train'],'y_8s') for f in FOLDS}
        pools = {}
        for f in FOLDS:
            for phase in ('train','valid'):
                key = (f['fold'],phase)
                pools[key] = dict(xs=[],ys=[],ts=[],counts=[],rng=np.random.default_rng(42 if phase=='train' else 42+f['fold']))
        # One pass through the observation cache; each fold gets its own target clip and boundary purge.
        for i,day in enumerate(days):
            frame = self.observations(day,NAMES).join(pl.read_parquet(DATA/'targets/BTCUSDT_PERP'/f'{day}.parquet',
                     columns=['ts','y_8s']),on='ts',how='inner',validate='1:1').sort('ts')
            X=frame.select(NAMES).to_numpy(); y=frame['y_8s'].to_numpy(); ts=frame['ts'].to_numpy()
            finite=np.isfinite(X).all(axis=1)&np.isfinite(y)
            for f in FOLDS:
                for phase in ('train','valid'):
                    if day not in f[phase]: continue
                    p=pools[(f['fold'],phase)]
                    index=np.flatnonzero(finite & target_stays_before(ts,'y_8s',boundary_ms(f[phase])))
                    cap=500_000//len(f[phase]) if phase=='train' else 10_000
                    if len(index)>cap:index=np.sort(p['rng'].choice(index,size=cap,replace=False))
                    p['xs'].append(X[index]);p['ys'].append(np.clip(y[index],*clips[str(f['fold'])]));p['ts'].append(ts[index]);p['counts'].append(len(index))
            if (i+1)%20==0:log(f'Prepared observations {i+1}/{len(days)}')
        for (fold,phase),p in pools.items():
            folder=self.cache/f'fold_{fold}';folder.mkdir(exist_ok=True)
            for label,key in [('X','xs'),('y','ys'),('ts','ts')]:np.save(folder/f'{phase}_{label}.npy',np.concatenate(p[key]))
            np.save(folder/f'{phase}_counts.npy',np.array(p['counts']))
        manifest.write_text(json.dumps(dict(sources=signature, clips=clips)))
        if self.report.get('data_signature') != signature:
            self.report['experiments'] = []
            for key in ('screen_selected', 'selected', 'tuned_params', 'optuna', 'comparison'):
                self.report.pop(key, None)
        self.report['fold_clips']=clips;self.report['data_signature']=signature;self.save()

    def evaluate(self, name, features, params=None, full=False, rank=False):
        params=BASE_PARAMS if params is None else params
        if not (self.cache/'manifest.json').exists():
            raise ValueError('Run prepare() before evaluating models')
        key=dict(name=name,features=list(features),params=params,full=full,
                 data_signature=self.report.get('data_signature'))
        old=next((r for r in self.report['experiments'] if all(r.get(k)==v for k,v in key.items())),None)
        if old is not None and not rank:return old
        start=time.perf_counter();daily=[];importance=[];fold_means=[]
        columns=[NAMES.index(f) for f in features]
        for fold in FOLDS:
            folder=self.cache/f"fold_{fold['fold']}"
            X=np.load(folder/'train_X.npy',mmap_mode='r')[:,columns];y=np.load(folder/'train_y.npy')
            model=CatBoostRegressor(**params);model.fit(X,y)
            valid=np.load(folder/'valid_X.npy',mmap_mode='r')[:,columns]
            if rank:
                idx=np.linspace(0,len(valid)-1,120,dtype=int)
                background=X[np.linspace(0,len(X)-1,16,dtype=int)]
                predict=lambda a: model.predict(a,thread_count=4)
                shap,expected=permutation_interventional_shap(predict,valid[idx],background,permutation_pairs=8,seed=42+fold['fold'])
                importance.append(np.abs(shap).mean(axis=0).tolist())
            scores=[]
            if full:
                for day in fold['valid']:
                    ts,v,actual=self.day(day,features,self.report['fold_clips'][str(fold['fold'])],boundary_ms(fold['valid']))
                    rho=correlation(model.predict(v,thread_count=4),actual)
                    scores.append(rho);daily.append(dict(fold=fold['fold'],date=day,correlation=rho,n_pairs=len(actual)))
                self.models[fold['fold']]=model
            else:
                prediction=model.predict(valid,thread_count=4);actual=np.load(folder/'valid_y.npy');offset=0
                for day,count in zip(fold['valid'],np.load(folder/'valid_counts.npy')):
                    end=offset+int(count)
                    rho=correlation(prediction[offset:end],actual[offset:end]);offset=end
                    scores.append(rho);daily.append(dict(fold=fold['fold'],date=day,correlation=rho,n_pairs=int(count)))
            fold_means.append(float(np.mean(scores)))
            if full:log(f'{name}: full fold {fold["fold"]} = {fold_means[-1]:.6f}')
        result={**key,'n_features':len(features),'mean_daily_corr':float(np.mean([d['correlation'] for d in daily])),
                'fold_means':fold_means,'daily_scores':daily,'seconds':time.perf_counter()-start}
        if rank:result['mean_abs_shap']=np.mean(importance,axis=0).tolist();result['fold_abs_shap']=importance
        if old is None:self.report['experiments'].append(result)
        self.save();log(f'{name}: {result["mean_daily_corr"]:.6f}, {len(features)} features, {result["seconds"]:.1f}s')
        return result

    def screen(self, baseline):
        self.evaluate('original_96',baseline)
        all_features=self.evaluate('all_candidates',NAMES,rank=True)
        order=np.argsort(-np.array(all_features['mean_abs_shap']))
        for n in (12,20,28,36,40):self.evaluate(f'shap_top_{n}',[NAMES[i] for i in order[:n]])
        eligible=[r for r in self.report['experiments'] if r['n_features']<=40 and not r['full'] and r['params']==BASE_PARAMS]
        peak=max(r['mean_daily_corr'] for r in eligible)
        best=min((r for r in eligible if r['mean_daily_corr']>=peak-.0005),key=lambda r:r['n_features'])
        self.report['screen_selected']=best;self.save();return best

    def tune(self, features, n_trials=15):
        import optuna
        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=7))
        initial={k:BASE_PARAMS[k] for k in ('iterations','learning_rate','depth','min_data_in_leaf','l2_leaf_reg')}
        study.enqueue_trial({**initial,'random_strength':1.,'rsm':1.})
        def objective(t):
            p=dict(iterations=t.suggest_int('iterations',100,650,step=50),
                learning_rate=t.suggest_float('learning_rate',.015,.12,log=True),depth=t.suggest_int('depth',3,6),
                min_data_in_leaf=t.suggest_int('min_data_in_leaf',50,1000,log=True),
                l2_leaf_reg=t.suggest_float('l2_leaf_reg',.3,40.,log=True),
                random_strength=t.suggest_float('random_strength',0.,2.),rsm=t.suggest_float('rsm',.65,1.))
            result=self.evaluate(f'optuna_{t.number}',features,{**BASE_PARAMS,**p})
            t.set_user_attr('fold_means',result['fold_means'])
            return result['mean_daily_corr']
        study.optimize(objective,n_trials=n_trials,n_jobs=1,gc_after_trial=True)
        self.report['optuna']=[dict(number=t.number,value=t.value,params=t.params) for t in study.trials]
        self.report['tuned_params']={**BASE_PARAMS,**study.best_params};self.save();return study


def boundary_ms(days):
    return int((dt.datetime.fromisoformat(days[-1]).replace(tzinfo=dt.timezone.utc)+dt.timedelta(days=1)).timestamp()*1000)


def correlation(p,y):
    if len(y)<10_000 or not np.isfinite(p).all():raise ValueError('Insufficient or invalid validation predictions')
    return 0. if np.std(p)==0 or np.std(y)==0 else float(np.corrcoef(p,y)[0,1])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','screen','tune','full'],required=True)
    args=parser.parse_args();s=Search()
    if args.stage=='prepare':s.prepare()
    elif args.stage=='screen':s.screen(ORIGINAL_FEATURES)
    elif args.stage=='tune':s.tune(s.report['screen_selected']['features'])
    else:
        from refine_btc_8s import confirm
        confirm(s)
