"""Development-only 2s feature/parameter research; no test targets are read.

Observation-only 2s research caches may be reused after source/hash checks:
feature definitions are horizon-independent. Both Kalman columns are rebuilt
with the 2s notebook's q=.1. Labels, clipping and purging always use y_2s.
"""
import datetime as dt
import hashlib
import json
from pathlib import Path
import time
import platform
import catboost
import optuna

import numpy as np
import polars as pl
from catboost import CatBoostRegressor
from permutation_shap import permutation_interventional_shap
from experiments import expanding_folds, estimate_clip, target_stays_before
from btc_2s_features import CANDIDATE_FEATURES, BOOK_COLUMNS, build_feature_table
from kalman import filter_imbalance

ENVIRONMENT = dict(python=platform.python_version(), numpy=np.__version__, polars=pl.__version__,
                   catboost=catboost.__version__, optuna=optuna.__version__)
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
REPORT = ROOT / 'src/short_horizon/notebooks/btc/2s/btc_2_boost_v12_research.json'
FOLDS = expanding_folds('2025-09-15', '2026-07-14', 3, 30)
NAMES = list(CANDIDATE_FEATURES)
ORIGINAL_FEATURES = ['imbalance',
 'imbalance_kalman',
 'imbalance_residual',
 'volatility_60s_bps',
 'mid_change_rate_60s',
 'depth_imbalance_1',
 'microprice_offset_bps',
 'trade_vwap_gap_500ms_bps',
 'return_500ms_bps',
 'sampled_ofi_1s',
 'spot_imbalance_BTCUSDT_SPOT',
 'spot_basis_bps_BTCUSDC_SPOT',
 'spot_basis_bps_BTCFDUSD_SPOT',
 'imbalance_ETHUSDT_PERP',
 'imbalance_SOLUSDT_PERP',
 'imbalance_1000PEPEUSDT_PERP',
 'imbalance_change_500ms_ETHUSDT_PERP',
 'imbalance_change_500ms_SOLUSDT_PERP',
 'deviation_5s__imbalance',
 'deviation_5s__depth_imbalance_1',
 'deviation_5s__trade_vwap_gap_500ms_bps',
 'realized_vol_30s_bps',
 'depth_imbalance_2',
 'depth_imbalance_3',
 'depth_ring_2_4',
 'depth_divergence_1_11',
 'depth_change_500ms',
 'trade_flow_100ms',
 'vwap_gap_100ms_bps',
 'vwap_gap_2s_bps',
 'vwap_gap_5s_bps',
 'venue_imbalance_BTCUSDC_SPOT',
 'venue_imbalance_BTCUSD1_SPOT',
 'venue_return_500ms_bps_BTCUSD1_SPOT',
 'venue_return_500ms_bps_ETHUSD1_SPOT',
 'venue_imbalance_SOLUSDT_SPOT',
 'relative_return_eth_btc_2s_bps',
 'hawkes_count_imbalance_500ms',
 'hawkes_log_trade_rate_10000ms',
 'hawkes_signed_burst_100_2000ms',
 'hawkes_log_trade_rate_2000ms_ETHUSDT_PERP']
ORIGINAL_PARAMS = {'allow_writing_files': False,
 'depth': 6,
 'grow_policy': 'Depthwise',
 'iterations': 500,
 'l2_leaf_reg': 0.1449241238991687,
 'learning_rate': 0.016693279762358588,
 'loss_function': 'RMSE',
 'min_data_in_leaf': 83,
 'random_seed': 42,
 'random_strength': 1.8977710745066665,
 'rsm': 0.9862528132298237,
 'thread_count': 4,
 'use_best_model': False,
 'verbose': False}
REFERENCE_500MS_FEATURES = ['vwap_gap_100ms_bps',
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
 'hawkes_volume_imbalance_100ms']
REFERENCE_8S_FEATURES = ['imbalance',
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
 'depth_change_2s']
KALMAN = dict(q=.1, r=1., initial_variance=1., step_ms=500.)
BASE_PARAMS = dict(iterations=150, learning_rate=.05, depth=4, grow_policy='Depthwise',
                   min_data_in_leaf=100, l2_leaf_reg=1., loss_function='RMSE', random_seed=42,
                   thread_count=4, use_best_model=False, verbose=False, allow_writing_files=False)
SOURCE_FILES = ('btc_2s_search.py', 'btc_2s_features.py', 'research_features.py',
                'multitable_features.py', 'hawkes_features.py', 'kalman.py',
                'regime_features.py', 'book_activity_features.py', 'cross_asset_features.py', 'experiments.py',
                'permutation_shap.py')


def log(s):
    print(s, flush=True)


class Search:
    def __init__(self):
        self.code_hash = hashlib.sha256(b''.join((Path(__file__).parent/f).read_bytes() for f in SOURCE_FILES)
                                      + json.dumps(ENVIRONMENT, sort_keys=True).encode()).hexdigest()
        self.cache = DATA/'feature_search_btc_2s_v12'/self.code_hash[:12]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.report = dict(target='y_2s', instrument='BTCUSDT_PERP', code_hash=self.code_hash,
                           kalman_params=KALMAN, base_params=BASE_PARAMS, candidate_features=NAMES,
                           training_row_cap=500_000, screening_rows_per_day=10_000,
                           folds=FOLDS, environment=ENVIRONMENT, experiments=[], test_evaluated=False,
                           test_previously_observed=True, original_features=ORIGINAL_FEATURES,
                           original_params=ORIGINAL_PARAMS)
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
                bid, ask = (book[c].to_numpy().astype('float64') for c in ('bid_qty','ask_qty'))
                x = np.divide(bid-ask, bid+ask, out=np.zeros(len(bid)), where=(bid+ask)>0)
                smooth, residual = filter_imbalance(book['ts'].to_numpy(), x, **KALMAN)
                frame = frame.with_columns([pl.Series(f, v.astype('float32')) for f,v in
                    [('imbalance_kalman',smooth), ('imbalance_residual',residual)] if f in selected])
            return frame
        book = pl.read_parquet(DATA/'book/BTCUSDT_PERP'/f'{day}.parquet', columns=list(BOOK_COLUMNS))
        return build_feature_table(DATA, day, book, selected, kalman_params=KALMAN).with_columns(pl.exclude('ts').cast(pl.Float32))

    def day(self, day, selected, clip, boundary):
        frame = self.observations(day, selected).join(
            pl.read_parquet(DATA/'targets/BTCUSDT_PERP'/f'{day}.parquet', columns=['ts','y_2s']),
            on='ts', how='inner', validate='1:1').sort('ts')
        ts = frame['ts'].to_numpy(); X = frame.select(selected).to_numpy(); y = frame['y_2s'].to_numpy()
        valid = np.isfinite(X).all(axis=1) & np.isfinite(y) & target_stays_before(ts, 'y_2s', boundary)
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
            log('Reusing checked 2s training/validation samples')
            return
        clips = {str(f['fold']): estimate_clip(DATA,'BTCUSDT_PERP',f['train'],'y_2s') for f in FOLDS}
        pools = {}
        for f in FOLDS:
            for phase in ('train','valid'):
                key = (f['fold'],phase)
                pools[key] = dict(xs=[],ys=[],ts=[],counts=[],rng=np.random.default_rng(42 if phase=='train' else 42+f['fold']))
        # One pass through the observation cache; each fold gets its own target clip and boundary purge.
        for i,day in enumerate(days):
            frame = self.observations(day,NAMES).join(pl.read_parquet(DATA/'targets/BTCUSDT_PERP'/f'{day}.parquet',
                     columns=['ts','y_2s']),on='ts',how='inner',validate='1:1').sort('ts')
            X=frame.select(NAMES).to_numpy(); y=frame['y_2s'].to_numpy(); ts=frame['ts'].to_numpy()
            finite=np.isfinite(X).all(axis=1)&np.isfinite(y)
            for f in FOLDS:
                for phase in ('train','valid'):
                    if day not in f[phase]: continue
                    p=pools[(f['fold'],phase)]
                    index=np.flatnonzero(finite & target_stays_before(ts,'y_2s',boundary_ms(f[phase])))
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

    def model(self, fold_id, features, params):
        """Fitted model cache keyed by exact training/data/code/features/parameters."""
        if not self.report.get('data_signature'):
            raise ValueError('Call prepare() before fitting')
        key = hashlib.sha256(json.dumps(dict(features=list(features), params=params,
            data=self.report['data_signature'], code=self.code_hash), sort_keys=True).encode()).hexdigest()[:20]
        folder = self.cache/'models'/key
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f'fold_{fold_id}.cbm'
        model = CatBoostRegressor(**params)
        if path.exists():
            model.load_model(str(path))
        else:
            columns = [NAMES.index(f) for f in features]
            fold_folder = self.cache/f'fold_{fold_id}'
            X = np.load(fold_folder/'train_X.npy', mmap_mode='r')[:, columns]
            y = np.load(fold_folder/'train_y.npy', mmap_mode='r')
            model.fit(X, y)
            temporary = path.with_suffix('.tmp.cbm')
            model.save_model(str(temporary))
            temporary.replace(path)
        return model

    def evaluate(self, name, features, params=None, full=False, rank=False, trial=None):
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
            model=self.model(fold['fold'], features, params)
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
            log(f'{name}: {"full" if full else "screen"} fold {fold["fold"]} = {fold_means[-1]:.6f}')
            if trial is not None:
                import optuna
                trial.set_user_attr('fold_means', fold_means.copy())
                if len(fold_means) == 2:
                    trial.report(float(np.mean([r['correlation'] for r in daily])), step=0)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
        result={**key,'n_features':len(features),'mean_daily_corr':float(np.mean([d['correlation'] for d in daily])),
                'fold_means':fold_means,'daily_scores':daily,'seconds':time.perf_counter()-start}
        if rank:result['mean_abs_shap']=np.mean(importance,axis=0).tolist();result['fold_abs_shap']=importance
        if old is None:self.report['experiments'].append(result)
        else:self.report['experiments'][self.report['experiments'].index(old)] = result
        self.save();log(f'{name}: {result["mean_daily_corr"]:.6f}, {len(features)} features, {result["seconds"]:.1f}s')
        return result

    def screen(self):
        self.evaluate('original_41_screen_control', ORIGINAL_FEATURES)
        all_features=self.evaluate('all_candidates',NAMES,rank=True)
        order=np.argsort(-np.array(all_features['mean_abs_shap']))
        for count in (12,20,28,36,40):
            self.evaluate(f'shap_top_{count}',[NAMES[i] for i in order[:count]])
        self.evaluate('reference_8s',REFERENCE_8S_FEATURES)
        self.evaluate('reference_500ms',REFERENCE_500MS_FEATURES)
        for name, removed in [('without_kalman', {'imbalance_kalman'}),
                              ('without_vwap5s', {'vwap_gap_5s_bps'}),
                              ('without_both', {'imbalance_kalman','vwap_gap_5s_bps'})]:
            self.evaluate('original_'+name,[f for f in ORIGINAL_FEATURES if f not in removed])
        # The existing curated Hawkes set is an explicit comparator at the same screening parameters.
        best=self.choose_screen()
        compact=[f for f in best['features'] if f not in ('imbalance_cubic','imbalance_fifth')]
        if compact != best['features']:
            self.evaluate('compact_without_powers',compact)
        hawkes=[NAMES[i] for i in order if NAMES[i].startswith('hawkes') and NAMES[i] not in compact][:5]
        self.evaluate('compact_plus_hawkes',list(dict.fromkeys(compact+hawkes)))
        no_hawkes=[f for f in compact if not f.startswith('hawkes')]
        if no_hawkes != compact:self.evaluate('compact_without_hawkes',no_hawkes)
        best=self.choose_screen()
        # Greedy removal of six weakest inputs, keeping a removal only within 0.00015 correlation.
        rank={NAMES[i]: j for j,i in enumerate(order)}
        current=best
        for feature in sorted(current['features'],key=lambda f:rank[f],reverse=True)[:6]:
            result=self.evaluate('drop_'+feature,[f for f in current['features'] if f!=feature])
            if result['mean_daily_corr']>=current['mean_daily_corr']-.00015:current=result
        return self.choose_screen()

    def choose_screen(self):
        eligible=[r for r in self.report['experiments'] if not r['full']
                  and r['n_features']<=40 and r['params']==BASE_PARAMS]
        peak=max(r['mean_daily_corr'] for r in eligible)
        # Tight practical tolerance; not a statistical confidence interval.
        best=min((r for r in eligible if r['mean_daily_corr']>=peak-.0003),
                 key=lambda r:(r['n_features'],-r['mean_daily_corr']))
        self.report['screen_selected']=best;self.save()
        return best

    def tune(self, features, n_trials=15):
        study=optuna.create_study(direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=5),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5,n_warmup_steps=0))
        search_keys=('iterations','learning_rate','depth','min_data_in_leaf','l2_leaf_reg','random_strength','rsm')
        study.enqueue_trial({k:ORIGINAL_PARAMS[k] for k in search_keys})
        study.enqueue_trial(dict(iterations=300,learning_rate=.04,depth=5,min_data_in_leaf=200,
                                 l2_leaf_reg=3.,random_strength=1.,rsm=.9))
        def objective(t):
            p=dict(iterations=t.suggest_int('iterations',150,800,step=50),
                learning_rate=t.suggest_float('learning_rate',.012,.08,log=True),depth=t.suggest_int('depth',4,7),
                min_data_in_leaf=t.suggest_int('min_data_in_leaf',50,1500,log=True),
                l2_leaf_reg=t.suggest_float('l2_leaf_reg',.05,30.,log=True),
                random_strength=t.suggest_float('random_strength',.2,2.5),rsm=t.suggest_float('rsm',.65,1.))
            result=self.evaluate(f'optuna_{t.number}',features,{**BASE_PARAMS,**p},trial=t)
            t.set_user_attr('fold_means',result['fold_means'])
            return result['mean_daily_corr']
        def save_trials(study, trial):
            self.report['optuna']=[dict(number=t.number,state=t.state.name,value=t.value,params=t.params,
                                       fold_means=t.user_attrs.get('fold_means')) for t in study.trials]
            complete=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
            if complete:self.report['tuned_params']={**BASE_PARAMS,**study.best_params}
            self.save()
        study.optimize(objective,n_trials=n_trials,n_jobs=1,gc_after_trial=True,callbacks=[save_trials])
        return study

    def prepare_validation(self, features):
        """Observation-only cache for full-row comparisons. Existing source checks also apply here."""
        from run_btc_2s_feature_search import source_signature
        folder=self.cache/'validation_observations';folder.mkdir(exist_ok=True)
        for i, day in enumerate(d for f in FOLDS for d in f['valid']):
            path=folder/f'{day}.parquet';meta=path.with_suffix('.json')
            info=json.loads(meta.read_text()) if meta.exists() else {}
            if path.exists() and info.get('sources')==source_signature(day) and set(features)<=set(info.get('features',[])):
                continue
            frame=self.observations(day,features)
            frame.write_parquet(path,compression='zstd')
            meta.write_text(json.dumps(dict(sources=source_signature(day),features=list(features))))
            if (i+1)%15==0:log(f'Full validation observations: {i+1}/90')

    def confirm(self):
        selected=self.report['screen_selected']['features']
        order=next(r for r in self.report['experiments'] if r['name']=='all_candidates')
        ranked=[f for _,f in sorted(zip(order['mean_abs_shap'],NAMES),reverse=True)]
        # Best screening subset, the original set and the strongest alternative compact subset.
        alternatives=sorted((r for r in self.report['experiments'] if not r['full'] and r['params']==BASE_PARAMS
            and r['n_features']<=40 and r['features']!=selected),key=lambda r:r['mean_daily_corr'],reverse=True)
        alternative=alternatives[0]['features']
        smaller=[f for f in ranked if f in selected][:max(10,len(selected)-4)]
        trial_features=[selected,alternative,smaller]
        union=list(dict.fromkeys(ORIGINAL_FEATURES+[f for group in trial_features for f in group]))
        self.prepare_validation(union)
        self.evaluate('original_full',ORIGINAL_FEATURES,ORIGINAL_PARAMS,full=True)
        self.evaluate('compact_original_params_full',selected,ORIGINAL_PARAMS,full=True)
        self.evaluate('compact_tuned_full',selected,self.report['tuned_params'],full=True)
        if alternative!=selected:self.evaluate('alternative_tuned_full',alternative,self.report['tuned_params'],full=True)
        if smaller!=selected:self.evaluate('smaller_tuned_full',smaller,self.report['tuned_params'],full=True)
        compact=[r for r in self.report['experiments'] if r['full'] and r['n_features']<=40]
        peak=max(r['mean_daily_corr'] for r in compact)
        best=min((r for r in compact if r['mean_daily_corr']>=peak-.0003),key=lambda r:(r['n_features'],-r['mean_daily_corr']))
        self.report['selected']=best
        baseline=next(r for r in self.report['experiments'] if r['name']=='original_full')
        baseline_days={r['date']:r['correlation'] for r in baseline['daily_scores']}
        delta=np.array([r['correlation']-baseline_days[r['date']] for r in best['daily_scores']])
        self.report['comparison']=dict(absolute_gain=float(delta.mean()),
            relative_gain_pct=float(100*delta.mean()/baseline['mean_daily_corr']),improved_days=int((delta>0).sum()),
            validation_days=len(delta),fold_gains=[a-b for a,b in zip(best['fold_means'],baseline['fold_means'])])
        self.save();log(f"Selected {best['n_features']} inputs: {best['mean_daily_corr']:.6f}")
        return best


def boundary_ms(days):
    return int((dt.datetime.fromisoformat(days[-1]).replace(tzinfo=dt.timezone.utc)+dt.timedelta(days=1)).timestamp()*1000)


def correlation(p,y):
    if len(y)<10_000 or not np.isfinite(p).all():raise ValueError('Insufficient or invalid validation predictions')
    return 0. if np.std(p)==0 or np.std(y)==0 else float(np.corrcoef(p,y)[0,1])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','screen','tune','full'],required=True)
    args=parser.parse_args();search=Search()
    if args.stage=='prepare':search.prepare()
    elif args.stage=='screen':search.screen()
    elif args.stage=='tune':search.tune(search.report['screen_selected']['features'])
    else:search.confirm()
