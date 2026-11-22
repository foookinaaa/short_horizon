"""Repeat the 8s compact-set ablations and seeded Optuna study.

Run btc_8s_search.py --stage prepare and --stage screen first, then:
  POLARS_MAX_THREADS=2 .venv/bin/python src/short_horizon/refine_btc_8s.py
Finish with btc_8s_search.py --stage full. All research is development-only.
"""
import ast
import json
from pathlib import Path
from btc_8s_search import Search, NAMES, ROOT


def main():
    s=Search();base=s.report['screen_selected']['features']
    s.evaluate('compact_without_polynomials',[f for f in base if f not in ('imbalance_cubic','imbalance_fifth')])
    all_features=next(t for t in s.report['experiments'] if t['name']=='all_candidates')
    ranked=sorted(zip(all_features['mean_abs_shap'],NAMES),reverse=True)
    hawkes=[f for _,f in ranked if f.startswith('hawkes') and f not in base][:6]
    s.evaluate('compact_plus_hawkes',list(dict.fromkeys(base+hawkes)))
    for folder,name in [('2s','btc_2_boost_v12'),('500ms','btc_500_boost_v12')]:
     nb=json.loads((ROOT / f'src/short_horizon/notebooks/btc/{folder}/{name}.ipynb').read_text())
     tree=ast.parse(''.join(nb['cells'][1]['source']))
     features=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FEATURES' for t in n.targets))
     if len(features)>40:features=[f for _,f in ranked if f in features][:40]
     s.evaluate(f'reference_{folder}',features)
    best=max((t for t in s.report['experiments'] if t['n_features']<=40 and not t['full'] and t['params']==s.report['base_params']),key=lambda t:t['mean_daily_corr'])
    # Sequential removal of the eight weakest SHAP-ranked inputs. Retain a removal only if its score stays within .0002.
    current=best
    for f in [f for _,f in reversed(ranked) if f in best['features']][:8]:
     trial=s.evaluate('ablate_'+f,[x for x in current['features'] if x!=f])
     if trial['mean_daily_corr']>=current['mean_daily_corr']-.0002:current=trial
    eligible=[t for t in s.report['experiments'] if t['n_features']<=40 and not t['full'] and t['params']==s.report['base_params']]
    peak=max(t['mean_daily_corr'] for t in eligible)
    best=min((t for t in eligible if t['mean_daily_corr']>=peak-.0005),key=lambda t:(t['n_features'],-t['mean_daily_corr']))
    s.report['screen_selected']=best;s.save()
    print('SELECTED',best['name'],best['mean_daily_corr'],best['n_features'],flush=True)
    s.tune(best['features'])


def confirm(s):
    base=next(t for t in s.report['experiments'] if t['name']=='original_96')
    s.evaluate('original_full',base['features'],full=True)
    features=s.report['screen_selected']['features']
    # Reuse observation-only validation tables across these closely related subsets.
    # 90 days x about 24 float32 columns use roughly 1.5 GB; labels are still joined per fold.
    from functools import lru_cache
    original_observations=s.observations
    union=list(dict.fromkeys(features+['hawkes_count_imbalance_500ms_ETHUSDT_PERP']))
    @lru_cache(maxsize=90)
    def validation_observations(day):
     return original_observations(day,union)
    def reuse_observations(day,selected):
     if set(selected)<=set(union):return validation_observations(day).select('ts',*selected)
     return original_observations(day,selected)
    s.observations=reuse_observations
    s.evaluate('compact_default_full',features,full=True)
    s.evaluate('compact_tuned_full',features,s.report['tuned_params'],full=True)
    s.evaluate('tuned_without_polynomials_full',[f for f in features if f not in ('imbalance_cubic','imbalance_fifth')],s.report['tuned_params'],full=True)
    s.evaluate('tuned_with_eth_hawkes_full',list(dict.fromkeys(features+['hawkes_count_imbalance_500ms_ETHUSDT_PERP'])),s.report['tuned_params'],full=True)
    # Check whether further compression remains competitive after parameter tuning.
    rank=next(t for t in s.report['experiments'] if t['name']=='all_candidates')
    ordered=[f for _,f in sorted(zip(rank['mean_abs_shap'],rank['features']),reverse=True) if f in features]
    for count in (16,20):
     if count<len(features):
      s.evaluate(f'tuned_top_{count}_full',ordered[:count],s.report['tuned_params'],full=True)
      s.evaluate(f'tuned_top_{count}_no_powers_full',[f for f in ordered[:count] if f not in ('imbalance_cubic','imbalance_fifth')],s.report['tuned_params'],full=True)
    compact=[t for t in s.report['experiments'] if t['full'] and t['n_features']<=40]
    peak=max(t['mean_daily_corr'] for t in compact)
    best=min((t for t in compact if t['mean_daily_corr']>=peak-.0005),key=lambda t:(t['n_features'],-t['mean_daily_corr']))
    s.report['selected']=best
    original=next(t for t in s.report['experiments'] if t['name']=='original_full')
    import numpy as np
    by_date={d['date']:d['correlation'] for d in original['daily_scores']}
    delta=np.array([d['correlation']-by_date[d['date']] for d in best['daily_scores']])
    s.report['comparison']=dict(absolute_gain=float(delta.mean()),relative_gain_pct=float(100*delta.mean()/original['mean_daily_corr']),
     improved_days=int((delta>0).sum()),validation_days=len(delta),fold_gains=[a-b for a,b in zip(best['fold_means'],original['fold_means'])])
    s.save()
    s.observations = original_observations
    validation_observations.cache_clear()
    print('FINAL',best['name'],best['n_features'],best['mean_daily_corr'],flush=True)


if __name__ == '__main__':
    main()
