"""Repeat the SOL notebook's development-only selection and tuning workflow.

    POLARS_MAX_THREADS=2 .venv/bin/python src/short_horizon/run_sol_8s_research.py

Finalists are confirmed on all eligible validation rows. Test dates are rejected
by the underlying loader. Frozen notebook defaults and the adjacent JSON record
the measured result; this command intentionally starts a new seeded Optuna study.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from sol_8s_search import Search, BASE_PARAMS, REFERENCE_8S_FEATURES, prepare_observations


def choose_confirmed(search):
    """Prefer fewer inputs within the fixed 0.0003 correlation tolerance."""
    compact = [r for r in search.report['experiments'] if r['full'] and r['n_features'] <= 40]
    peak = max(r['mean_daily_corr'] for r in compact)
    best = min((r for r in compact if r['mean_daily_corr'] >= peak-.0003),
               key=lambda r: (r['n_features'], -r['mean_daily_corr']))
    baseline = next(r for r in search.report['experiments'] if r['name'] == 'original_full')
    reference = [(r['fold'], r['date'], r['n_pairs']) for r in baseline['daily_scores']]
    for result in compact:
        assert [(r['fold'], r['date'], r['n_pairs']) for r in result['daily_scores']] == reference, result['name']
    base = {r['date']: r['correlation'] for r in baseline['daily_scores']}
    delta = np.array([r['correlation']-base[r['date']] for r in best['daily_scores']])
    search.report['selected'] = best
    search.report['comparison'] = dict(
        absolute_gain=float(delta.mean()),
        relative_gain_pct=float(100*delta.mean()/baseline['mean_daily_corr']),
        improved_days=int((delta > 0).sum()), validation_days=len(delta),
        fold_gains=[a-b for a,b in zip(best['fold_means'],baseline['fold_means'])])
    search.save()
    return best


def confirm_parameters(search):
    complete = sorted((t for t in search.report['optuna'] if t['state'] == 'COMPLETE'),
                      key=lambda t: t['value'], reverse=True)[:3]
    for trial in complete:
        search.evaluate(f"parameter_trial_{trial['number']}_full",
                        search.report['screen_selected']['features'],
                        {**BASE_PARAMS, **trial['params']}, full=True)
    search.report['full_parameter_confirmations'] = [t['number'] for t in complete]
    return choose_confirmed(search)


def confirm_redundant_powers(search):
    best = search.report['selected']
    variants = []
    for label, features in [('selected',best['features']),
                            ('screen',search.report['screen_selected']['features'])]:
        compact = [f for f in features if f not in ('imbalance_cubic','imbalance_fifth')]
        if compact != features and compact not in [x[1] for x in variants]:
            variants.append((label,compact))
    for label,features in variants:
        search.evaluate(f'{label}_without_redundant_powers_full',features,best['params'],full=True)
    return choose_confirmed(search)



def confirm_hawkes_pruning(search):
    """Check whether added Hawkes signals allow dropping weak non-Hawkes inputs."""
    selected = max((r for r in search.report['experiments'] if r['full'] and r['n_features']<=40
                    and not r['name'].startswith('hawkes_preserved_drop_')),
                   key=lambda r:r['mean_daily_corr'])
    ranking = next(r for r in search.report['experiments'] if r['name']=='all_candidates')
    importance = dict(zip(ranking['features'], ranking['mean_abs_shap']))
    weak = sorted((f for f in selected['features'] if not f.startswith('hawkes_')),
                  key=lambda f: importance[f])
    checked = []
    for count in (2, 4):
        features = [f for f in selected['features'] if f not in weak[:count]]
        if len(features) < 10:
            continue
        result = search.evaluate(f'hawkes_preserved_drop_{count}_full', features,
                                 selected['params'], full=True)
        checked.append(dict(name=result['name'], dropped=weak[:count]))
    search.report['final_pruning'] = checked
    return choose_confirmed(search)



def confirm_reference_compact(search):
    """Check the compact BTC-inspired 8s structure at the selected parameters."""
    best = max((r for r in search.report['experiments'] if r['full'] and r['n_features']<=40),
               key=lambda r:r['mean_daily_corr'])
    result = search.evaluate('reference_8s_tuned_full', REFERENCE_8S_FEATURES,
                             best['params'], full=True)
    search.report['compact_reference_confirmation'] = result['name']
    return choose_confirmed(search)


def confirm_btc_8s_parameters(search):
    """Check the actual BTC 8s settings on SOL, without transferring fitted models."""
    peak = max((r for r in search.report['experiments'] if r['full'] and r['n_features'] <= 40
                and not r['name'].startswith('btc_8s_params_')),
               key=lambda r: r['mean_daily_corr'])
    compact = choose_confirmed(search)
    params = {**BASE_PARAMS, 'iterations': 600, 'learning_rate': .01592851657711025,
              'depth': 5, 'min_data_in_leaf': 640, 'l2_leaf_reg': 6.986052973989148,
              'random_strength': 1.0657073799240928, 'rsm': .8269293228705024}
    checked = []
    for label, result in [('peak', peak), ('compact', compact)]:
        if result['features'] in checked:
            continue
        search.evaluate(f'btc_8s_params_{label}_full', result['features'], params, full=True)
        checked.append(result['features'])
    search.report['btc_8s_parameter_confirmation'] = params
    return choose_confirmed(search)


def confirm_small_hawkes_additions(search):
    """Separate the strongest one/two Hawkes additions from the five-input screen."""
    anchor = choose_confirmed(search)
    ranking = next(r for r in search.report['experiments'] if r['name'] == 'all_candidates')
    order = sorted(zip(ranking['features'], ranking['mean_abs_shap']), key=lambda x: -x[1])
    additions = [f for f, _ in order if f.startswith('hawkes_') and f not in anchor['features']]
    checked = []
    for count in (1, 2):
        extra = additions[:count]
        if len(extra) != count or len(anchor['features']) + count > 40:
            continue
        result = search.evaluate(f'hawkes_add_{count}_full', anchor['features'] + extra,
                                 anchor['params'], full=True)
        checked.append(dict(name=result['name'], added=extra))
    search.report['small_hawkes_additions'] = checked
    return choose_confirmed(search)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials',type=int,default=20)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if args.trials < 3 or args.workers < 1:
        parser.error('Use at least three trials and one preprocessing worker')
    # Reuse checked SOL-only observations; prepare() joins fresh 8s labels.
    search = Search()
    search.prepare()
    search.screen()
    search.tune(search.report['screen_selected']['features'],n_trials=args.trials)
    search.confirm()
    confirm_parameters(search)
    confirm_redundant_powers(search)
    confirm_hawkes_pruning(search)
    confirm_reference_compact(search)
    confirm_btc_8s_parameters(search)
    best = confirm_small_hawkes_additions(search)
    search.report['orchestration_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    search.save()
    print(f"Selected {best['n_features']} inputs; full validation correlation {best['mean_daily_corr']:.6f}")


if __name__ == '__main__':
    main()
