"""Resumable, all-target feature and training research.

prepare builds observation-only, hash-checked caches; screen uses only the
three pre-July folds. confirm consumes a frozen selection and records the
previously observed July--September comparison. No automatic config promotion.

  python src/short_horizon/run_quality_research.py --stage prepare
  python src/short_horizon/run_quality_research.py --stage screen
  python src/short_horizon/run_quality_research.py --stage confirm
"""
import argparse
from copy import deepcopy
import datetime as dt
import hashlib
import importlib
import importlib.metadata
import json
import pickle
from pathlib import Path
import time

import numpy as np
import polars as pl
from catboost import CatBoostRegressor

from common import HORIZONS, TARGET_INSTRUMENTS, load_clip
from experiments import (DayBatch, HORIZON_MS, day_range, estimate_clip,
                         expanding_folds, fit_model, target_stays_before)
from kalman import filter_imbalance
from model_v1 import BOOK_COLUMNS, build_market_features
from model_v1_config import model_config_for
from quality_features import feature_groups, build_quality_features
from quality_models import fit_variant
from quality_scoring import correlation, paired_summary, score_day

ROOT = Path(__file__).resolve().parents[2]
FOLDS = expanding_folds('2025-09-15', '2026-07-14', 3, 30)
SEEDS = (42, 2026, 7)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def boundary(day):
    return int((dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc)
                +dt.timedelta(days=1)).timestamp()*1000)


def fingerprint(root, instrument, day):
    previous = str(dt.date.fromisoformat(day)-dt.timedelta(days=1))
    records = []
    for date in (previous, day):
        for kind in ('book', 'bbo', 'trades'):
            for p in sorted((root/kind).glob(f'*/{date}.parquet')):
                s = p.stat()
                records.append((str(p.relative_to(root)), s.st_size, s.st_mtime_ns))
        p = root/'stable'/f'{date}.parquet'
        if p.exists():
            s = p.stat(); records.append((str(p.relative_to(root)), s.st_size, s.st_mtime_ns))
    p = root/'meta/daily.parquet'
    if p.exists():
        s = p.stat(); records.append((str(p.relative_to(root)), s.st_size, s.st_mtime_ns))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def family(name):
    if name.startswith('q2_'):
        return 'new'
    if name.startswith('hawkes_'):
        return 'hawkes'
    if name.startswith(('spot_', 'venue_', 'quote_basis_')):
        return 'venues'
    if name.endswith(tuple('_'+m for m in TARGET_INSTRUMENTS)) or name.startswith('relative_return_'):
        return 'cross'
    if 'depth' in name or name.startswith('liquidity_'):
        return 'depth'
    if 'vol' in name or name == 'mid_change_rate_60s':
        return 'regime'
    if name.startswith(('trade_', 'vwap_')):
        return 'trades'
    if name.startswith(('deviation_', 'mean_', 'lag_', 'std_')):
        return 'history'
    return 'core'


class Research:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.data_dir).resolve()
        # Include all feature dependencies, configuration and runner logic.
        files = sorted(Path(__file__).parent.glob('*.py'))
        digest = hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in files))
        digest.update(json.dumps(dict(blocks=args.blocks, root=str(self.root)), sort_keys=True).encode())
        versions = {name: importlib.metadata.version(name) for name in ('numpy', 'polars', 'catboost', 'scipy')}
        try:
            versions['lightgbm'] = importlib.metadata.version('lightgbm')
        except importlib.metadata.PackageNotFoundError:
            pass
        digest.update(json.dumps(versions, sort_keys=True).encode())
        self.code_hash = digest.hexdigest()
        self.cache = self.root/'quality_research'/self.code_hash[:12]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.path = self.cache/'report.json'
        self.report = json.loads(self.path.read_text()) if self.path.exists() else dict(
            code_hash=self.code_hash, blocks=args.blocks, folds=FOLDS, experiments=[],
            environment=versions,
            confirmation_period_previously_observed=True, target_score=.25,
            reported_baseline=.230056, selected={})
        self.clips = {}

    def save(self):
        write_json(self.path, self.report)

    def legacy_observations(self, instrument, day, names):
        """Reuse only caches whose original code and source checks still pass."""
        if self.root != (ROOT/'data').resolve() or day > '2026-07-14':
            return None
        if instrument == 'BTCUSDT_PERP':
            module = importlib.import_module('run_btc_2s_feature_search')
            path = module.CACHE/'days'/f'{day}.parquet'
        else:
            asset = {'ETHUSDT_PERP': 'eth', 'SOLUSDT_PERP': 'sol', '1000PEPEUSDT_PERP': 'pepe'}[instrument]
            module = importlib.import_module(f'{asset}_500ms_search')
            code = hashlib.sha256(b''.join((Path(__file__).parent/f).read_bytes() for f in module.SOURCE_FILES)
                                  +json.dumps(module.ENVIRONMENT, sort_keys=True).encode()).hexdigest()
            path = self.root/f'feature_search_{asset}_500ms'/code[:12]/'observations'/f'{day}.parquet'
        meta = path.with_suffix('.json')
        if not path.exists() or not meta.exists():
            return None
        if json.loads(meta.read_text())['sources'] != module.source_signature(day):
            return None
        if not set(names) <= set(pl.read_parquet_schema(path)):
            return None
        return pl.read_parquet(path, columns=['ts', *names])

    def observe(self, instrument, day, allow_confirmation=False):
        if day > '2026-07-14' and not allow_confirmation:
            raise ValueError('Development observations cannot access the confirmation period')
        if day > '2026-09-14':
            raise ValueError('No test-period access')
        path = self.cache/'observations'/instrument/f'{day}.parquet'
        meta = path.with_suffix('.json')
        signature = fingerprint(self.root, instrument, day)
        if path.exists() and meta.exists() and json.loads(meta.read_text())['sources'] == signature:
            return path
        configs = {h: model_config_for(instrument, h) for h in HORIZONS}
        names = tuple(dict.fromkeys(n for c in configs.values() for n in c['features']))
        book = pl.read_parquet(self.root/'book'/instrument/f'{day}.parquet', columns=list(BOOK_COLUMNS)).sort('ts')
        frame = self.legacy_observations(instrument, day, names)
        if frame is None:
            frame = build_market_features(self.root, instrument, day, book, names, config=configs['y_500ms'])
        elif not np.array_equal(frame['ts'].to_numpy(), book['ts'].to_numpy()):
            raise ValueError('Legacy observations differ from raw book timestamps')
        for h, config in configs.items():
            if 'imbalance_residual' in names or 'imbalance_kalman' in names:
                bid, ask = (book[c].to_numpy() for c in ('bid_qty', 'ask_qty'))
                imb = np.divide(bid-ask, bid+ask, out=np.zeros(len(bid)), where=bid+ask > 0)
                smooth, residual = filter_imbalance(book['ts'].to_numpy(), imb, **config['kalman_params'])
                frame = frame.with_columns(pl.Series(f'imbalance_residual__{h}', residual),
                                           pl.Series(f'imbalance_kalman__{h}', smooth))
        groups = feature_groups(instrument)
        selected = tuple(n for block in self.args.blocks for n in groups[block])
        if selected:
            frame = frame.join(build_quality_features(self.root, instrument, day, book, selected),
                               on='ts', how='left', validate='1:1')
            probabilities = [n for n in selected if n.startswith(
                ('q2_move_probability_', 'q2_imbalance_x_probability_'))]
            for h in ('y_2s', 'y_8s'):
                if probabilities:
                    table = build_quality_features(self.root, instrument, day, book, probabilities,
                                                   horizon_ms=HORIZON_MS[h])
                    table = table.rename({n: f'{n}__{h}' for n in probabilities})
                    frame = frame.join(table, on='ts', how='left', validate='1:1')
        frame = frame.with_columns(pl.exclude('ts').cast(pl.Float32))
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix('.tmp.parquet')
        frame.write_parquet(pending, compression='zstd')
        pending.replace(path)
        write_json(meta, dict(sources=signature, features=frame.columns, rows=frame.height))
        return path

    def frame(self, instrument, horizon, day, features, allow_confirmation=False):
        path = self.observe(instrument, day, allow_confirmation)
        aliases = {n: f'{n}__{horizon}' if (n in ('imbalance_residual', 'imbalance_kalman')
                   or (horizon != 'y_500ms' and n.startswith(
                       ('q2_move_probability_', 'q2_imbalance_x_probability_')))) else n
                   for n in features}
        columns = list(dict.fromkeys(['ts', *aliases.values()]))
        frame = pl.read_parquet(path, columns=list(dict.fromkeys(columns)))
        return frame.select('ts', *[pl.col(aliases[n]).alias(n) for n in features])

    def pool(self, instrument, horizon, days, features, cap, seed):
        """Common deterministic row samples, independent of selected features."""
        requested = list(features)
        all_names = list(dict.fromkeys([n for h in HORIZONS for n in model_config_for(instrument, h)['features']]
                                      +[n for block in self.args.blocks for n in feature_groups(instrument)[block]]))
        cacheable = cap == 500_000
        features = all_names if cacheable else requested
        stamps = []
        for day in days:
            path = self.root/'targets'/instrument/f'{day}.parquet'; stat = path.stat()
            stamps.append((day, stat.st_size, stat.st_mtime_ns, fingerprint(self.root, instrument, day)))
        token = hashlib.sha256(json.dumps(dict(instrument=instrument, horizon=horizon,
            days=stamps, cap=cap, seed=seed, features=features), sort_keys=True).encode()).hexdigest()[:24]
        folder = self.cache/'pools'/token
        if cacheable and (folder/'complete.json').exists():
            info = json.loads((folder/'complete.json').read_text())
            X = np.load(folder/'X.npy', mmap_mode='r')
            y = np.load(folder/'y.npy', mmap_mode='r')
            columns = [features.index(n) for n in requested]
            self.clips[(instrument, horizon, tuple(days))] = info['clip']
            return X[:, columns], y, info['sizes']
        rng = np.random.default_rng(seed)
        xs, ys, sizes = [], [], []
        per_day = cap//len(days)
        if per_day < 2:
            raise ValueError('Training cap must allow two rows per day')
        clip_key = (instrument, horizon, tuple(days))
        if clip_key not in self.clips:
            self.clips[clip_key] = estimate_clip(self.root, instrument, days, horizon)
        clip = self.clips[clip_key]
        for day in days:
            mask_names = model_config_for(instrument, horizon)['features']
            load_names = list(dict.fromkeys([*features, *mask_names]))
            frame = self.frame(instrument, horizon, day, load_names)
            target = pl.read_parquet(self.root/'targets'/instrument/f'{day}.parquet', columns=['ts', horizon])
            frame = frame.join(target, on='ts', how='inner', validate='1:1')
            y = frame[horizon].to_numpy()
            good = np.isfinite(y) & target_stays_before(frame['ts'].to_numpy(), horizon, boundary(days[-1]))
            good &= np.isfinite(frame.select(mask_names).to_numpy()).all(axis=1)
            index = np.flatnonzero(good)
            if len(index) > per_day:
                index = np.sort(rng.choice(index, per_day, replace=False))
            X = frame.select(features).to_numpy()[index]
            # A single fallback policy prevents feature removal from changing
            # training rows. Official scoring still includes missing predictions.
            xs.append(np.nan_to_num(X, nan=0., posinf=0., neginf=0.))
            ys.append(np.clip(y[index], *clip))
            sizes.append(len(index))
        X, y = np.concatenate(xs), np.concatenate(ys)
        if cacheable:
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder/'X.npy', X)
            np.save(folder/'y.npy', y)
            write_json(folder/'complete.json', dict(sizes=sizes, features=features, clip=clip))
            X = X[:, [features.index(n) for n in requested]]
        return X, y, sizes

    def evaluate(self, instrument, horizon, features, variant='rmse', cap=500_000,
                 seed=42, full=False, confirmation=False, metric_clips=None):
        configuration = model_config_for(instrument, horizon)
        params = dict(configuration['catboost_params'], random_seed=seed, thread_count=self.args.threads)
        key = dict(instrument=instrument, horizon=horizon, features=list(features), variant=variant,
                   cap=cap, seed=seed, full=full, confirmation=confirmation, params=params,
                   screen_rows=None if full or confirmation else self.args.screen_rows)
        if metric_clips is not None:
            metric_clips = {str(f): tuple(bounds) for f, bounds in metric_clips.items()}
            key['metric_clips'] = {str(f): list(bounds) for f, bounds in metric_clips.items()}
        token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        # Targets are deliberately excluded from observation caches, but are
        # included in the result signature so changed labels invalidate fits.
        periods = [dict(fold=0, train=day_range('2025-09-15', '2026-07-14'),
                        valid=day_range('2026-07-15', '2026-09-14'))] if confirmation else FOLDS
        stamps = []
        for day in sorted({d for f in periods for phase in ('train', 'valid') for d in f[phase]}):
            p = self.root/'targets'/instrument/f'{day}.parquet'; s = p.stat()
            stamps.append((day, s.st_size, s.st_mtime_ns, fingerprint(self.root, instrument, day)))
        metric_path = self.root/'meta/target_clip.parquet'
        metric_version = metric_path.stat()
        signature = hashlib.sha256(json.dumps([stamps, metric_version.st_size,
                                               metric_version.st_mtime_ns]).encode()).hexdigest()
        existing = next((r for r in self.report['experiments'] if r['id'] == token
                         and r['data_signature'] == signature), None)
        if existing:
            return existing
        start = time.perf_counter()
        daily = []
        official_clip = load_clip(self.root)[instrument, horizon]
        for fold in periods:
            checkpoint = self.cache/'checkpoints'/token/f"fold_{fold['fold']}.json"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                if saved['data_signature'] == signature:
                    daily.extend(saved['daily_scores'])
                    print(f'Reused scored fold {fold["fold"]}: {instrument} {horizon} {variant}', flush=True)
                    continue
            model_key = {k: v for k, v in key.items() if k not in ('full', 'screen_rows', 'metric_clips')}
            model_token = hashlib.sha256(json.dumps(model_key, sort_keys=True).encode()).hexdigest()[:20]
            model_path = self.cache/'models'/signature/model_token/f"fold_{fold['fold']}.pkl"
            if model_path.exists():
                # These are our own versioned local checkpoints, never a user-
                # supplied pickle or a downloaded artifact.
                with model_path.open('rb') as stream:
                    model, training_clip = pickle.load(stream)
            else:
                X, y, sizes = self.pool(instrument, horizon, fold['train'], features, cap, seed)
                training_clip = self.clips[(instrument, horizon, tuple(fold['train']))]
                offsets = np.r_[0, np.cumsum(sizes)]
                batches = [DayBatch(day, np.arange(sizes[i]), X[offsets[i]:offsets[i+1]],
                                    y[offsets[i]:offsets[i+1]]) for i, day in enumerate(fold['train'])]
                model, _ = fit_variant(batches, len(sizes), params, variant, cap, seed)
                model_path.parent.mkdir(parents=True, exist_ok=True)
                pending = model_path.with_suffix('.tmp')
                with pending.open('wb') as stream:
                    pickle.dump((model, training_clip), stream)
                pending.replace(model_path)
                del X, y, batches
            metric_clip = official_clip if confirmation else training_clip
            if metric_clips is not None:
                metric_clip = metric_clips[str(fold['fold'])]
            rng = np.random.default_rng(42+fold['fold'])
            for day in fold['valid']:
                frame = self.frame(instrument, horizon, day, features, confirmation)
                target = pl.read_parquet(self.root/'targets'/instrument/f'{day}.parquet', columns=['ts', horizon])
                if full or confirmation:
                    X = frame.select(features).to_numpy()
                    finite = np.isfinite(X).all(axis=1)
                    p = np.zeros(len(X))
                    if finite.any():
                        p[finite] = model.predict(X[finite])
                    row = score_day(day, target, horizon, frame['ts'].to_numpy(), p, metric_clip)
                    out = self.cache/'predictions'/token/f"fold_{fold['fold']}"/f'{day}.parquet'
                    out.parent.mkdir(parents=True, exist_ok=True)
                    pl.DataFrame({'ts': frame['ts'], 'prediction': p}).write_parquet(out)
                else:
                    joined = frame.join(target, on='ts', how='inner', validate='1:1')
                    valid = np.flatnonzero(np.isfinite(joined[horizon].to_numpy()))
                    if len(valid) > self.args.screen_rows:
                        valid = np.sort(rng.choice(valid, self.args.screen_rows, replace=False))
                    X = joined.select(features).to_numpy()[valid]
                    p = model.predict(np.nan_to_num(X, nan=0., posinf=0., neginf=0.))
                    row = dict(date=day, correlation=correlation(p, np.clip(joined[horizon].to_numpy()[valid],
                                                                                  *metric_clip)), n_pairs=len(valid))
                row['fold'] = fold['fold']
                daily.append(row)
            scores = [r['correlation'] for r in daily if r['fold'] == fold['fold']]
            print(f'{instrument} {horizon} {variant} {len(features)} features {cap} rows seed {seed} '
                  f'fold {fold["fold"]}: {np.mean(scores):.6f}', flush=True)
            write_json(checkpoint, dict(data_signature=signature,
                daily_scores=[r for r in daily if r['fold'] == fold['fold']]))
        result = dict(id=token, **key, data_signature=signature, daily_scores=daily,
                      mean_daily_corr=float(np.mean([r['correlation'] for r in daily])),
                      seconds=time.perf_counter()-start)
        self.report['experiments'].append(result)
        self.save()
        return result

    def screen(self, instrument, horizon):
        names = list(model_config_for(instrument, horizon)['features'])
        baseline = self.evaluate(instrument, horizon, names)
        candidates = [baseline]
        # First establish removal effects with all training settings fixed.
        for group in sorted({family(n) for n in names}-{'core'}):
            reduced = [n for n in names if family(n) != group]
            candidates.append(self.evaluate(instrument, horizon, reduced))
        current = max(candidates, key=lambda r: (r['mean_daily_corr'], -len(r['features'])))
        names = current['features']
        for block in self.args.blocks:
            augmented = list(dict.fromkeys([*names, *feature_groups(instrument)[block]]))
            result = self.evaluate(instrument, horizon, augmented)
            candidates.append(result)
            comparison = paired_summary(result['daily_scores'], current['daily_scores'])
            if comparison['mean_gain'] > 0 and min(comparison['fold_gains']) >= 0:
                current, names = result, augmented
        # Backward elimination is based on native tree importance only as an
        # ordering heuristic; each removal still requires retraining.
        X, y, _ = self.pool(instrument, horizon, FOLDS[-1]['train'], names, 500_000, 42)
        ranker = CatBoostRegressor(**dict(model_config_for(instrument, horizon)['catboost_params'],
                                          thread_count=self.args.threads)).fit(X, y)
        ordered = [names[i] for i in np.argsort(ranker.feature_importances_)[:self.args.prune_candidates]]
        del X, y, ranker
        for name in ordered:
            reduced = [n for n in names if n != name]
            result = self.evaluate(instrument, horizon, reduced)
            candidates.append(result)
            comparison = paired_summary(result['daily_scores'], current['daily_scores'])
            if comparison['mean_gain'] >= 0 and min(comparison['fold_gains']) >= 0:
                current, names = result, reduced
        # Separate data-size, objective and architecture experiments.
        sizes = [self.evaluate(instrument, horizon, names, cap=cap) for cap in self.args.row_caps]
        candidates.extend(sizes)
        objectives = []
        for variant in self.args.variants:
            objectives.append(self.evaluate(instrument, horizon, names, variant=variant))
        candidates.extend(objectives)
        best_size = max(sizes, key=lambda r: r['mean_daily_corr'])
        if objectives and best_size['cap'] != 500_000:
            best_objective = max(objectives, key=lambda r: r['mean_daily_corr'])
            candidates.append(self.evaluate(instrument, horizon, names,
                variant=best_objective['variant'], cap=best_size['cap']))
        # Confirmation candidates must win on full rows, multiple seeds and folds.
        controls = []
        for seed in self.args.seeds:
            controls.append(self.evaluate(instrument, horizon, baseline['features'], seed=seed, full=True))
        chosen, chosen_gains, chosen_results = baseline, [], controls
        best_mean = float(np.mean([r['mean_daily_corr'] for r in controls]))
        shortlist = []
        for result in sorted(candidates, key=lambda r: (r['mean_daily_corr'], -len(r['features'])), reverse=True):
            identity = (tuple(result['features']), result['variant'], result['cap'])
            if identity not in [(tuple(r['features']), r['variant'], r['cap']) for r in shortlist]:
                shortlist.append(result)
            if len(shortlist) == 3:
                break
        for candidate in shortlist:
            results = [self.evaluate(instrument, horizon, candidate['features'], variant=candidate['variant'],
                                      cap=candidate['cap'], seed=seed, full=True) for seed in self.args.seeds]
            gains = [paired_summary(a['daily_scores'], b['daily_scores']) for a, b in zip(results, controls)]
            mean = float(np.mean([r['mean_daily_corr'] for r in results]))
            accepted = (mean > best_mean
                        and all(g['mean_gain'] >= 0 and min(g['fold_gains']) >= 0 for g in gains))
            if accepted:
                chosen, chosen_gains, chosen_results, best_mean = candidate, gains, results, mean
        self.report['selected'][f'{instrument}/{horizon}'] = dict(
            features=chosen['features'], variant=chosen['variant'], cap=chosen['cap'],
            gains=chosen_gains, accepted=chosen is not baseline, seed=42,
            development_score=float(np.mean([r['mean_daily_corr'] for r in chosen_results])))
        self.save()

    def confirm(self, instrument, horizon):
        key = f'{instrument}/{horizon}'
        if key not in self.report['selected']:
            raise ValueError('Freeze a development selection using screen before confirmation')
        selected = self.report['selected'][key]
        baseline = self.evaluate(instrument, horizon, model_config_for(instrument, horizon)['features'],
                                 full=True, confirmation=True)
        candidate = self.evaluate(instrument, horizon, selected['features'], variant=selected['variant'],
                                  cap=selected['cap'], full=True, confirmation=True)
        self.report.setdefault('confirmation', {})[key] = dict(
            baseline=baseline['mean_daily_corr'], candidate=candidate['mean_daily_corr'],
            comparison=paired_summary(candidate['daily_scores'], baseline['daily_scores']),
            features=len(selected['features']), variant=selected['variant'], training_cap=selected['cap'])
        self.save()

    def export(self):
        """Export the frozen development choice; do not select on confirmation."""
        expected = {f'{i}/{h}' for i in TARGET_INSTRUMENTS for h in HORIZONS}
        if set(self.report.get('confirmation', {})) != expected or set(self.report['selected']) != expected:
            raise ValueError('Export requires completed development and confirmation for all 12 targets')
        results = self.report['confirmation']
        if np.mean([r['candidate']-r['baseline'] for r in results.values()]) <= 0:
            raise ValueError('The frozen selection did not improve the 12-target confirmation score')
        models = {}
        for instrument in TARGET_INSTRUMENTS:
            models[instrument] = {}
            for horizon in HORIZONS:
                selected = self.report['selected'][f'{instrument}/{horizon}']
                config = model_config_for(instrument, horizon)
                config.update(features=selected['features'], training_variant=selected['variant'],
                              max_fit_rows=selected['cap'], feature_dtype='float32',
                              canonical_training_features=list(model_config_for(instrument, horizon)['features']))
                models[instrument][horizon] = config
        path = self.cache/'selected_config.json'
        write_json(path, dict(code_hash=self.code_hash, models=models,
                              confirmation=self.report['confirmation']))
        print(f'Exported configuration: {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default=str(ROOT/'data'))
    parser.add_argument('--stage', choices=('all', 'prepare', 'baseline', 'screen', 'confirm', 'summary', 'export'), default='summary')
    parser.add_argument('--instruments', nargs='+', choices=TARGET_INSTRUMENTS, default=TARGET_INSTRUMENTS)
    parser.add_argument('--horizons', nargs='+', choices=HORIZONS, default=HORIZONS)
    parser.add_argument('--blocks', nargs='*', choices=tuple(feature_groups(TARGET_INSTRUMENTS[0])),
                        default=['fast_cross', 'timing', 'basis', 'move_probability'])
    parser.add_argument('--row-caps', nargs='+', type=int, default=[500_000, 2_000_000, 8_000_000])
    parser.add_argument('--variants', nargs='*', choices=('weighted', 'huber', 'huber_weighted', 'hurdle',
                                                        'correlation', 'lightgbm', 'blend'),
                        default=['weighted', 'huber', 'huber_weighted', 'hurdle', 'correlation', 'lightgbm', 'blend'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--screen-rows', type=int, default=10_000)
    parser.add_argument('--prune-candidates', type=int, default=6)
    parser.add_argument('--workers', type=int, default=2, help='Independent observation preparation workers')
    args = parser.parse_args()
    if set(args.variants) & {'lightgbm', 'blend'} and args.stage in ('all', 'screen'):
        try:
            importlib.import_module('lightgbm')
        except ImportError:
            parser.error('Install the research extra for LightGBM or pass --variants without lightgbm')
    if args.threads < 1 or args.workers < 1 or args.screen_rows < 2 or min(args.row_caps) < 606:
        parser.error('Need positive threads, >=2 screen rows, and >=606 training rows')
    if len(set(args.blocks)) != len(args.blocks):
        parser.error('Feature blocks must be unique')
    research = Research(args)
    print(f'Research report: {research.path}', flush=True)
    if args.stage in ('all', 'prepare'):
        from concurrent.futures import ProcessPoolExecutor
        jobs = [(args, instrument, day) for instrument in args.instruments
                for day in day_range('2025-09-15', '2026-07-14')]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (instrument, day) in enumerate(pool.map(prepare_one, jobs), 1):
                if i % 5 == 0 or i == len(jobs):
                    print(f'Prepared {i}/{len(jobs)} | {instrument} {day}', flush=True)
        research.save()
        if args.stage == 'prepare':
            return
    for instrument in args.instruments:
        if args.stage == 'baseline':
            for horizon in args.horizons:
                research.evaluate(instrument, horizon, model_config_for(instrument, horizon)['features'],
                                  full=True, confirmation=True)
        elif args.stage in ('all', 'screen', 'confirm'):
            for horizon in args.horizons:
                getattr(research, 'screen' if args.stage == 'all' else args.stage)(instrument, horizon)
    if args.stage == 'all':
        # Freeze every development choice before reading any confirmation label.
        for instrument in args.instruments:
            for horizon in args.horizons:
                research.confirm(instrument, horizon)
    if args.stage in ('all', 'summary'):
        rows = research.report.get('confirmation', {})
        print(json.dumps(rows, indent=2))
        if len(rows) == 12:
            baseline = float(np.mean([r['baseline'] for r in rows.values()]))
            candidate = float(np.mean([r['candidate'] for r in rows.values()]))
            print(f'12-target baseline: {baseline:.6f}; candidate: {candidate:.6f}; '
                  f'gain: {candidate-baseline:+.6f}; above 0.25: {candidate > .25}')
    if args.stage == 'export':
        research.export()


def prepare_one(job):
    args, instrument, day = job
    Research(args).observe(instrument, day)
    return instrument, day


if __name__ == '__main__':
    main()
