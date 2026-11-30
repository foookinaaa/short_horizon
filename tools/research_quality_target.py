"""Prioritized research toward >=0.25, reusing verified observation caches.

Pilot on the last development fold; verify on all three before confirmation.
Training-window experiments are isolated so changing folds cannot reuse an
incompatible score checkpoint. This policy never uses confirmation to fit.
"""
import argparse
import ast
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import shutil

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
sys.path.insert(0, str(ROOT/'tools'))
import run_quality_research as core
from common import TARGET_INSTRUMENTS, HORIZONS
from quality_features import feature_groups, LEADERS
from quality_features import build_quality_features
from quality_scoring import paired_summary
from model_v1_config import model_config_for as original_config
import correlation_boosting as training
import peer_pressure_features as peer_pressure
import adaptive_stack_features as adaptive_stack

BLOCKS = ['fast_cross', 'timing', 'basis', 'move_probability']
ORIGINAL_FOLDS = deepcopy(core.FOLDS)
STATUS = ROOT/'data/quality_research/status.json'
POLICY_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PEER_HASH = hashlib.sha256(Path(peer_pressure.__file__).read_bytes()).hexdigest()[:16]
ADAPTIVE_HASH = hashlib.sha256(Path(adaptive_stack.__file__).read_bytes()).hexdigest()[:16]
PRIORITY = ['1000PEPEUSDT_PERP', 'ETHUSDT_PERP', 'SOLUSDT_PERP', 'BTCUSDT_PERP']


def compatible_specification(specification, names=()):
    """Retain historical scores without selecting unavailable implementations."""
    if specification.get('feature_revision', PEER_HASH) != PEER_HASH:
        return False
    if specification.get('adaptive_revision', ADAPTIVE_HASH) != ADAPTIVE_HASH:
        return False
    if any(n.startswith('q3_') for n in names) and specification.get('feature_revision') != PEER_HASH:
        return False
    if any(n in adaptive_stack.NAMES for n in names) and specification.get('adaptive_revision') != ADAPTIVE_HASH:
        return False
    sources = dict(neural='neural_models.py', neural_blend='neural_models.py',
                   lightgbm_hurdle='lightgbm_hurdle.py',
                   lightgbm_day_normalized='day_normalized_model.py', linear_stack='linear_stack_model.py',
                   lightgbm_flexible='flexible_lightgbm.py')
    source = sources.get(specification.get('variant'))
    return source is None or specification.get('model_revision') == hashlib.sha256(
        (ROOT/'tools'/source).read_bytes()).hexdigest()[:16]


def observation_provenance():
    folder = ROOT/'src/short_horizon'
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*.py'))
             if p.name != 'run_quality_research.py'}
    functions = {}
    for node in ast.parse((folder/'run_quality_research.py').read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == 'fingerprint':
            functions[node.name] = hashlib.sha256(ast.dump(node).encode()).hexdigest()
        if isinstance(node, ast.ClassDef) and node.name == 'Research':
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name in ('legacy_observations', 'observe', 'frame', 'pool'):
                    functions['Research.'+fn.name] = hashlib.sha256(ast.dump(fn).encode()).hexdigest()
    return files, functions


def reuse_compatible_observations(engine):
    """A scoring-only edit must not force rebuilding 63GB of unchanged inputs."""
    files, functions = observation_provenance()
    for path in sorted((ROOT/'data/quality_research').glob('*/feature_provenance.json')):
        manifest = json.loads(path.read_text())
        same_files = manifest['files'] == files
        if not same_files and manifest.get('model_v1_without_fit') and 'model_v1.py' in files:
            tree = ast.parse((ROOT/'src/short_horizon/model_v1.py').read_text())
            tree.body = [n for n in tree.body if not isinstance(n, ast.FunctionDef) or n.name != 'fit']
            same_files = (hashlib.sha256(ast.dump(tree).encode()).hexdigest() == manifest['model_v1_without_fit']
                          and {k: v for k, v in manifest['files'].items() if k != 'model_v1.py'}
                          == {k: v for k, v in files.items() if k != 'model_v1.py'})
        if (same_files and manifest['feature_functions'] == functions
                and manifest['environment'] == engine.report['environment']):
            engine.cache = path.parent
            return


def feature_set(instrument, horizon, name):
    base = list(original_config(instrument, horizon)['features'])
    if name in ('union', 'union_adaptive'):
        # The legacy lists were selected separately under a much smaller fit
        # budget. Reconsider their already-cached union, especially at 8s.
        base = list(dict.fromkeys(base+[n for h in HORIZONS
                                       for n in original_config(instrument, h)['features']]))
    groups = feature_groups(instrument)
    if name == 'base':
        return base
    fast = [n for n in groups['fast_cross'] if
            any(n.endswith('_'+m) for m in LEADERS[instrument])
            or any(k in n for k in ('imbalance_step_', 'ofi_', 'refresh_asymmetry_', 'missing_'))]
    additions = fast+list(groups['timing'])
    if name in ('all', 'union'):
        additions = [n for group in BLOCKS for n in groups[group]]
    elif name == 'move':
        additions += list(groups['move_probability'])
    elif name == 'extended':
        additions += [n for g in ('slow_flow', 'fill_cost', 'autocov', 'adaptive') for n in groups[g]]
    elif name in ('peer', 'peer_all'):
        if name == 'peer_all':
            additions = [n for group in BLOCKS for n in groups[group]]
        additions += list(peer_pressure.names_for(instrument))
    elif name in ('adaptive', 'adaptive_all', 'union_adaptive'):
        if name != 'adaptive':
            additions = [n for group in BLOCKS for n in groups[group]]
        additions += list(adaptive_stack.NAMES)
    elif name == 'combined':
        additions = [n for group in BLOCKS for n in groups[group]]
        additions += list(peer_pressure.names_for(instrument))+list(adaptive_stack.NAMES)
    return list(dict.fromkeys(base+additions))


def fold_window(folds, window):
    return [dict(f, train=f['train'][-window:] if window else list(f['train'])) for f in folds]


def density_choices(rows, cap, margin=None):
    """Scale each family; avoid neural cohorts that lost to matched CatBoost."""
    variants = {'rmse', 'weighted', 'huber_weighted', 'lightgbm', 'lightgbm_hurdle',
                'lightgbm_day_normalized', 'lightgbm_flexible', 'neural', 'neural_blend', 'linear_stack'}
    candidates = [r for r in rows if r['specification'].get('variant') in variants
                  and r['specification'].get('name') != 'control'
                  and r['specification'].get('cap', 500_000) < cap]
    cohort = lambda r: (tuple(r['actual_features']), r['specification'].get('window', 0),
                        r['specification'].get('cap', 500_000), r.get('data_signature'))
    selected, seen = [], set()
    for row in candidates:
        variant = row['specification']['variant']
        if variant in seen:
            continue
        if variant in ('neural', 'neural_blend'):
            same = [r for r in candidates if cohort(r) == cohort(row)]
            native = [r['score'] for r in same if r['specification']['variant'] == 'rmse']
            neural = [r['score'] for r in same if r['specification']['variant'] in ('neural', 'neural_blend')]
            if native and max(neural) <= max(native):
                continue
        seen.add(variant)
        selected.append(row)
    if margin is not None:
        if not np.isfinite(margin) or margin < 0:
            raise ValueError('Density margin must be finite and nonnegative')
        best = max((r['score'] for r in selected), default=-np.inf)
        kept = [r for r in selected if r['score'] >= best-margin]
        blends = [r for r in kept if r['specification']['variant'] == 'neural_blend']
        parameters = lambda r: {k:v for k,v in r.get('parameters', {}).items() if k != 'thread_count'}
        # These standalone checkpoints are free once the selected blend fits.
        selected = [r for r in selected if r in kept or
                    (r['specification']['variant'] in ('rmse', 'neural') and any(
                        cohort(r) == cohort(b) and parameters(r) == parameters(b) for b in blends))]
    return selected


def shared_training_arrays(batches, n_days, cap):
    """Recover already-sampled contiguous arrays without allocating duplicates."""
    if not isinstance(batches, (list, tuple)) or len(batches) != n_days or n_days < 1:
        return None
    sizes = [len(batch.y) for batch in batches]
    if min(sizes) < 2 or max(sizes) > cap//n_days:
        return None
    X, y = batches[0].X.base, batches[0].y.base
    if (not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray)
            or X.ndim != 2 or y.ndim != 1 or X.shape[0] != sum(sizes) or len(y) != sum(sizes)):
        return None
    offset = 0
    for batch, size in zip(batches, sizes):
        if (batch.X.base is not X or batch.y.base is not y
                or batch.X.shape != (size, X.shape[1])
                or batch.X.strides != X.strides or batch.y.strides != y.strides
                or batch.X.ctypes.data != X.ctypes.data+offset*X.strides[0]
                or batch.y.ctypes.data != y.ctypes.data+offset*y.strides[0]):
            return None
        offset += size
    return X, y, sizes


class TargetResearch:
    def __init__(self, threads=3):
        self.args = argparse.Namespace(data_dir=str(ROOT/'data'), blocks=BLOCKS,
            threads=threads, screen_rows=10_000)
        self.observations = core.Research(self.args)
        reuse_compatible_observations(self.observations)
        self.root = ROOT/'data/quality_target'/('v2-'+self.observations.cache.name)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root/'progress.json'
        self.report = json.loads(self.path.read_text()) if self.path.exists() else dict(
            policy_sha256=POLICY_HASH, observation_code_hash=self.observations.code_hash,
            observation_cache=str(self.observations.cache), target=.25, trials=[], selected={})
        snapshot = self.root/'policies'/f'{POLICY_HASH}.py'
        snapshot.parent.mkdir(exist_ok=True)
        if not snapshot.exists():
            snapshot.write_text(Path(__file__).read_text())
        for source in (Path(peer_pressure.__file__), ROOT/'tools/lightgbm_hurdle.py',
                       ROOT/'tools/day_normalized_model.py', Path(adaptive_stack.__file__),
                       ROOT/'tools/neural_models.py', ROOT/'tools/model_checkpoint.py',
                       ROOT/'tools/linear_stack_model.py', ROOT/'tools/flexible_lightgbm.py'):
            revision = hashlib.sha256(source.read_bytes()).hexdigest()
            destination = self.root/'policies'/f'{revision}_{source.name}'
            if not destination.exists():
                destination.write_bytes(source.read_bytes())
        self.report.setdefault('policy_revisions', {})[POLICY_HASH] = str(snapshot)
        self.report.setdefault('runtime_code_hashes', {})[self.observations.code_hash] = str(snapshot)
        self.evaluation_clips = {}

    def save(self):
        core.write_json(self.path, self.report)

    def adopt_development(self):
        """At a stage boundary, rescore isolated development fits in this report.

        Copy completed own checkpoints only. The normal evaluator recomputes
        source signatures and scores, so private scores are never trusted as a
        substitute for the current data and scoring policy.
        """
        from model_checkpoint import report_checkpoint
        revisions = {variant: hashlib.sha256((ROOT/'tools'/filename).read_bytes()).hexdigest()[:16]
                     for variant, filename in dict(neural='neural_models.py', neural_blend='neural_models.py',
                         lightgbm_hurdle='lightgbm_hurdle.py', lightgbm_day_normalized='day_normalized_model.py',
                         linear_stack='linear_stack_model.py', lightgbm_flexible='flexible_lightgbm.py').items()}
        count = 0
        sources = [(p, r) for pattern in ('neural_exploration_*/progress.json', 'feature_exploration_*/progress.json')
                   for p in self.root.glob(pattern) for r in json.loads(p.read_text())['trials']]
        for private, row in sources:
            specification = row['specification']
            if (row.get('stage') != 'pilot' or row.get('metric') != 'common_expanding_training_bounds'
                    or row.get('evaluation_rows') != 10_000
                    or (specification.get('variant') in revisions
                        and specification.get('model_revision') != revisions[specification['variant']])
                    or (any(n in adaptive_stack.NAMES for n in row['actual_features'])
                        and specification.get('adaptive_revision') != ADAPTIVE_HASH)
                    or (any(n.startswith('q3_') for n in row['actual_features'])
                        and specification.get('feature_revision') != PEER_HASH)):
                continue
            source_report = Path(row['result_report']).resolve()
            if not source_report.is_relative_to(private.parent.resolve()):
                raise ValueError('Exploration checkpoint must belong to its own namespace')
            result = next(r for r in json.loads(source_report.read_text())['experiments']
                          if r['id'] == row['result_id'] and r['data_signature'] == row['data_signature'])
            if (result['full'] or result['confirmation'] or result['screen_rows'] != 10_000
                    or {d['fold'] for d in result['daily_scores']} != {ORIGINAL_FOLDS[-1]['fold']}
                    or result['features'] != row['actual_features'] or result['params'] != row['parameters']
                    or any(result[k] != row[k] for k in ('instrument', 'horizon', 'seed'))
                    or any(result[k] != specification[k] for k in ('variant', 'cap'))):
                raise ValueError('Exploration is not the declared development experiment')
            old_threads = self.args.threads
            self.args.threads = row['parameters']['thread_count']
            try:
                engine = self.experiment_engine(specification, row['actual_features'], 'pilot')
                source = report_checkpoint(source_report, result)
                destination = engine.cache/source.relative_to(source_report.parent)
                if source.exists() and not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    pending = destination.with_suffix('.importing.tmp')
                    shutil.copyfile(source, pending)
                    pending.replace(destination)
                self.evaluate(row['instrument'], row['horizon'], specification, 'pilot', row['seed'])
                count += 1
            finally:
                self.args.threads = old_threads
        return count

    def experiment_engine(self, specification, names, stage):
        return self.engine(stage, specification.get('window', 0),
            extended=specification.get('features') == 'extended',
            threads=4 if specification.get('name') == 'control' else None,
            peer=any(n.startswith('q3_') for n in names), model_revision=specification.get('model_revision'),
            feature_namespace='_adaptive_'+ADAPTIVE_HASH if any(n in adaptive_stack.NAMES for n in names) else '')

    def evaluate_pilot(self, instrument, horizon, specification, seed=42):
        existing = next((r for r in self.pilots(instrument, horizon)
                         if r['specification'] == specification and r['seed'] == seed), None)
        old_threads = self.args.threads
        if existing:
            self.args.threads = existing['parameters']['thread_count']
        try:
            return self.evaluate(instrument, horizon, specification, 'pilot', seed)
        finally:
            self.args.threads = old_threads

    def engine(self, stage, window, extended=False, threads=None, peer=False, model_revision=None,
               feature_namespace=''):
        args = deepcopy(self.args)
        if threads is not None:
            args.threads = threads
        if extended:
            args.blocks += ['slow_flow', 'fill_cost', 'autocov', 'adaptive']
        engine = core.Research(args)
        suffix = '_peer_'+PEER_HASH if peer else ''
        suffix += feature_namespace
        if model_revision:
            suffix += '_model_'+model_revision
        engine.cache = self.root/f'{stage}_{window or "full"}{suffix}'
        engine.cache.mkdir(exist_ok=True)
        engine.path = engine.cache/'report.json'
        engine.report = json.loads(engine.path.read_text()) if engine.path.exists() else dict(
            code_hash=engine.code_hash, policy_sha256=POLICY_HASH,
            stage=stage, training_window_days=window, experiments=[], selected={})
        engine.report['scoring_policy'] = 'common_expanding_training_bounds'
        # Reuse features, not labels. Each read retains raw-source checks.
        engine.observe = self.observations.observe
        engine.frame = self.frame
        pools = self.root/('pools'+suffix)
        pools.mkdir(exist_ok=True)
        if not (engine.cache/'pools').exists():
            (engine.cache/'pools').symlink_to(pools, target_is_directory=True)
        if not window and not suffix:
            model_dir = engine.cache/'models'
            if not model_dir.exists():
                model_dir.symlink_to(self.observations.cache/'models', target_is_directory=True)
        elif stage in ('diagnostic', 'confirm'):
            models = self.root/f'confirmation_models_{window}{suffix}'
            models.mkdir(exist_ok=True)
            if not (engine.cache/'models').exists():
                (engine.cache/'models').symlink_to(models, target_is_directory=True)
        return engine

    def extra(self, instrument, day):
        folder = ROOT/'data/quality_target'/('extra-'+self.observations.cache.name)/instrument
        path = folder/f'{day}.parquet'
        metadata = path.with_suffix('.json')
        signature = core.fingerprint(ROOT/'data', instrument, day)
        if path.exists() and metadata.exists() and json.loads(metadata.read_text())['sources'] == signature:
            return path
        groups = feature_groups(instrument)
        names = [n for g in ('slow_flow', 'fill_cost', 'autocov', 'adaptive') for n in groups[g]]
        book = pl.read_parquet(ROOT/'data/book'/instrument/f'{day}.parquet', columns=list(core.BOOK_COLUMNS))
        values = build_quality_features(ROOT/'data', instrument, day, book, names)
        folder.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix('.tmp.parquet')
        values.with_columns(pl.exclude('ts').cast(pl.Float32)).write_parquet(pending, compression='zstd')
        pending.replace(path)
        core.write_json(metadata, dict(sources=signature, feature_code=self.observations.code_hash,
                                      features=names, rows=book.height))
        return path

    def peer(self, instrument, day):
        folder = ROOT/'data/quality_target'/('peer-'+self.observations.cache.name+'-'+PEER_HASH)/instrument
        path = folder/f'{day}.parquet'
        metadata = path.with_suffix('.json')
        signature = core.fingerprint(ROOT/'data', instrument, day)
        if path.exists() and metadata.exists() and json.loads(metadata.read_text())['sources'] == signature:
            return path
        book = pl.read_parquet(ROOT/'data/book'/instrument/f'{day}.parquet', columns=list(core.BOOK_COLUMNS))
        values = peer_pressure.build_peer_pressure(ROOT/'data', instrument, day, book)
        folder.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix('.tmp.parquet')
        values.with_columns(pl.exclude('ts').cast(pl.Float32)).write_parquet(pending, compression='zstd')
        pending.replace(path)
        core.write_json(metadata, dict(sources=signature, feature_code=PEER_HASH,
                                      features=values.columns[1:], rows=book.height))
        return path

    def frame(self, instrument, horizon, day, names, allow_confirmation=False):
        groups = feature_groups(instrument)
        extras = {n for g in ('slow_flow', 'fill_cost', 'autocov', 'adaptive') for n in groups[g]}
        extra_names = [n for n in names if n in extras]
        peer_names = [n for n in names if n.startswith('q3_')]
        adaptive_names = [n for n in names if n in adaptive_stack.NAMES]
        primary = [n for n in names if n not in extras and n not in peer_names and n not in adaptive_names]
        frame = self.observations.frame(instrument, horizon, day, primary, allow_confirmation)
        if extra_names:
            extra = pl.read_parquet(self.extra(instrument, day), columns=['ts', *extra_names])
            frame = frame.join(extra, on='ts', how='left', validate='1:1')
        if peer_names:
            peer = pl.read_parquet(self.peer(instrument, day), columns=['ts', *peer_names])
            frame = frame.join(peer, on='ts', how='left', validate='1:1')
        if adaptive_names:
            adaptive = pl.read_parquet(self.adaptive(instrument, day), columns=['ts', *adaptive_names])
            frame = frame.join(adaptive, on='ts', how='left', validate='1:1')
        return frame.select('ts', *names)

    def adaptive(self, instrument, day):
        folder = ROOT/'data/quality_target'/('adaptive-'+self.observations.cache.name+'-'+ADAPTIVE_HASH)/instrument
        path = folder/f'{day}.parquet'
        metadata = path.with_suffix('.json')
        signature = [core.fingerprint(ROOT/'data', instrument, d) for d in adaptive_stack.history_days(day)]
        if path.exists() and metadata.exists() and json.loads(metadata.read_text())['sources'] == signature:
            return path
        def load(date, names):
            return self.observations.frame(instrument, 'y_500ms', date, names,
                                            allow_confirmation=date > '2026-07-14')
        values = adaptive_stack.build(ROOT/'data', instrument, day, load)
        folder.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix('.tmp.parquet')
        values.with_columns(pl.exclude('ts').cast(pl.Float32)).write_parquet(pending, compression='zstd')
        pending.replace(path)
        core.write_json(metadata, dict(sources=signature, feature_code=ADAPTIVE_HASH,
                                      features=values.columns[1:], rows=values.height))
        return path

    def scoring_bounds(self, instrument, horizon, day, stage):
        if stage in ('diagnostic', 'confirm'):
            return core.load_clip(ROOT/'data')[instrument, horizon]
        fold = next(f for f in ORIGINAL_FOLDS if f['valid'][0] <= day <= f['valid'][-1])
        key = (instrument, horizon, fold['fold'])
        if key not in self.evaluation_clips:
            # All candidate training windows are scored against identical
            # targets. Their own training-label clipping remains independent.
            self.evaluation_clips[key] = core.estimate_clip(ROOT/'data', instrument, fold['train'], horizon)
        return self.evaluation_clips[key]

    def evaluate(self, instrument, horizon, specification, stage='pilot', seed=42):
        if specification.get('feature_revision', PEER_HASH) != PEER_HASH:
            raise ValueError('Candidate peer-feature revision differs from the current implementation')
        if specification.get('adaptive_revision', ADAPTIVE_HASH) != ADAPTIVE_HASH:
            raise ValueError('Candidate adaptive-feature revision differs from the current implementation')
        custom_models = dict(lightgbm_hurdle='lightgbm_hurdle.py',
                             lightgbm_day_normalized='day_normalized_model.py',
                             neural='neural_models.py', neural_blend='neural_models.py',
                             linear_stack='linear_stack_model.py', lightgbm_flexible='flexible_lightgbm.py')
        if specification.get('variant') in custom_models:
            revision = hashlib.sha256((ROOT/'tools'/custom_models[specification['variant']]).read_bytes()).hexdigest()[:16]
            if specification.get('model_revision') != revision:
                raise ValueError(f"Candidate {specification['variant']} revision differs from the current implementation")
        window = specification.get('window', 0)
        name = specification.get('features', 'base')
        names = specification.get('feature_names') or feature_set(instrument, horizon, name)
        engine = self.experiment_engine(specification, names, stage)
        native = original_config(instrument, horizon)
        parameters = dict(native['catboost_params'], **specification.get('params', {}))
        def configuration(i, h):
            config = original_config(i, h)
            if i == instrument and h == horizon:
                config['catboost_params'] = parameters.copy()
            return config
        saved_folds, saved_config, saved_fit = core.FOLDS, core.model_config_for, core.fit_variant
        saved_sampler = training.sample_training_days
        def sampled_arrays(batches, n_days, max_fit_rows=500_000, seed=42):
            shared = shared_training_arrays(batches, n_days, max_fit_rows)
            return shared if shared is not None else saved_sampler(batches, n_days, max_fit_rows, seed)
        training.sample_training_days = sampled_arrays
        core.FOLDS = fold_window(ORIGINAL_FOLDS[-1:] if stage == 'pilot' else ORIGINAL_FOLDS, window)
        core.model_config_for = configuration
        def reuse_control(batches, n_days, params, variant, cap, sample_seed):
            if variant == 'lightgbm_flexible':
                from flexible_lightgbm import fit
                return fit(batches, n_days, params, cap, sample_seed)
            if variant == 'lightgbm_hurdle':
                from lightgbm_hurdle import fit
                return fit(batches, n_days, params, cap, sample_seed)
            if variant == 'lightgbm_day_normalized':
                from day_normalized_model import fit
                return fit(batches, n_days, params, cap, sample_seed)
            if variant in ('neural', 'neural_blend'):
                from neural_models import fit
                return fit(batches, n_days, params, variant, cap, sample_seed)
            if variant == 'linear_stack':
                from linear_stack_model import fit
                return fit(batches, n_days, params, cap, sample_seed, names)
            if specification.get('name') == 'control' and stage != 'confirm' and sample_seed == 42:
                asset = {'BTCUSDT_PERP': 'btc', 'ETHUSDT_PERP': 'eth',
                         'SOLUSDT_PERP': 'sol', '1000PEPEUSDT_PERP': 'pepe'}[instrument]
                suffix = {'y_500ms': '500ms', 'y_2s': '2s', 'y_8s': '8s'}[horizon]
                module = importlib.import_module(f'{asset}_{suffix}_search')
                legacy = module.Search()
                fold = next(f for f in ORIGINAL_FOLDS if len(f['train']) == n_days)
                folder = legacy.cache/f"fold_{fold['fold']}"
                indices = [module.NAMES.index(n) for n in names]
                old_X = np.load(folder/'train_X.npy', mmap_mode='r')[:, indices]
                old_y = np.load(folder/'train_y.npy', mmap_mode='r')
                new_X = np.concatenate([b.X for b in batches])
                new_y = np.concatenate([b.y for b in batches])
                identical = np.array_equal(old_X, new_X) and np.array_equal(old_y, new_y)
                del old_X, old_y, new_X, new_y
                if identical and hasattr(legacy, 'model'):
                    print(f'Exact training-array parity: reused {asset} {suffix} fold {fold["fold"]}', flush=True)
                    return legacy.model(fold['fold'], names, params), sum(len(b.y) for b in batches)
            return saved_fit(batches, n_days, params, variant, cap, sample_seed)
        core.fit_variant = reuse_control
        is_confirmation_period = stage in ('diagnostic', 'confirm')
        metric_clips = ({'0': self.scoring_bounds(instrument, horizon, '2026-07-15', stage)}
                        if is_confirmation_period else
                        {str(f['fold']): self.scoring_bounds(instrument, horizon, f['valid'][0], stage)
                         for f in core.FOLDS})
        start = time.time()
        saved_estimate_clip = core.estimate_clip
        old_range = core.day_range
        try:
            if specification.get('variant') == 'linear_stack':
                from linear_stack_model import RAW_TARGET_LIMIT
                # Keep raw sampled training targets. Internal prefixes must
                # not inherit clipping estimated from their future blocks.
                core.estimate_clip = lambda *a, **k: (-RAW_TARGET_LIMIT, RAW_TARGET_LIMIT)
            if is_confirmation_period and window:
                # core.evaluate builds its confirmation fold using day_range.
                # Restrict only the training call; validation remains untouched.
                def training_range(first, last):
                    days = old_range(first, last)
                    return days[-window:] if (first, last) == ('2025-09-15', '2026-07-14') else days
                core.day_range = training_range
            result = engine.evaluate(instrument, horizon, names,
                variant=specification.get('variant', 'rmse'), cap=specification.get('cap', 500_000),
                seed=seed, full=stage != 'pilot', confirmation=is_confirmation_period, metric_clips=metric_clips)
        finally:
            core.FOLDS, core.model_config_for = saved_folds, saved_config
            core.fit_variant = saved_fit
            core.estimate_clip = saved_estimate_clip
            training.sample_training_days = saved_sampler
            if is_confirmation_period and window:
                core.day_range = old_range
        key = dict(instrument=instrument, horizon=horizon, specification=specification,
                   actual_features=names, parameters=result['params'], stage=stage, seed=seed,
                   result_id=result['id'], data_signature=result['data_signature'],
                   metric='common_expanding_training_bounds',
                   evaluation_rows=10_000 if stage == 'pilot' else 'full')
        entry = dict(**key, score=result['mean_daily_corr'],
                     fold_scores={str(f): float(np.mean([r['correlation'] for r in result['daily_scores']
                                                        if r['fold'] == f]))
                                  for f in sorted({r['fold'] for r in result['daily_scores']})},
                     n_features=len(names), policy_sha256=POLICY_HASH, result_report=str(engine.path),
                     seconds=time.time()-start)
        old = next((r for r in self.report['trials'] if all(r.get(k) == v for k, v in key.items())), None)
        if old is None:
            self.report['trials'].append(entry)
        self.save()
        core.write_json(STATUS, dict(state='researching_target', target=.25,
            updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            progress=str(self.path), latest=entry))
        print('TRIAL', json.dumps(entry), flush=True)
        return entry

    def pilots(self, instrument, horizon):
        rows = [r for r in self.report['trials'] if r['instrument'] == instrument
                and r['horizon'] == horizon and r['stage'] == 'pilot'
                and r.get('metric') == 'common_expanding_training_bounds'
                and r.get('evaluation_rows') == 10_000
                and compatible_specification(r['specification'], r.get('actual_features', ()))]
        # Later entries supersede earlier evaluations of the same specification.
        unique = {json.dumps(r['specification'], sort_keys=True): r for r in rows}
        return sorted(unique.values(), key=lambda r: (r['score'], -r['n_features']), reverse=True)

    @staticmethod
    def daily(row):
        report = json.loads(Path(row['result_report']).read_text())
        result = next(r for r in report['experiments'] if r['id'] == row['result_id']
                      and (not row.get('data_signature') or r['data_signature'] == row['data_signature']))
        return result['daily_scores']

    def freeze(self, instrument, horizon):
        rows = [r for r in self.report['trials'] if r['instrument'] == instrument
                and r['horizon'] == horizon and r['stage'] == 'verify']
        control = {r['seed']: r for r in rows if r['specification']['name'] == 'control'}
        if not set(core.SEEDS) <= set(control):
            return False
        best = control[42]
        best_score = float(np.mean([control[s]['score'] for s in core.SEEDS]))
        evidence = {}
        for specification in {json.dumps(r['specification'], sort_keys=True) for r in rows}:
            candidates = {r['seed']: r for r in rows
                          if json.dumps(r['specification'], sort_keys=True) == specification}
            if not set(core.SEEDS) <= set(candidates):
                continue
            gains = [paired_summary(self.daily(candidates[s]), self.daily(control[s])) for s in core.SEEDS]
            score = float(np.mean([candidates[s]['score'] for s in core.SEEDS]))
            fold_gain = np.mean([g['fold_gains'] for g in gains], axis=0)
            # Bootstrap an average daily gain across independently seeded fits.
            a = [self.daily(candidates[s]) for s in core.SEEDS]
            b = [self.daily(control[s]) for s in core.SEEDS]
            averaged = lambda batches: [dict(r, correlation=float(np.mean([day[i]['correlation']
                for day in batches]))) for i, r in enumerate(batches[0])]
            comparison = paired_summary(averaged(a), averaged(b))
            if (score > best_score and all(g['mean_gain'] >= 0 for g in gains)
                    and min(fold_gain) >= 0 and comparison['ci95'][0] > 0):
                best, best_score = candidates[42], score
                evidence = dict(seed_gains=gains, averaged_comparison=comparison)
        frozen = deepcopy(best['specification'])
        frozen['feature_names'] = best['actual_features']
        frozen['params'] = best['parameters']
        self.report['selected'][f'{instrument}/{horizon}'] = dict(
            specification=frozen, development_score=best_score, seeds=list(core.SEEDS), evidence=evidence)
        self.save()
        return True

    def confirmation_summary(self):
        cells = {}
        for instrument in TARGET_INSTRUMENTS:
            for horizon in HORIZONS:
                key = f'{instrument}/{horizon}'
                selected = self.report['selected'].get(key)
                if selected is None:
                    return None
                rows = [r for r in self.report['trials'] if r['instrument'] == instrument
                        and r['horizon'] == horizon and r['stage'] == 'confirm'
                        and r.get('evaluation_rows') == 'full'
                        and r.get('metric') == 'common_expanding_training_bounds']
                control = [r for r in rows if r['specification'] == pilot_specifications()[0]]
                candidate = [r for r in rows if r['specification'] == selected['specification']]
                if not control or not candidate:
                    return None
                cells[key] = dict(baseline=control[-1]['score'], candidate=candidate[-1]['score'],
                                  n_features=candidate[-1]['n_features'])
        return dict(cells=cells, baseline=float(np.mean([r['baseline'] for r in cells.values()])),
                    candidate=float(np.mean([r['candidate'] for r in cells.values()])), target=.25)

    def diagnostic_summary(self):
        cells = {}
        for instrument in TARGET_INSTRUMENTS:
            for horizon in HORIZONS:
                pilots = self.pilots(instrument, horizon)
                if not pilots:
                    return None
                rows = [r for r in self.report['trials'] if r['instrument'] == instrument
                        and r['horizon'] == horizon and r['stage'] == 'diagnostic'
                        and r.get('evaluation_rows') == 'full'
                        and r['specification'] == pilots[0]['specification']]
                if not rows:
                    return None
                cells[f'{instrument}/{horizon}'] = rows[-1]['score']
        return dict(cells=cells, score=float(np.mean(list(cells.values()))), target=.25,
                    diagnostic_only=True, counts_as_goal_confirmation=False)

    def export(self):
        summary = self.confirmation_summary()
        if summary is None or not np.isfinite(summary['candidate']) or summary['candidate'] < .25:
            raise ValueError('Export requires a full 12-target confirmation score of at least 0.25')
        models = {}
        for instrument in TARGET_INSTRUMENTS:
            models[instrument] = {}
            for horizon in HORIZONS:
                frozen = self.report['selected'][f'{instrument}/{horizon}']['specification']
                config = original_config(instrument, horizon)
                config.update(features=frozen['feature_names'], catboost_params=frozen['params'],
                    training_window_days=frozen.get('window', 0), max_fit_rows=frozen.get('cap', 500_000),
                    training_variant=frozen.get('variant', 'rmse'), feature_dtype='float32',
                    canonical_training_features=list(original_config(instrument, horizon)['features']))
                if frozen.get('variant') == 'linear_stack':
                    config['training_target_policy'] = 'raw_for_causal_stack'
                models[instrument][horizon] = config
        path = self.root/'selected_config.json'
        core.write_json(path, dict(models=models, confirmation=summary,
                                  policy_revisions=self.report['policy_revisions']))
        return path


def pilot_specifications():
    tree = dict(iterations=1200, learning_rate=.035, depth=7,
                min_data_in_leaf=400, l2_leaf_reg=5.)
    return [
        dict(name='control', features='base', variant='rmse', cap=500_000, window=0),
        dict(name='recent_native_fast', features='fast', variant='rmse', cap=2_000_000, window=90),
        dict(name='recent_lgb_fast', features='fast', variant='lightgbm', cap=2_000_000, window=90, params=tree),
        dict(name='recent_lgb_all', features='all', variant='lightgbm', cap=2_000_000, window=90, params=tree),
        dict(name='six_month_lgb_all', features='all', variant='lightgbm', cap=2_000_000, window=180, params=tree),
        dict(name='recent_lgb_move', features='move', variant='lightgbm', cap=2_000_000, window=90, params=tree),
        dict(name='recent_lgb_extended', features='extended', variant='lightgbm', cap=2_000_000, window=90, params=tree),
    ]


def peer_specifications():
    tree = dict(iterations=1200, learning_rate=.035, depth=7,
                min_data_in_leaf=400, l2_leaf_reg=5.)
    return [dict(name=f'peer_{window}d_{PEER_HASH}', features='peer_all' if window == 180 else 'peer', variant='lightgbm',
                 cap=2_000_000, window=window, params=tree, feature_revision=PEER_HASH)
            for window in (90, 180)]


def hurdle_specifications():
    revision = hashlib.sha256((ROOT/'tools/lightgbm_hurdle.py').read_bytes()).hexdigest()[:16]
    return [dict(name=f'hurdle_{window}d_{revision}', features='move', variant='lightgbm_hurdle',
                 cap=2_000_000, window=window,
                 params=dict(iterations=1200, learning_rate=.035, depth=7,
                             min_data_in_leaf=400, l2_leaf_reg=5.), model_revision=revision)
            for window in (90, 180)]


def normalized_specifications():
    revision = hashlib.sha256((ROOT/'tools/day_normalized_model.py').read_bytes()).hexdigest()[:16]
    return [dict(name=f'day_normalized_{window}d_{revision}', features=features,
                 variant='lightgbm_day_normalized', cap=2_000_000, window=window,
                 params=dict(iterations=1200, learning_rate=.035, depth=7,
                             min_data_in_leaf=400, l2_leaf_reg=5.), model_revision=revision)
            for window, features in ((90, 'fast'), (180, 'all'))]


def native_specifications():
    return [dict(name=f'native_all_{window}d', features='all', variant='rmse',
                 cap=2_000_000, window=window) for window in (90, 180)]


def robust_specifications():
    # Match recent_native_fast exactly except for the objective. The existing
    # implementation estimates day weights from training labels only and uses
    # Huber delta=1 basis point after converting returns into basis points.
    return [dict(name=f'{variant}_fast_90d', features='fast', variant=variant,
                 cap=2_000_000, window=90) for variant in ('weighted', 'huber_weighted')]


def union_specifications():
    specifications = [dict(name='union_180d', features='union', variant='lightgbm',
        cap=2_000_000, window=180, params=dict(iterations=1200, learning_rate=.035,
        depth=7, min_data_in_leaf=400, l2_leaf_reg=5.))]
    adaptive = deepcopy(specifications[0])
    adaptive.update(name=f'union_adaptive_180d_{ADAPTIVE_HASH}', features='union_adaptive',
                    adaptive_revision=ADAPTIVE_HASH)
    return specifications+[adaptive]


def geometry_specifications():
    revision = hashlib.sha256((ROOT/'tools/flexible_lightgbm.py').read_bytes()).hexdigest()[:16]
    return [dict(name=f'geometry_{objective}_{"daily" if daily else "global"}_{revision}',
        features='combined', variant='lightgbm_flexible', cap=2_000_000, window=180,
        model_revision=revision, feature_revision=PEER_HASH, adaptive_revision=ADAPTIVE_HASH,
        params=dict(iterations=1600, learning_rate=.025, depth=8, num_leaves=127,
            min_data_in_leaf=400, l2_leaf_reg=5., feature_fraction=.8,
            quality_objective=objective, normalize_training_days=daily))
        for objective in ('regression', 'huber') for daily in (False, True)]


def linear_specifications():
    revision = hashlib.sha256((ROOT/'tools/linear_stack_model.py').read_bytes()).hexdigest()[:16]
    specifications = [dict(name=f'trained_linear_{window}d_{revision}', features='all', variant='linear_stack',
                 cap=2_000_000, window=window, model_revision=revision,
                 params=dict(iterations=1200, learning_rate=.035, depth=7,
                             min_data_in_leaf=400, l2_leaf_reg=5.)) for window in (180,)]
    adaptive = deepcopy(specifications[0])
    adaptive.update(name=f'trained_linear_adaptive_180d_{revision}_{ADAPTIVE_HASH}',
                    features='adaptive_all', adaptive_revision=ADAPTIVE_HASH)
    return specifications+[adaptive]


def adaptive_specifications():
    return [dict(name=f'adaptive_{window}d_{ADAPTIVE_HASH}',
                 features='adaptive_all' if window == 180 else 'adaptive', variant='lightgbm',
                 cap=2_000_000, window=window, adaptive_revision=ADAPTIVE_HASH,
                 params=dict(iterations=1200, learning_rate=.035, depth=7,
                             min_data_in_leaf=400, l2_leaf_reg=5.)) for window in (90, 180)]


def combined_specifications():
    specifications = [dict(name=f'combined_{PEER_HASH}_{ADAPTIVE_HASH}', features='combined',
        variant='lightgbm', cap=2_000_000, window=180, adaptive_revision=ADAPTIVE_HASH,
        feature_revision=PEER_HASH, params=dict(iterations=1200, learning_rate=.035,
                                             depth=7, min_data_in_leaf=400, l2_leaf_reg=5.))]
    normalized = deepcopy(specifications[0])
    revision = normalized_specifications()[0]['model_revision']
    normalized.update(name=normalized['name']+'_normalized_'+revision,
                      variant='lightgbm_day_normalized', model_revision=revision)
    return specifications+[normalized]


def next_round_groups():
    return [('linear', linear_specifications()), ('adaptive', adaptive_specifications()), ('native_all', native_specifications()),
            ('normalized', normalized_specifications()), ('peer', peer_specifications()),
            ('hurdle', hurdle_specifications()[:1]), ('combined', combined_specifications()),
            ('robust', robust_specifications()), ('union', union_specifications())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('pilot', 'scale', 'diagnostic', 'verify', 'confirm', 'summary'), default='pilot')
    parser.add_argument('--instruments', nargs='+', choices=TARGET_INSTRUMENTS, default=PRIORITY)
    parser.add_argument('--horizons', nargs='+', choices=HORIZONS, default=HORIZONS)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(core.SEEDS))
    parser.add_argument('--specifications', nargs='*', help='Limit pilot specification names')
    parser.add_argument('--dense-rows', type=int, default=8_000_000)
    parser.add_argument('--density-margin', type=float, default=None,
                        help='Prioritize families within this development correlation of the best; default tests all')
    parser.add_argument('--verify-candidates', type=int, default=2)
    args = parser.parse_args()
    research = TargetResearch(args.threads)
    print('Goal research:', research.path, flush=True)
    if args.stage == 'summary':
        for row in research.report['trials']:
            print(row['instrument'], row['horizon'], row['stage'], row['specification']['name'],
                  row['score'], row['n_features'])
        return
    if args.stage in ('pilot', 'scale'):
        research.adopt_development()
    for instrument in args.instruments:
        for horizon in args.horizons:
            if args.stage == 'pilot':
                specifications = pilot_specifications()
                if args.specifications:
                    specifications += (peer_specifications()+hurdle_specifications()
                                       +normalized_specifications()+native_specifications()+adaptive_specifications())
                    specifications += combined_specifications()
                    specifications += linear_specifications()
                    specifications += robust_specifications()
                    specifications += union_specifications()
                    specifications += geometry_specifications()
                    unknown = set(args.specifications)-{s['name'] for s in specifications}
                    if unknown:
                        raise ValueError(f'Unknown specifications: {sorted(unknown)}')
                for specification in specifications:
                    if args.specifications is None or specification['name'] in args.specifications:
                        research.evaluate_pilot(instrument, horizon, specification, seed=args.seed or 42)
            elif args.stage == 'scale':
                rows = density_choices(research.pilots(instrument, horizon), args.dense_rows, args.density_margin)
                if not rows:
                    raise ValueError('Run development pilots before density scaling')
                # Preserve complementary model families: native CatBoost wins
                # several cells at 2M and must receive the same density test.
                for row in rows:
                    specification = deepcopy(row['specification'])
                    specification.update(name=f'dense_{args.dense_rows}_'+specification['name'], cap=args.dense_rows)
                    research.evaluate(instrument, horizon, specification, 'pilot', args.seed or 42)
            elif args.stage == 'diagnostic':
                rows = research.pilots(instrument, horizon)
                if not rows:
                    raise ValueError('Run development pilots before the full-period diagnostic')
                research.evaluate(instrument, horizon, rows[0]['specification'], 'diagnostic', args.seed or 42)
            elif args.stage == 'confirm':
                expected = {f'{i}/{h}' for i in TARGET_INSTRUMENTS for h in HORIZONS}
                if set(research.report['selected']) != expected:
                    raise ValueError('Freeze development choices for all 12 targets before confirmation')
                frozen = research.report['selected'][f'{instrument}/{horizon}']['specification']
                research.evaluate(instrument, horizon, pilot_specifications()[0], 'confirm', 42)
                research.evaluate(instrument, horizon, frozen, 'confirm', 42)
            else:
                rows = research.pilots(instrument, horizon)
                if not rows:
                    raise ValueError('Run development pilots first')
                control = next(r for r in rows if r['specification']['name'] == 'control')
                candidates = sorted(rows, key=lambda r: (r['score'], -r['n_features']), reverse=True)[:args.verify_candidates]
                if control not in candidates:
                    candidates.append(control)
                for seed in ([args.seed] if args.seed is not None else args.seeds):
                    for candidate in candidates:
                        research.evaluate(instrument, horizon, candidate['specification'], args.stage, seed)
                research.freeze(instrument, horizon)
    if args.stage == 'diagnostic':
        summary = research.diagnostic_summary()
        if summary is not None:
            core.write_json(research.root/'diagnostic_summary.json', summary)
            print('FULL-PERIOD DIAGNOSTIC', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
