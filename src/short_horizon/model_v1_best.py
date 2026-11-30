"""Frozen best completed model_v1 profile and causal raw-data inference."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import polars as pl

from common import TARGET_INSTRUMENTS, HORIZONS, PREDICTION_COLUMNS, grid_points, load_clip
from experiments import DayBatch, day_range, estimate_clip, iter_batches
from kalman import filter_imbalance
from quality_scoring import score_day
import best_peer_features as peer
import best_adaptive_features as adaptive

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = ROOT/'data/model_v1_best'
DEFAULT_CONFIG = Path(__file__).with_name('model_v1_best_config.json')


def schema_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def manifest(bundle_dir=None):
    path = DEFAULT_CONFIG if bundle_dir is None else Path(bundle_dir)/'manifest.json'
    settings = json.loads(path.read_text())
    for name, expected in settings.get('runtime_sources', {}).items():
        source = Path(__file__).parent/name
        stat = source.stat()
        if _source_digest(str(source), stat.st_mtime_ns, stat.st_size) != expected:
            raise ValueError(f'Frozen runtime source changed: {name}; revalidate before updating the bundle')
    if set(settings['models']) != set(TARGET_INSTRUMENTS) or any(
            set(settings['models'][i]) != set(HORIZONS) for i in TARGET_INSTRUMENTS):
        raise ValueError('The best profile requires all12 instrument/horizon entries')
    return settings


@lru_cache(maxsize=128)
def _source_digest(path, modified_ns, size):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(instrument, horizon, bundle_dir=None):
    return deepcopy(manifest(bundle_dir)['models'][instrument][horizon]['config'])


@lru_cache(maxsize=24)
def _read_model(path, modified_ns, size, expected_sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f'Model checksum mismatch: {path}')
    return pickle.loads(raw)


def load_best(instrument=None, horizons=None, bundle_dir=None):
    from model_v1 import FittedModel
    settings = manifest(bundle_dir)
    folder = DEFAULT_BUNDLE if bundle_dir is None else Path(bundle_dir)
    if instrument is None:
        return {i: load_best(i, horizons, bundle_dir) for i in TARGET_INSTRUMENTS}
    result = {}
    for horizon in HORIZONS if horizons is None else horizons:
        entry = settings['models'][instrument][horizon]
        path = (folder/entry['artifact']).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError('Model artifact must belong to its bundle')
        stat = path.stat()
        saved = _read_model(str(path), stat.st_mtime_ns, stat.st_size, entry['sha256'])
        config = deepcopy(entry['config'])
        if saved['schema_sha256'] != schema_hash(config) or saved['features'] != tuple(config['features']):
            raise ValueError('Frozen weights and configuration differ; refit the edited configuration')
        config['trained_through'] = settings['training_period'][1]
        result[horizon] = FittedModel(saved['model'], tuple(saved['clip']),
            saved.get('fit_rows', -1), tuple(config['features']), config)
    return result


def build_frame(data_dir, instrument, day, book, names, config, shared=None):
    """Match research arithmetic, feature order and Float32 storage exactly."""
    import model_v1
    book = book.sort('ts')
    names = tuple(names)
    if len(set(names)) != len(names):
        raise ValueError('Feature names must be unique')
    if not book.height:
        return pl.DataFrame(schema={'ts': pl.Int64, **{n: pl.Float32 for n in names}})
    shared = {} if shared is None else shared
    q3 = [n for n in names if n.startswith('q3_')]
    q4 = [n for n in names if n in adaptive.NAMES]
    primary = [n for n in names if n not in q3 and n not in q4]
    frame = model_v1.build_market_features(data_dir, instrument, day, book,
        features=primary, horizon=config['horizon'], config=config)
    # Research computed this quotient in the original quantity dtype before
    # storing Float32. Preserve that convention without changing legacy APIs.
    if set(primary) & {'imbalance_residual', 'imbalance_kalman'}:
        bid, ask = (book[c].to_numpy() for c in ('bid_qty', 'ask_qty'))
        imbalance = np.divide(bid-ask, bid+ask, out=np.zeros(len(bid)), where=bid+ask > 0)
        smooth, residual = filter_imbalance(book['ts'].to_numpy(), imbalance, **config['kalman_params'])
        frame = frame.with_columns(*[pl.Series(n, v) for n, v in
            [('imbalance_residual', residual), ('imbalance_kalman', smooth)] if n in primary])
    if q3:
        if 'peer' not in shared:
            shared['peer'] = peer.build_peer_pressure(data_dir, instrument, day, book)
        frame = frame.join(shared['peer'].select('ts', *q3), on='ts', how='left', validate='1:1')
    if q4:
        references = config['adaptive_reference_configs']
        key = ('adaptive', schema_hash(references))
        if key not in shared:
            shared[key] = adaptive.build(data_dir, instrument, day, reference_configs=references)
        frame = frame.join(shared[key].select('ts', *q4), on='ts', how='left', validate='1:1')
    return frame.select('ts', *names).with_columns(pl.exclude('ts').cast(pl.Float32))


def predict_day(data_dir, instrument, day, fitted=None, bundle_dir=None):
    import model_v1
    fitted = load_best(instrument, bundle_dir=bundle_dir) if fitted is None else fitted
    grid = grid_points(day)
    predictions = {h: np.zeros(len(grid)) for h in fitted}
    for result in fitted.values():
        if result.config.get('trained_through', '') >= day:
            raise ValueError('Frozen model predictions must follow its training period')
    path = Path(data_dir)/'book'/instrument/f'{day}.parquet'
    if not path.exists():
        return grid, predictions
    book = pl.read_parquet(path, columns=list(model_v1.BOOK_COLUMNS)).sort('ts')
    shared = {}
    for horizon, result in fitted.items():
        config = dict(result.config, horizon=horizon)
        frame = build_frame(data_dir, instrument, day, book, result.features, config, shared)
        ts = frame['ts'].to_numpy()
        indices = np.searchsorted(grid, ts)
        if (len(np.unique(ts)) != len(ts) or np.any(indices >= len(grid))
                or not np.array_equal(grid[indices], ts)):
            raise ValueError('Book timestamps must be unique points on the requested daily grid')
        X = frame.select(result.features).to_numpy()
        finite = np.isfinite(X).all(axis=1)
        if finite.any():
            values = np.asarray(result.model.predict(X[finite]), float)
            if values.shape != (int(finite.sum()),):
                raise ValueError('Estimator must return one prediction per feature row')
            predictions[horizon][indices[finite]] = np.where(np.isfinite(values), values, 0.)
    return grid, predictions


def require_prediction_data(data_dir, day, instruments=TARGET_INSTRUMENTS):
    """Catch an absent whole day before a CLI writes a zero-only submission."""
    day_range(day, day)
    root = Path(data_dir).resolve()
    if any((root/'book'/i/f'{day}.parquet').is_file() for i in instruments):
        return
    available = sorted({p.stem for i in instruments for p in (root/'book'/i).glob('*.parquet')})
    latest = f' Latest available book date: {available[-1]}.' if available else ''
    raise FileNotFoundError(
        f'No order-book data for {day} under {root / "book"}.{latest} '
        'Choose an available date or provide the requested day and its preceding-day observations.')


def evaluate(data_dir, instrument, valid, fitted):
    limits = load_clip(Path(data_dir))
    values = {h: [] for h in fitted}
    for day in day_range(*valid):
        grid, predictions = predict_day(data_dir, instrument, day, fitted)
        targets = pl.read_parquet(Path(data_dir)/'targets'/instrument/f'{day}.parquet')
        for h in fitted:
            values[h].append(score_day(day, targets, h, grid, predictions[h], limits[instrument, h])['correlation'])
    return values


def fit_best(data_dir, instrument, train, horizons=None, max_fit_rows=None, seed=None, threads=None,
             bundle_dir=None):
    import model_v1
    from quality_models import fit_variant
    fitted = {}
    days = day_range(*train)
    for horizon in HORIZONS if horizons is None else horizons:
        config = configuration(instrument, horizon, bundle_dir)
        config['horizon'] = horizon
        parameters = config['catboost_params']
        if seed is not None:
            parameters['random_seed'] = seed
        if threads is not None:
            if threads < 1:
                raise ValueError('Use positive threads')
            parameters['thread_count'] = threads
        cap = config['max_fit_rows'] if max_fit_rows is None else max_fit_rows
        config['max_fit_rows'] = cap
        fit_days = days[-config['training_window_days']:] if config['training_window_days'] else days
        clip = estimate_clip(Path(data_dir), instrument, fit_days, horizon)
        names = tuple(config['features'])
        canonical = tuple(config['canonical_training_features'])
        required = tuple(dict.fromkeys((*names, *canonical)))
        def build(book):
            import datetime as dt
            day = dt.datetime.fromtimestamp(int(book['ts'].min())/1000, dt.timezone.utc).date().isoformat()
            frame = build_frame(data_dir, instrument, day, book, required, config)
            good = np.isfinite(frame.select(canonical).to_numpy()).all(axis=1)
            frame = frame.filter(pl.Series(good)).select('ts', *names)
            X = np.nan_to_num(frame.select(names).to_numpy(), nan=0., posinf=0., neginf=0.)
            return pl.DataFrame({'ts': frame['ts'], **{n: X[:, j] for j, n in enumerate(names)}})
        def batches():
            for batch in iter_batches(Path(data_dir), instrument, fit_days, horizon, names,
                                      build, model_v1.BOOK_COLUMNS, clip):
                yield DayBatch(batch.date, batch.ts, batch.X.astype(np.float32), batch.y)
        variant = config['training_variant']
        args = (batches(), len(fit_days), parameters)
        sample_seed = parameters.get('random_seed', 42)
        if variant == 'neural_blend':
            from best_neural import fit
            model, rows = fit(*args, variant, cap, sample_seed)
        elif variant == 'lightgbm_day_normalized':
            from best_day_normalized import fit
            model, rows = fit(*args, cap, sample_seed)
        else:
            model, rows = fit_variant(*args, variant, cap, sample_seed)
        config['trained_through'] = train[1]
        fitted[horizon] = model_v1.FittedModel(model, clip, rows, names, config)
    return fitted


def save_bundle(folder, fitted, train, recipe=None):
    settings = deepcopy(manifest() if recipe is None else recipe)
    settings.update(training_period=list(train), score=None,
                    evaluation_kind='refitted; evaluate before claiming a score')
    folder = Path(folder)
    (folder/'models').mkdir(parents=True, exist_ok=True)
    for instrument in TARGET_INSTRUMENTS:
        for horizon in HORIZONS:
            result = fitted[instrument][horizon]
            config = deepcopy(result.config)
            config.pop('trained_through', None)
            entry = settings['models'][instrument][horizon]
            name = f'models/{instrument}_{horizon}.pkl'
            payload = dict(model=result.model, clip=result.clip, features=result.features,
                           config=config, schema_sha256=schema_hash(config), fit_rows=result.fit_rows)
            raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            path = folder/name
            pending = path.with_suffix('.tmp')
            pending.write_bytes(raw)
            pending.replace(path)
            entry.update(config=config, artifact=name, sha256=hashlib.sha256(raw).hexdigest(), score=None)
            entry.pop('daily_scores', None)
    (folder/'manifest.json').write_text(json.dumps(settings, indent=2)+'\n')
    return folder


def run_cli(args, parser):
    if args.research_config:
        parser.error('Use --profile legacy with --research-config')
    settings = manifest(args.bundle_dir if args.bundle_dir and (args.bundle_dir/'manifest.json').exists() else None)
    if args.summary:
        print(f"Best completed model_v1: {settings.get('score')} ({settings['evaluation_kind']})")
        for i in args.instruments:
            for h in args.horizons:
                e = settings['models'][i][h]
                print(i, h, e['config']['training_variant'], len(e['config']['features']), e.get('score'))
        return
    if not args.refit and (args.max_fit_rows is not None or args.seed is not None or args.threads is not None):
        parser.error('Training overrides require --refit')
    if args.date:
        if not args.out or args.refit or args.valid or args.train:
            parser.error('--date needs --out and cannot be combined with training/evaluation')
        if set(args.horizons) != set(HORIZONS):
            parser.error('Prediction output requires all three horizons')
        try:
            require_prediction_data(args.data_dir, args.date, args.instruments)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        tables = []
        for i in args.instruments:
            grid, predictions = predict_day(args.data_dir, i, args.date, bundle_dir=args.bundle_dir)
            tables.append(pl.DataFrame({'ts': grid, 'instrument': [i]*len(grid),
                **{c: predictions[h] for c, h in zip(PREDICTION_COLUMNS, HORIZONS)}}))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pl.concat(tables).write_parquet(args.out, compression='zstd')
        print(f'{sum(t.height for t in tables):,} predictions -> {args.out}')
        return
    if not args.valid:
        parser.error('Use --summary, --date/--out, or --valid START END')
    day_range(*args.valid)
    if args.refit:
        if not args.train or args.train[1] >= args.valid[0]:
            parser.error('--refit needs training dates ending before validation')
        if set(args.instruments) != set(TARGET_INSTRUMENTS) or set(args.horizons) != set(HORIZONS):
            parser.error('Refitting a saved bundle requires all12 cells')
        recipe_dir = args.bundle_dir if args.bundle_dir and (args.bundle_dir/'manifest.json').exists() else None
        fitted = {i: fit_best(args.data_dir, i, args.train, max_fit_rows=args.max_fit_rows,
                  seed=args.seed, threads=args.threads, bundle_dir=recipe_dir) for i in args.instruments}
        destination = save_bundle(args.bundle_dir or ROOT/'data/model_v1_refit', fitted, args.train, settings)
        print('Saved refitted bundle:', destination)
    else:
        if args.train and list(args.train) != settings['training_period']:
            parser.error('Frozen training dates differ; use --refit for new training dates')
        fitted = {i: load_best(i, args.horizons, args.bundle_dir) for i in args.instruments}
    cells = []
    print(f"{'instrument':20} {'horizon':9} {'fit_rows':>9} {'corr':>9} {'SE':>9} {'days':>5}", flush=True)
    for i in args.instruments:
        values = evaluate(args.data_dir, i, args.valid, fitted[i])
        for h in args.horizons:
            daily = np.asarray(values[h], float)
            if not len(daily):
                raise ValueError(f'No scored validation days for {i} {h}')
            value = float(daily.mean())
            se = daily.std(ddof=1)/np.sqrt(len(daily)) if len(daily) > 1 else float('nan')
            cells.append(value)
            rows = fitted[i][h].fit_rows
            print(f'{i:20} {h:9} {rows:9d} {value:9.6f} {se:9.6f} {len(daily):5d}', flush=True)
    print(f'\nscore (mean over {len(cells)} cells): {np.mean(cells):.6f}')
