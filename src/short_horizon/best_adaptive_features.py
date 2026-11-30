"""Broad adaptive linear forecasts using only matured quote-price proxies.

Joint horizon updates wait for the longest endpoint; no supplied labels, fitted
future initialization, or future normalization statistics are used.
"""
import numpy as np
from contextlib import contextmanager
from pathlib import Path
import tempfile
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

NAMES = tuple(f'q4_adaptive_{speed}_{horizon}' for speed in ('fast', 'slow')
              for horizon in ('500ms', '2s', '8s'))


def history_days(day):
    import datetime as dt
    return [str(dt.date.fromisoformat(day)-dt.timedelta(days=1)), day]


def input_names(instrument, reference_configs=None):
    from common import HORIZONS
    from model_v1_config import model_config_for
    from quality_features import feature_groups, LEADERS
    base = [n for h in HORIZONS for n in (reference_configs[h] if reference_configs is not None
                                         else model_config_for(instrument, h))['features']]
    groups = feature_groups(instrument)
    cross = [n for n in groups['fast_cross'] if 'ofi_' in n or
             (n.startswith('q2_return_') and any(n.endswith('_'+m) for m in LEADERS[instrument]))]
    return list(dict.fromkeys(base+cross+['q2_spread_ticks', 'q2_move_rate_2s', 'q2_move_rate_60s']))


def raw_input_frame(root, instrument, day, names, config=None):
    """Match the research observation convention, including quantity precision."""
    import polars as pl
    import model_v1
    from model_v1_config import model_config_for
    from kalman import filter_imbalance
    config = model_config_for(instrument, 'y_500ms') if config is None else config
    book = pl.read_parquet(Path(root)/'book'/instrument/f'{day}.parquet',
                           columns=list(model_v1.BOOK_COLUMNS)).sort('ts')
    frame = model_v1.build_market_features(root, instrument, day, book, features=names,
                                          horizon='y_500ms', config=config).sort('ts')
    np.testing.assert_array_equal(frame['ts'].to_numpy(), book['ts'].to_numpy())
    if set(names) & {'imbalance_residual', 'imbalance_kalman'}:
        # Research.observe computes the quotient from the original quantity
        # dtype before storing the result as Float32. Do not promote the
        # operands first: that subtly changes the adaptive regression inputs.
        bid, ask = (book[c].to_numpy() for c in ('bid_qty', 'ask_qty'))
        imbalance = np.divide(bid-ask, bid+ask, out=np.zeros(len(bid)), where=bid+ask > 0)
        smooth, residual = filter_imbalance(book['ts'].to_numpy(), imbalance, **config['kalman_params'])
        frame = frame.with_columns(*[pl.Series(n, v) for n, v in
            [('imbalance_residual', residual), ('imbalance_kalman', smooth)] if n in names])
    return frame.with_columns(pl.exclude('ts').cast(pl.Float32))


@contextmanager
def one_day_view(root, day):
    """Give previous-day feature builders no access to a second preceding day."""
    import polars as pl
    root = Path(root)
    with tempfile.TemporaryDirectory(prefix='adaptive-input-day-') as tmp:
        view = Path(tmp)
        for table in ('book', 'bbo', 'trades', 'stable'):
            folder = root/table
            if not folder.exists():
                continue
            candidates = [folder/f'{day}.parquet']+[p/f'{day}.parquet' for p in folder.iterdir() if p.is_dir()]
            for source in candidates:
                if source.is_file():
                    link = view/source.relative_to(root)
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(source.resolve())
        (view/'meta').mkdir(exist_ok=True)
        for source in (root/'meta').glob('*.parquet'):
            if source.name == 'target_clip.parquet':
                continue
            destination = view/'meta'/source.name
            if source.name == 'daily.parquet':
                pl.read_parquet(source).filter(pl.col('date').cast(pl.String) == day).write_parquet(destination)
            else:
                destination.symlink_to(source.resolve())
        yield view


def previous_inputs(root, instrument, day, names, config=None):
    with one_day_view(root, day) as view:
        return raw_input_frame(view, instrument, day, names, config)


def build(root, instrument, day, load_frame=None, reference_configs=None):
    """Reproducible day plus preceding 12h warm-up, via observation-only loader."""
    import polars as pl
    from multitable_features import _start
    from quality_features import quote_path
    names = input_names(instrument, reference_configs)
    config = None if reference_configs is None else reference_configs['y_500ms']
    previous, current = history_days(day)
    frames = []
    if (Path(root)/'book'/instrument/f'{previous}.parquet').exists():
        frames.append(previous_inputs(root, instrument, previous, names, config))
    if (Path(root)/'book'/instrument/f'{current}.parquet').exists():
        frames.append(load_frame(current, names) if load_frame is not None
                      else raw_input_frame(root, instrument, current, names, config))
    if not frames:
        return pl.DataFrame(schema={'ts': pl.Int64, **{n: pl.Float64 for n in NAMES}})
    frames = [f.with_columns(pl.exclude('ts').cast(pl.Float32)) for f in frames]
    frame = pl.concat(frames).filter(pl.col('ts') >= _start(day)-43_200_000).sort('ts')
    ts = frame['ts'].to_numpy()
    if not len(ts):
        return pl.DataFrame(schema={'ts': pl.Int64, **{n: pl.Float64 for n in NAMES}})
    values = frame.select(names).to_numpy().astype(float)
    for j, name in enumerate(names):
        if 'age_ms' in name or name == 'q2_spread_ticks':
            values[:, j] = np.log1p(np.maximum(values[:, j], 0.))
    X = standardized_design(values)
    # Conditional linear weights can change with recent activity, using an
    # observed move rate as a scale-free volatility/activity proxy.
    activity = X[:, names.index('q2_move_rate_60s')+1]
    X = np.column_stack((X, X[:, 1:17]*activity[:, None]))
    own = quote_path(root, instrument, day, int(ts[-1]), 43_200_000)
    values = (adaptive_stack(ts, X, own['ts'], own['mid'], update_stride=4)
              if own is not None else np.zeros((len(ts), 6)))
    keep = ts >= _start(day)
    return pl.DataFrame({'ts': ts[keep], **{n: values[keep, j] for j, n in enumerate(NAMES)}})


def standardized_design(values, step_ms=500, half_life_ms=3_600_000):
    """Causal, bounded EW standardization, initialized from a fixed zero prior."""
    values = np.nan_to_num(np.asarray(values, float), nan=0., posinf=0., neginf=0.)
    if values.ndim != 2 or step_ms <= 0 or half_life_ms <= 0:
        raise ValueError('Need a feature matrix and positive clock settings')
    decay = np.exp(-np.log(2)*step_ms/half_life_ms)
    mean = lfilter([1-decay], [1., -decay], values, axis=0)
    second = lfilter([1-decay], [1., -decay], values**2, axis=0)
    scale = np.sqrt(np.maximum(second-mean**2, 1e-8))
    return np.column_stack((np.ones(len(values)), np.clip((values-mean)/scale, -5., 5.)))


def adaptive_stack(ts, design, quote_ts, mid, update_stride=2):
    """Two regularized RLS filters, predicting all three horizons in returns.

    Feature rows can be supplied at 500ms; updates use every other row. EW
    forgetting uses elapsed time, so sparse books do not change the clock.
    The result at t depends only on feature rows <=t and quotes <=t.
    """
    ts, quote_ts = np.asarray(ts, np.int64), np.asarray(quote_ts, np.int64)
    X, mid = np.asarray(design, float), np.asarray(mid, float)
    if (X.ndim != 2 or len(X) != len(ts) or len(quote_ts) != len(mid)
            or np.any(np.diff(ts) <= 0) or np.any(np.diff(quote_ts) <= 0)
            or not np.isfinite(X).all() or update_stride < 1):
        raise ValueError('Need finite aligned inputs, increasing quotes and a positive stride')
    result = np.zeros((len(ts), 6))
    if not len(ts):
        return result
    width = X.shape[1]
    weights = np.zeros((2, width, 3))
    covariance = np.repeat((np.eye(width)*.01)[None, :, :], 2, axis=0)
    horizons = np.array([500, 2000, 8000])
    start = np.searchsorted(quote_ts, ts+10, side='right')-1
    stop = np.searchsorted(quote_ts, ts[:, None]+10+horizons, side='right')-1
    forgetting = np.array([.9997, .99995])
    pending, previous_update = 0, ts[0]
    with threadpool_limits(limits=1, user_api='blas'):
        for i, now in enumerate(ts):
            while pending < i and ts[pending]+8010 <= now:
                if pending % update_stride == 0:
                    a, b = start[pending], stop[pending]
                    if a >= 0 and np.all(b >= 0):
                        prices = np.r_[mid[a], mid[b]]
                        if np.isfinite(prices).all() and min(prices) > 0:
                            target = np.clip(10_000*np.log(mid[b]/mid[a]), -50., 50.)
                            x = X[pending]
                            decay = forgetting**((ts[pending]-previous_update)/1000)
                            projected = covariance@x
                            gain = projected/(decay+projected@x)[:, None]
                            error = target-x@weights
                            weights += gain[:, :, None]*error[:, None, :]
                            covariance -= gain[:, :, None]*projected[:, None, :]
                            covariance /= decay[:, None, None]
                            covariance = .5*(covariance+covariance.transpose(0, 2, 1))
                            previous_update = ts[pending]
                pending += 1
            result[i] = (X[i]@weights).reshape(6)/10_000
    return result
