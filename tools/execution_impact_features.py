"""Separate conservative walking costs from quote-denominated depth buckets.

Inspired by Albers et al. (2021), equations3–4. Bucket edges bound prices;
they do not reveal exact L2 prices or executable fills. No labels are read.
"""
from pathlib import Path
import numpy as np
import polars as pl

from quality_features import _edges
from regime_features import _validate_timestamps

NAMES = tuple(f'q5_{kind}_{size}' for size in ('small', 'large')
              for kind in ('buy_impact_bps', 'sell_impact_bps', 'incomplete'))


def impact_bounds(book, edges, notional):
    edges = np.asarray(edges, float)
    if (edges.shape != (11,) or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0) or edges[0] <= 0 or edges[-1] >= 10_000
            or not np.isfinite(notional) or notional <= 0):
        raise ValueError('Need increasing positive bucket edges and positive notional')
    bid, ask = (book[c].to_numpy().astype(float) for c in ('bid_px', 'ask_px'))
    mid = (bid+ask)/2
    good_quote = np.isfinite(bid+ask) & (bid > 0) & (ask >= bid)
    costs, missing = [], []
    for side, direction, best in [('ask', 1, ask), ('bid', -1, bid)]:
        volume = book.select([f'{side}_v{k:02d}' for k in range(1, 12)]).to_numpy().astype(float)
        valid = good_quote & np.isfinite(volume).all(axis=1) & (volume >= 0).all(axis=1)
        clean = np.where(np.isfinite(volume) & (volume >= 0), volume, 0.)
        before = np.cumsum(clean, axis=1)-clean
        take = np.minimum(np.maximum(notional-before, 0.), clean)
        prices = mid[:, None]*(1+direction*edges/10_000)
        # Volumes are quote currency: base acquired/consumed is quote/price.
        base = np.sum(np.divide(take, prices, out=np.zeros_like(take), where=prices > 0), axis=1)
        complete = valid & (clean.sum(axis=1) >= notional) & (base > 0)
        average = np.divide(notional, base, out=np.ones(len(base)), where=base > 0)
        ratio = (np.divide(average, best, out=np.ones(len(base)), where=best > 0)
                 if side == 'ask' else np.divide(best, average))
        costs.append(np.where(complete, np.maximum(10_000*(ratio-1), 0.), 0.))
        missing.append(~complete)
    return costs[0], costs[1], (missing[0] | missing[1]).astype(float)


def build(root, instrument, day, book, selected=None):
    names = NAMES if selected is None else tuple(selected)
    if len(set(names)) != len(names) or not set(names) <= set(NAMES):
        raise ValueError('Select unique known execution-impact features')
    book = book.sort('ts')
    _validate_timestamps(book)
    values = {n: np.full(book.height, float('incomplete' in n)) for n in NAMES}
    metadata = Path(root)/'meta/daily.parquet'
    edges = (_edges(str(metadata.resolve()), metadata.stat().st_mtime_ns).get((instrument, day))
             if metadata.exists() else None)
    if edges is not None:
        amounts = (100_000, 500_000) if instrument.startswith(('BTC', 'ETH')) else (20_000, 100_000)
        for size, amount in zip(('small', 'large'), amounts):
            buy, sell, incomplete = impact_bounds(book, edges, amount)
            for kind, value in [('buy_impact_bps', buy), ('sell_impact_bps', sell), ('incomplete', incomplete)]:
                values[f'q5_{kind}_{size}'] = value
    return pl.DataFrame({'ts': book['ts'], **{n: values[n] for n in names}})
