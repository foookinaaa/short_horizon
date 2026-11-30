"""Prepare independent, observation-only walking-cost candidate columns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
import execution_impact_features as impact

REVISION = hashlib.sha256(Path(impact.__file__).read_bytes()).hexdigest()[:16]
CACHE = ROOT/'data/quality_target'/('execution-impact-'+REVISION)


def prepare(job):
    import polars as pl
    instrument, day = job
    source = ROOT/'data/book'/instrument/f'{day}.parquet'
    meta = ROOT/'data/meta/daily.parquet'
    signature = [(str(p.relative_to(ROOT)), p.stat().st_size, p.stat().st_mtime_ns) for p in (source, meta)]
    folder = CACHE/instrument
    data, manifest = folder/f'{day}.parquet', folder/f'{day}.json'
    if data.exists() and manifest.exists() and json.loads(manifest.read_text())['sources'] == [list(s) for s in signature]:
        return job
    frame = impact.build(ROOT/'data', instrument, day, pl.read_parquet(source))
    folder.mkdir(parents=True, exist_ok=True)
    pending = data.with_suffix('.tmp.parquet')
    frame.with_columns(pl.exclude('ts').cast(pl.Float32)).write_parquet(pending, compression='zstd')
    pending.replace(data)
    pending = manifest.with_suffix('.tmp.json')
    pending.write_text(json.dumps(dict(sources=signature, revision=REVISION, rows=frame.height)))
    pending.replace(manifest)
    return job


def main():
    from common import TARGET_INSTRUMENTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2025-12-17')
    parser.add_argument('--end', default='2026-07-14')
    parser.add_argument('--instruments', nargs='+', choices=TARGET_INSTRUMENTS, default=TARGET_INSTRUMENTS)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.end > '2026-07-14' or args.start > args.end or args.workers < 1:
        parser.error('Use ordered development dates and positive workers')
    start, stop = map(dt.date.fromisoformat, (args.start, args.end))
    days = [str(start+dt.timedelta(days=i)) for i in range((stop-start).days+1)]
    jobs = [(instrument, day) for instrument in args.instruments for day in days]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, job in enumerate(pool.map(prepare, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f'Execution impact {i}/{len(jobs)} | {job}', flush=True)


if __name__ == '__main__':
    main()
