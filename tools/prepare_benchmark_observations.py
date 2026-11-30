"""Build supplied benchmark market inputs in parallel, without reading labels.

Each process builds in a private directory then publishes complete files using
atomic rename. An evaluator may safely build the same day concurrently: both
produce the same source-verified observations and never share a pending file.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import tempfile

os.environ.setdefault('POLARS_MAX_THREADS', '1')
from research_quality_target import TargetResearch, PRIORITY, core


def prepare(job):
    instrument, day = job
    research = TargetResearch()
    engine = research.observations
    destination = engine.cache/'observations'/instrument/f'{day}.parquet'
    metadata = destination.with_suffix('.json')
    signature = core.fingerprint(engine.root, instrument, day)
    if destination.exists() and metadata.exists():
        import json
        if json.loads(metadata.read_text())['sources'] == signature:
            return instrument, day, 'reused'
    with tempfile.TemporaryDirectory(prefix='observation-prep-', dir=research.root) as tmp:
        engine.cache = Path(tmp)
        path = engine.observe(instrument, day, allow_confirmation=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.replace(destination)
        path.with_suffix('.json').replace(metadata)
    return instrument, day, 'built'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instruments', nargs='+', default=PRIORITY)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    days = core.day_range('2026-07-15', '2026-09-14')
    # Reverse order limits duplicated work with a forward-scoring evaluator.
    jobs = [(instrument, day) for instrument in args.instruments for day in reversed(days)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(prepare, jobs), 1):
            if index % 5 == 0 or index == len(jobs):
                print(f'Benchmark observations {index}/{len(jobs)} | {result}', flush=True)


if __name__ == '__main__':
    main()
