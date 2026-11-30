"""Prepare slow/adaptive observation-only features for prioritized pilots."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from research_quality_target import TargetResearch, ORIGINAL_FOLDS, PRIORITY, core


def prepare(job):
    instrument, day, kind = job
    research = TargetResearch()
    dict(peer=research.peer, extra=research.extra, adaptive=research.adaptive)[kind](instrument, day)
    return instrument, day


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instruments', nargs='+', default=[PRIORITY[0]])
    parser.add_argument('--start', default=ORIGINAL_FOLDS[-1]['train'][-90])
    parser.add_argument('--end', default=ORIGINAL_FOLDS[-1]['valid'][-1])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--features', choices=('extra', 'peer', 'adaptive'), default='extra')
    args = parser.parse_args()
    if args.end > '2026-07-14':
        parser.error('Prepare development features only; confirmation comes after selection')
    jobs = [(instrument, day, args.features) for instrument in args.instruments
            for day in core.day_range(args.start, args.end)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (instrument, day) in enumerate(pool.map(prepare, jobs), 1):
            if index % 5 == 0 or index == len(jobs):
                print(f'Extra features {index}/{len(jobs)} | {instrument} {day}', flush=True)


if __name__ == '__main__':
    main()
