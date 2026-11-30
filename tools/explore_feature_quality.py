"""Isolated observation-feature pilots that can be adopted at a stage boundary."""
import argparse
import fcntl
import json
import time

import research_quality_target as policy
from research_quality_target import TargetResearch, PRIORITY, HORIZONS, ROOT, core


def wait_for_inputs(research, instrument, specification):
    if specification.get('features') not in ('adaptive', 'adaptive_all', 'combined', 'union_adaptive'):
        return
    fold = policy.fold_window(policy.ORIGINAL_FOLDS[-1:], specification.get('window', 0))[0]
    folder = ROOT/'data/quality_target'/('adaptive-'+research.observations.cache.name+'-'+policy.ADAPTIVE_HASH)/instrument
    days = fold['train']+fold['valid']
    while not all((folder/f'{day}.parquet').exists() and (folder/f'{day}.json').exists() for day in days):
        print('Waiting for adaptive observation cache:', instrument, flush=True)
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--families', nargs='+', choices=('adaptive', 'peer', 'combined', 'linear', 'robust', 'union', 'geometry'), default=['adaptive'])
    parser.add_argument('--instruments', nargs='+', default=PRIORITY)
    parser.add_argument('--horizons', nargs='+', default=HORIZONS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--specifications', nargs='+', help='Limit names within the selected families')
    args = parser.parse_args()
    research = TargetResearch(args.threads)
    suffix = ('linear_'+policy.linear_specifications()[0]['model_revision'] if args.families == ['linear']
              else 'robust' if args.families == ['robust']
              else 'union' if args.families == ['union']
              else 'geometry_'+policy.geometry_specifications()[0]['model_revision'] if args.families == ['geometry']
              else f'{policy.ADAPTIVE_HASH}_{policy.PEER_HASH}')
    research.root = research.root/f'feature_exploration_{suffix}'
    research.root.mkdir(exist_ok=True)
    research.path = research.root/'progress.json'
    policy.STATUS = research.root/'status.json'
    families = dict(adaptive=policy.adaptive_specifications, peer=policy.peer_specifications,
                    combined=policy.combined_specifications, linear=policy.linear_specifications,
                    robust=policy.robust_specifications, union=policy.union_specifications,
                    geometry=policy.geometry_specifications)
    if args.specifications:
        known = {s['name'] for family in args.families for s in families[family]()}
        if set(args.specifications)-known:
            raise ValueError('Unknown specifications for the selected families')
    # A resumed or queued process must wait for the current writer, then read
    # its completed report. The OS releases this advisory lock on any exit.
    with (research.root/'writer.lock').open('a') as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        research.report = (json.loads(research.path.read_text()) if research.path.exists()
                           else dict(trials=[], selected={}, policy_revisions={},
                                     observation_cache=str(research.observations.cache)))
        for family in args.families:
            for instrument in args.instruments:
                for horizon in args.horizons:
                    for specification in families[family]():
                        if args.specifications and specification['name'] not in args.specifications:
                            continue
                        wait_for_inputs(research, instrument, specification)
                        research.evaluate_pilot(instrument, horizon, specification)


if __name__ == '__main__':
    main()
