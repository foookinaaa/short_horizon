"""Screen matched tree/objective variants, expand gains, then score all12."""
import json
import subprocess
import sys
import time

import research_quality_target as policy
from continue_quality_target import run, confirmed, state
from next_quality_round import pilots, check


def main():
    specifications = policy.geometry_specifications()
    revision = specifications[0]['model_revision']
    log = policy.ROOT/'data/quality_research/third_geometry_screen.log'
    command = [sys.executable, '-u', 'tools/explore_feature_quality.py', '--families', 'geometry',
               '--instruments', '1000PEPEUSDT_PERP', '--horizons', 'y_500ms', 'y_8s', '--threads', '4']
    with log.open('a') as stream:
        child = subprocess.Popen(command, cwd=policy.ROOT, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                state('running_geometry_screen', pid=child.pid, log=str(log))
                time.sleep(30)
        except BaseException:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=30)
            raise
    if child.returncode:
        raise RuntimeError(f'Geometry screen failed; see {log}')
    research = policy.TargetResearch()
    private = research.root/f'feature_exploration_geometry_{revision}/progress.json'
    rows = json.loads(private.read_text())['trials']
    comparisons = []
    for row in rows:
        if row['specification'] not in specifications:
            continue
        daily = row['specification']['params']['normalize_training_days']
        variant = 'lightgbm_day_normalized' if daily else 'lightgbm'
        controls = [r for r in research.pilots(row['instrument'], row['horizon'])
                    if r['specification'].get('features') == 'combined'
                    and r['specification'].get('variant') == variant
                    and r['specification'].get('cap') == 2_000_000
                    and r['specification'].get('window') == 180]
        if not controls:
            raise ValueError('Missing matched combined-input development control')
        gain = row['score']-controls[0]['score']
        comparisons.append(dict(name=row['specification']['name'], instrument=row['instrument'],
                                horizon=row['horizon'], score=row['score'], gain=gain))
    keep = {r['name'] for r in comparisons if r['gain'] >= .0005}
    policy.core.write_json(research.root/'third_geometry_screen.json', dict(
        development_only=True, expansion_threshold=.0005, comparisons=comparisons,
        retained_names=sorted(keep), model_revision=revision))
    if keep:
        pilots([s for s in specifications if s['name'] in keep], 'third_geometry')
        if check('third_geometry'):
            return
        run('scale', '_third_geometry')
        if check('third_geometry_dense'):
            return
    state('needs_fourth_research_round', screen=str(research.root/'third_geometry_screen.json'))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state('failed', error=str(error))
        raise
