"""Continue with peer-flow and binary-hurdle hypotheses after the density round."""
import json
import importlib
import subprocess
import sys
import time

import research_quality_target as policy
from research_quality_target import ROOT, TargetResearch
from continue_quality_target import run, confirmed, state


def pilots(specifications, label):
    log = ROOT/'data/quality_research'/f'target_{label}_pilots.log'
    command = [sys.executable, '-u', str(ROOT/'tools/research_quality_target.py'),
               '--stage', 'pilot', '--threads', '8', '--specifications',
               *[s['name'] for s in specifications]]
    with log.open('w') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                state('running_'+label+'_pilots', pid=child.pid, log=str(log))
                time.sleep(30)
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=30)
            raise
    if child.returncode:
        raise RuntimeError(f'{label} pilots exited {child.returncode}; see {log}')


def check(label):
    run('diagnostic', '_'+label)
    summary = TargetResearch().diagnostic_summary()
    if summary is not None and summary['score'] >= .25:
        run('verify', '_'+label)
        run('confirm', '_'+label)
        return confirmed()
    return False


def main():
    status = ROOT/'data/quality_target/driver_status.json'
    while True:
        current = json.loads(status.read_text())
        if current['state'] == 'target_met_configuration_exported':
            return
        if current['state'] == 'failed':
            raise RuntimeError(f'Previous research stage failed: {current}')
        if current['state'] == 'needs_next_research_round':
            break
        time.sleep(30)
    # Diagnose between hypotheses so a sufficient improvement can proceed to
    # proper verification without waiting for unrelated experiments to finish.
    # Read the current candidate policy after the waiting stage, so additions
    # made during a long-running preceding batch need no controller restart.
    importlib.reload(policy)
    for label, specifications in policy.next_round_groups():
        pilots(specifications, label)
        if check(label):
            return
        if label == 'adaptive':
            # The reference's adaptive linear forecasts are a substantial
            # missing input. Test their winning development settings at the
            # existing density before waiting for unrelated hypotheses.
            run('scale', '_adaptive')
            if check('adaptive_dense'):
                return
    run('scale', '_new_hypotheses')
    if check('new_hypotheses_dense'):
        return
    state('needs_third_research_round', progress=str(TargetResearch().path))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state('failed', error=str(error))
        raise
