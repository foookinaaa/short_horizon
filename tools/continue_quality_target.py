"""Continue the fixed research stages, keeping below-target outcomes explicit."""
import argparse
import json
import subprocess
import sys
import time

from research_quality_target import (TargetResearch, PRIORITY, HORIZONS, ROOT,
                                    pilot_specifications, core, STATUS)


def state(name, **values):
    core.write_json(ROOT/'data/quality_target/driver_status.json', dict(
        state=name, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values))


def run(stage, suffix='', density_margin=.001):
    log = ROOT/'data/quality_research'/f'target_{stage}{suffix}.log'
    command = [sys.executable, '-u', str(ROOT/'tools/research_quality_target.py'),
               '--stage', stage, '--threads', '8', '--verify-candidates', '1']
    if stage == 'scale' and density_margin is not None:
        command += ['--density-margin', str(density_margin)]
    with log.open('w') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                state('running_'+stage, pid=child.pid, log=str(log))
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
        raise RuntimeError(f'{stage} exited {child.returncode}; see {log}')


def confirmed():
    research = TargetResearch()
    summary = research.confirmation_summary()
    if summary is None:
        raise RuntimeError('Confirmation did not produce all 12 full-grid scores')
    core.write_json(research.root/'confirmation_summary.json', summary)
    if summary['candidate'] >= .25:
        config = research.export()
        state('target_met_configuration_exported', summary=summary, config=str(config))
        core.write_json(STATUS, dict(state='verified_target_met', summary=summary, config=str(config)))
        return True
    state('target_not_met', summary=summary)
    return False


def density_round(suffix=''):
    run('scale', suffix)
    run('diagnostic', suffix+'_dense')
    diagnostic = TargetResearch().diagnostic_summary()
    if diagnostic is not None and diagnostic['score'] >= .25:
        run('verify', suffix+'_dense')
        run('confirm', suffix+'_dense')
        return confirmed()
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attach', action='store_true', help='Wait for the running pilot sweep')
    parser.add_argument('--resume-scale', action='store_true', help='Resume density testing using completed diagnostics')
    args = parser.parse_args()
    if args.resume_scale:
        if not density_round('_resumed'):
            state('needs_next_research_round', progress=str(TargetResearch().path))
        return
    if not args.attach:
        run('pilot')
    else:
        required = {s['name'] for s in pilot_specifications()}
        while True:
            research = TargetResearch()
            complete = all(required <= {r['specification']['name'] for r in research.pilots(i, h)}
                           for i in PRIORITY for h in HORIZONS)
            if complete:
                break
            state('waiting_for_pilots', progress=str(research.path))
            log = ROOT/'data/quality_research/target_pilots.log'
            if log.exists() and 'Traceback (most recent call last)' in log.read_text()[-64_000:]:
                raise RuntimeError('Pilot sweep failed; see target_pilots.log')
            time.sleep(30)
    run('diagnostic')
    diagnostic = TargetResearch().diagnostic_summary()
    if diagnostic is not None and diagnostic['score'] >= .25:
        run('verify')
        run('confirm')
        if confirmed():
            return
    if density_round():
        return
    # The active agent goal continues with further hypotheses. This is
    # deliberately not a success or a completion claim.
    state('needs_next_research_round', progress=str(TargetResearch().path))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state('failed', error=str(error))
        raise
