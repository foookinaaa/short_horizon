"""Finish the authorized local research run and export measured improvements.

Run the primary sweep (or attach to one). If it misses 0.25, run the
remaining reference-inspired blocks too. Keep a transparent machine-readable
status and never describe an unfinished or below-target run as a success.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/short_horizon'))
from run_quality_research import Research, write_json

DATA = ROOT/'data'
OUT = DATA/'quality_research'
PRIMARY = ['fast_cross', 'timing', 'basis', 'move_probability']
EXTENDED = [*PRIMARY, 'slow_flow', 'fill_cost', 'autocov', 'adaptive']
STATUS = OUT/'status.json'


def research(blocks):
    return Research(argparse.Namespace(data_dir=str(DATA), blocks=blocks))


def summarize(path):
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    cells = report.get('confirmation', {})
    if len(cells) != 12:
        return None
    return dict(report=str(path), baseline=sum(r['baseline'] for r in cells.values())/12,
                candidate=sum(r['candidate'] for r in cells.values())/12,
                feature_count=sum(r['features'] for r in cells.values()))


def status(state, **kwargs):
    write_json(STATUS, dict(state=state, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kwargs))


def tail_has_error(path):
    if not path.exists():
        return False
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size-64_000))
        return b'Traceback (most recent call last)' in stream.read()


def execute(stage, blocks, log):
    command = [sys.executable, '-u', str(ROOT/'src/short_horizon/run_quality_research.py'),
               '--stage', stage, '--threads', '3', '--workers', '2', '--blocks', *blocks]
    with log.open('w') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        while child.poll() is None:
            status(f'running_{stage}', pid=child.pid, blocks=blocks, log=str(log))
            time.sleep(30)
        if child.returncode:
            raise RuntimeError(f'{stage} failed with exit code {child.returncode}; see {log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attach', action='store_true', help='Wait for an already-running primary sweep')
    args = parser.parse_args()
    primary = research(PRIMARY)
    if not args.attach and summarize(primary.path) is None:
        execute('all', PRIMARY, OUT/'research.log')
    while summarize(primary.path) is None:
        if tail_has_error(OUT/'research.log'):
            raise RuntimeError('Primary sweep failed; see research.log')
        status('waiting_for_primary', report=str(primary.path), log=str(OUT/'research.log'))
        time.sleep(30)
    summaries = [summarize(primary.path)]
    chosen_blocks = PRIMARY
    if summaries[0]['candidate'] <= .25:
        execute('all', EXTENDED, OUT/'extended_research.log')
        extended = summarize(research(EXTENDED).path)
        if extended is None:
            raise RuntimeError('Extended sweep returned without all 12 confirmation cells')
        summaries.append(extended)
        if (extended['candidate'], -extended['feature_count']) > (
                summaries[0]['candidate'], -summaries[0]['feature_count']):
            chosen_blocks = EXTENDED
    best = max(summaries, key=lambda r: (r['candidate'], -r['feature_count']))
    config = None
    if best['candidate'] > best['baseline']:
        execute('export', chosen_blocks, OUT/'export.log')
        config = str(research(chosen_blocks).cache/'selected_config.json')
    status('complete_above_target' if best['candidate'] > .25 else 'complete_below_target',
           best=best, comparisons=summaries, config=config, target=.25)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        status('failed', error=str(error))
        raise
