# Every experiment script prints its tables again from its saved file
# ("python <script>.py table"). Nothing is searched for that, so this also
# checks that the scripts start and that their result files can be read.
import os
import subprocess
import sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# script, the file it reads, the synth, something its table has to say
TABLES = [('run.py', 'runs/results.json', None, 'median final loss per search'),
          ('compare_seeds.py', 'runs/seed_spread.json', None, 'median of all 40 runs'),
          ('compare_methods.py', 'runs/compare.csv', None, 'pitch estimate alone is right for'),
          ('compare_budget.py', 'runs/compare_budget.csv', None, 'ga_cmaes'),
          ('compare_floor.py', 'runs/compare_floor.csv', None, 'floor -60 dB'),
          ('compare_warm.py', 'runs/compare_warm.json', None, 'CMA-ES, warm start, with restarts'),
          ('compare_paper.py', 'runs/compare_paper.json', None, 'theirs, as published (their audio): NSGA-III'),
          ('compare_thesis.py', 'runs/compare_thesis_fm.json', 'fm', 'thesis: WS-NSGA from the LSTM++')]


@pytest.mark.parametrize('script, saved, synth_name, says', TABLES)
def test_table(script, saved, synth_name, says):
    if not os.path.exists(os.path.join(ROOT, saved)):
        pytest.skip(saved + ' is not here')
    env = dict(os.environ)
    env.pop('SYNTH', None)
    if synth_name:
        env['SYNTH'] = synth_name
    done = subprocess.run([sys.executable, script, 'table'], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert says in done.stdout


def test_launcher_knows_its_steps():
    done = subprocess.run(['bash', 'run_everything.command', 'list'], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for script in sorted(set(t[0] for t in TABLES)) + ['warmstart.py', 'paper_nets.py']:
        assert script in done.stdout, script
        assert os.path.exists(os.path.join(ROOT, script))
