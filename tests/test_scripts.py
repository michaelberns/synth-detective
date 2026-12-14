# Every experiment script prints its tables again from its saved file
# ("python -m experiments.<script> table"). Nothing is searched for that, so this also
# checks that the scripts start and that their result files can be read.
import os
import subprocess
import sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# script, the file it reads, the synth, something its table has to say
TABLES = [('experiments.run', 'runs/results.json', None, 'median final loss per search'),
          ('experiments.compare_seeds', 'runs/seed_spread.json', None, 'median of all 40 runs'),
          ('experiments.compare_methods', 'runs/compare.csv', None, 'pitch estimate alone is right for'),
          ('experiments.compare_budget', 'runs/compare_budget.csv', None, 'ga_cmaes'),
          ('experiments.compare_floor', 'runs/compare_floor.csv', None, 'floor -60 dB'),
          ('experiments.compare_warm', 'runs/compare_warm.json', None, 'CMA-ES, warm start, with restarts'),
          ('experiments.compare_paper', 'runs/compare_paper.json', None, 'theirs, as published (their audio): NSGA-III'),
          ('experiments.compare_thesis', 'runs/compare_thesis_fm.json', 'fm', 'thesis: WS-NSGA from the LSTM++')]


@pytest.mark.parametrize('script, saved, synth_name, says', TABLES)
def test_table(script, saved, synth_name, says):
    if not os.path.exists(os.path.join(ROOT, saved)):
        pytest.skip(saved + ' is not here')
    env = dict(os.environ)
    env.pop('SYNTH', None)
    if synth_name:
        env['SYNTH'] = synth_name
    done = subprocess.run([sys.executable, '-m', script, 'table'], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert says in done.stdout


def test_launcher_knows_its_steps():
    done = subprocess.run(['bash', 'run_everything.command', 'list'], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for script in sorted(set(t[0] for t in TABLES)) + ['method.warmstart', 'paper_methods.paper_nets']:
        assert script in done.stdout, script
        assert os.path.exists(os.path.join(ROOT, script.replace('.', '/') + '.py'))


def test_one_search_runs_and_reports():
    # the small script behind the debug entries of .vscode/launch.json
    env = dict(os.environ)
    env.pop('SYNTH', None)
    done = subprocess.run([sys.executable, '-m', 'experiments.one_search', 'ga', '--renders', '64'],
                          cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'search ga on sound 4 "bright FM pluck", 64 renders, seed 4' in done.stdout
    assert 'loss at the end:' in done.stdout and 'after 64 renders' in done.stdout


# what show.py prints for each kind of binary file
SHOWN = [('paper_nets/mlp.pt', 'The MLP of the SpiegeLib paper, rebuilt'),
         ('warm/estimator_settings.pt', 'The parameter estimation network of our warm start'),
         ('paper_nets/scale.npz', 'mfcc_frames'),
         ('runs/t04_target.wav', 'The target "bright FM pluck"')]


@pytest.mark.parametrize('saved, says', SHOWN)
def test_show(saved, says):
    if not os.path.exists(os.path.join(ROOT, saved)):
        pytest.skip(saved + ' is not here')
    env = dict(os.environ)
    env.pop('SYNTH', None)
    done = subprocess.run([sys.executable, '-m', 'analysis_tool.show', saved], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert says in done.stdout
