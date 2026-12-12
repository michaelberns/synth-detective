# The numbers of "Results in short" in the README, computed again from the
# result files in runs/. If an experiment is run again and a number moves,
# this test says so, and the README and viewer/theory.html have to follow.
import json
import os
import statistics
import pytest


def rows(name):
    path = os.path.join('runs', name)
    if not os.path.exists(path):
        pytest.skip(path + ' is not here')
    with open(path) as f:
        return json.load(f)['rows']


def two(x):
    return '%.2f' % x


def test_against_the_paper():
    """Their 25 targets on the FM synth, MFCC error: mean and median."""
    fm = [r for r in rows('compare_paper_fm.json') if r.get('synth') == 'fm']
    want = {'their_nsga_full': ('0.58', '0.44'), 'their_nsga': ('1.13', '1.24'), 'cmaes': ('1.04', '0.30'),
            'warm_cmaes': ('0.25', '0.15'), 'warm_cmaes_restarts': ('0.23', '0.09')}
    for method, (mean, median) in want.items():
        e = [r['mfcc'] for r in fm if r['method'] == method]
        assert len(e) == 25, method
        assert (two(statistics.mean(e)), two(statistics.median(e))) == (mean, median), method
    published = [r['mfcc'] for r in rows('compare_paper.json') if r['method'] == 'nsga' and r.get('synth') == 'dexed']
    assert len(published) == 25
    assert (two(statistics.mean(published)), two(statistics.median(published))) == ('0.89', '0.82')


def test_against_the_thesis():
    """250 sounds made by the synth: MFCC error, and on how many sounds a method beats the NSGA-III of the thesis."""
    saved = rows('compare_thesis_fm.json')
    base = {r['target']: r['mfcc'] for r in saved if r['method'] == 'thesis_nsga'}
    assert len(base) == 250 and two(statistics.mean(base.values())) == '2.56'
    want = {'thesis_ws_nsga': ('2.83', 89), 'warm_cmaes_short': ('1.60', 205), 'warm_cmaes_medium': ('0.32', 242),
            'warm_cmaes_long': ('0.21', 242), 'warm_cmaes_restarts_long': ('0.04', 249), 'their_nsga': ('0.57', 249)}
    for method, (mean, better) in want.items():
        r = [x for x in saved if x['method'] == method]
        assert len(r) == 250, method
        assert two(statistics.mean(x['mfcc'] for x in r)) == mean, method
        assert sum(x['mfcc'] < base[x['target']] for x in r) == better, method


def test_on_recorded_notes_and_own_targets():
    """8 sounds with five seeds each on our own synth: median loss, and how many runs are in tune."""
    saved = rows('compare_warm.json')
    notes = {'their_ga_full': ('6.93', 0), 'their_nsga_full': ('5.90', 10), 'thesis_nsga': ('6.23', 4),
             'thesis_ws_nsga': ('6.90', 1), 'cmaes': ('2.88', 40), 'warm_cmaes': ('3.07', 40),
             'warm_cmaes_restarts': ('2.99', 40)}
    for method, (loss, in_tune) in notes.items():
        r = [x for x in saved if x['kind'] == 'note' and x['method'] == method]
        assert len(r) == 40, method
        assert two(statistics.median(x['loss'] for x in r)) == loss, method
        assert sum(abs(x['card']['pitch_cents']) < 10 for x in r) == in_tune, method
    own = {'their_ga_full': ('8.62', 8), 'their_nsga_full': ('2.39', 32), 'cmaes': ('0.21', 35), 'warm_cmaes': ('0.02', 40)}
    for method, (loss, pitch_right) in own.items():
        r = [x for x in saved if x['kind'] == 'synth' and x['method'] == method]
        assert len(r) == 40, method
        assert two(statistics.median(x['loss'] for x in r)) == loss, method
        assert sum(abs(x['pitch_st']) < 0.5 for x in r) == pitch_right, method
