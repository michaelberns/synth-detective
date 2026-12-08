# Our warm start against the warm start of Shier's thesis, in the set up of the thesis.
#
# J. Shier, "The synthesizer programming problem: improving the usability of
# sound synthesizers", M.Sc. thesis, University of Victoria, 2021, chapter 5.
# The thesis is where the warm start comes from. Its hybrid (WS-NSGA) lets a
# network predict the settings and starts a short NSGA-III from there. It
# reaches the error of the plain NSGA-III in 40 % of the time.
#
# The thesis works with far fewer renders than our other experiments: its
# NSGA-III has 100 candidates and 25 generations (about 2000 renders), its
# WS-NSGA 100 candidates and 10 generations (about 850). So this experiment
# gives our searches the same two numbers of renders, and tests the way the
# thesis does: on 250 sounds made by the synth itself from random settings,
# where an exact match exists, scored with the MFCC error and the error of
# the settings.
#
#   SYNTH=fm python compare_thesis.py -j 8   the FM synth, writes runs/compare_thesis_fm.json
#   python compare_thesis.py -j 8            our own synth, writes runs/compare_thesis.json
#   python compare_thesis.py table           prints the tables again from the saved files
#   python compare_thesis.py quick           a small test: 6 sounds, networks from the quick folders
#
# The result file is written after every run. Started again, the script only
# does what is not in the file yet.
#
# What is not the same as in the thesis:
#   - the synth. The thesis uses Dexed with 7 free settings. Ours is a copy
#     of the Dexed set up of the paper with 5 settings (synth_fm.py), or our
#     own synth. So the numbers of the thesis are printed for reference only.
#   - the networks. The thesis starts from its MFCC-LSTM++ (7 highway layers,
#     trained on 80000 sounds). Here it is the LSTM++ of the paper
#     (paper_nets.py), and in a second row our own estimator.
#   - the code of the WS-NSGA is not public. It is rebuilt from the text
#     (run_thesis_ws_nsga in paper_search.py).

import functools
import glob
import importlib.util
import json
import os
import statistics
import sys
import time
import numpy as np
import torch

import synth
import warmstart
import paper_nets
from synth import render, rand, N_PARAMS
from losses import multiscale_floor
from search import run_cmaes, run_estimate, run_warm_cmaes, run_warm_cmaes_restarts
from paper_nets import run_their_net
from paper_search import run_their_nsga, run_thesis_nsga, run_thesis_ws_nsga, sound, mfcc_error
from parallel import jobs_from_args, pmap

N_TARGETS = 250       # as in the thesis
TARGET_SEED = 52021   # no other script uses it
SHORT = 850           # renders of the WS-NSGA of the thesis
MEDIUM = 2000         # renders of the NSGA-III of the thesis
LONG = 10000          # renders of our other experiments

# name, search, what it needs, renders it gets (None: the search has its own number), name in the tables.
# needs: 'net' is our estimator (warmstart.py), 'their_nets' the networks of the paper (paper_nets.py),
# 'deap' the package the searches of the thesis are built on
METHODS = [
    ('estimate', run_estimate, ('net',), 1, 'our estimator alone'),
    ('their_bi_lstm', run_their_net('bi_lstm'), ('their_nets',), 1, 'LSTM++ of the paper alone'),
    ('thesis_nsga', run_thesis_nsga, ('deap',), None, 'thesis: NSGA-III (100 candidates, 25 generations)'),
    ('thesis_ws_nsga', run_thesis_ws_nsga, ('deap', 'their_nets'), None,
     'thesis: WS-NSGA from the LSTM++ (10 generations)'),
    ('thesis_ws_nsga_ours', functools.partial(run_thesis_ws_nsga, net='ours'), ('deap', 'net'), None,
     'thesis: WS-NSGA from our estimator (10 generations)'),
    ('warm_cmaes_short', run_warm_cmaes, ('net',), SHORT, 'ours: CMA-ES, warm start, %d renders' % SHORT),
    ('cmaes_short', run_cmaes, (), SHORT, 'ours: CMA-ES, cold start, %d renders' % SHORT),
    ('warm_cmaes_medium', run_warm_cmaes, ('net',), MEDIUM, 'ours: CMA-ES, warm start, %d renders' % MEDIUM),
    ('cmaes_medium', run_cmaes, (), MEDIUM, 'ours: CMA-ES, cold start, %d renders' % MEDIUM),
    ('warm_cmaes_restarts_medium', run_warm_cmaes_restarts, ('net',), MEDIUM,
     'ours: CMA-ES, warm start, with restarts, %d renders' % MEDIUM),
    # for reference, the numbers of renders of our other experiments
    ('warm_cmaes_long', run_warm_cmaes, ('net',), LONG, 'ours: CMA-ES, warm start, %d renders' % LONG),
    ('warm_cmaes_restarts_long', run_warm_cmaes_restarts, ('net',), LONG,
     'ours: CMA-ES, warm start, with restarts, %d renders' % LONG),
    ('their_nsga', run_their_nsga, ('deap',), None, 'paper: NSGA-III (300 candidates, 100 generations)'),
]
# these get the target the way the features of the paper are made for, at 44.1 kHz
THEIR_FEATURES = ('their_bi_lstm', 'thesis_nsga', 'thesis_ws_nsga', 'thesis_ws_nsga_ours', 'their_nsga')

# table 5.2 of the thesis: MFCC error and error of the settings, mean and spread over its 250 sounds.
# Dexed with 7 settings, so not our synth. time per sound on a laptop of 2013
THESIS = [('MFCC-LSTM++ alone', 4.1, 3.9, 0.1483, 0.0552, '0.07 s'),
          ('genetic algorithm (100 candidates, 25 generations)', 4.0, 3.0, 0.2400, 0.0881, '41 s'),
          ('NSGA-III (100 candidates, 25 generations)', 1.4, 2.5, 0.2120, 0.0897, '75 s'),
          ('WS-NSGA (10 generations)', 1.3, 1.8, 0.1511, 0.0604, '30 s')]


def out_path(name, quick):
    return os.path.join('runs', 'compare_thesis%s%s.json' % ('' if name == 'own' else '_' + name, '_quick' if quick else ''))


def get_target(i, n):
    """Test sound i: random settings, the sound for our searches, and the sound at 44.1 kHz."""
    p = rand(n, N_PARAMS, generator=torch.Generator().manual_seed(TARGET_SEED))[i]
    with torch.no_grad():
        return p, render(p[None, :]), sound(p[None, :])[0]


def run_one(task):
    """One method on one test sound. task = (number, number of sounds, method, folders of the networks)."""
    i, n, name, folders = task
    warmstart.OUT, paper_nets.OUT = folders
    search, budget = {m[0]: (m[1], m[3]) for m in METHODS}[name]
    p_true, target, t44 = get_target(i, n)
    more = {'target_full': t44} if name in THEIR_FEATURES else {}
    if budget not in (None, 1):
        more['budget'] = budget
    t0 = time.time()
    best, history = search(target, multiscale_floor, seed=300 + i, **more)
    seconds = time.time() - t0
    with torch.no_grad():
        loss = multiscale_floor(render(best[None, :]), target).item()
    row = {'target': i, 'method': name, 'renders': history[-1][0], 'seconds': seconds, 'loss': loss,
           'mfcc': mfcc_error(t44, sound(best[None, :])[0][:len(t44)]),
           'param_error': (best - p_true).abs().mean().item(), 'params': best.tolist()}
    print('%3d  %-20s mfcc error %6.2f   setting error %.3f   %6d renders   %4.0f s' % (
        i, name, row['mfcc'], row['param_error'], row['renders'], seconds), flush=True)
    return row


def summarise(files):
    labels = {m[0]: m[4] for m in METHODS}
    print()
    print('### the thesis, as published: Dexed with 7 settings, 250 sounds (for reference, not our synth)')
    print()
    print('| method | MFCC error, mean | spread | setting error, mean | spread | time per sound |')
    print('| --- | --- | --- | --- | --- | --- |')
    for label, m, ms, p, ps, t in THESIS:
        print('| %s | %.1f | %.1f | %.3f | %.3f | %s |' % (label, m, ms, p, ps, t))
    for saved in files:
        rows = saved['rows']
        n = len(set(r['target'] for r in rows))
        base = {r['target']: r['mfcc'] for r in rows if r['method'] == 'thesis_nsga'}
        print()
        print('### %s, %d sounds made by the synth from random settings' % (
            'our own synth' if saved['synth'] == 'own' else 'the FM synth', n))
        print()
        print('better: on how many sounds the MFCC error is lower than that of the NSGA-III of the thesis')
        print()
        print('| method | renders, median | seconds, median | MFCC error, mean | spread | MFCC error, median | '
              'setting error, mean | spread | floor loss, median (our measure) | better |')
        print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
        for name in [m[0] for m in METHODS]:
            r = [x for x in rows if x['method'] == name]
            if not r:
                continue
            mfcc = [x['mfcc'] for x in r]
            err = [x['param_error'] for x in r]
            better = '-'
            if base and name != 'thesis_nsga':
                both = [x for x in r if x['target'] in base]
                better = '%d of %d' % (sum(x['mfcc'] < base[x['target']] for x in both), len(both))
            print('| %s | %d | %.1f | %.2f | %.2f | %.2f | %.3f | %.3f | %.2f | %s |' % (
                labels[name], statistics.median([x['renders'] for x in r]), statistics.median([x['seconds'] for x in r]),
                np.mean(mfcc), np.std(mfcc), statistics.median(mfcc), np.mean(err), np.std(err),
                statistics.median([x['loss'] for x in r]), better))


def saved_files(quick):
    files = []
    for path in sorted(glob.glob(os.path.join('runs', 'compare_thesis*.json'))):
        if path.endswith('_quick.json') == quick:
            with open(path) as f:
                files.append(json.load(f))
    return files


def main():
    jobs, args = jobs_from_args(sys.argv[1:])
    quick = 'quick' in args
    if 'table' in args:
        summarise(saved_files(quick))
        return
    n = 6 if quick else N_TARGETS
    out = out_path(synth.NAME, quick)
    folders = tuple(m.OUT + '_quick' if quick else m.OUT for m in (warmstart, paper_nets))
    have = {'net': os.path.exists(os.path.join(folders[0], 'estimator_settings.pt')),
            'their_nets': os.path.exists(os.path.join(folders[1], 'bi_lstm.pt')),
            'deap': importlib.util.find_spec('deap') is not None}
    for need, text in (('net', 'no trained estimator in %s/. warmstart.py trains it.' % folders[0]),
                       ('their_nets', 'no networks of the paper in %s/. paper_nets.py trains them.' % folders[1]),
                       ('deap', 'the package deap is missing. pip install deap')):
        if not have[need]:
            print(text + ' What needs it is left out.')

    # a run that was stopped goes on where it was: what is in the saved file is not done again
    saved = {'synth': synth.NAME, 'sounds': n, 'rows': []}
    if os.path.exists(out):
        with open(out) as f:
            old = json.load(f)
        if old.get('synth') == synth.NAME and old.get('sounds') == n:
            saved['rows'] = old['rows']
            print('%d results are in %s already and are kept' % (len(saved['rows']), out), flush=True)
    done = set((r['target'], r['method']) for r in saved['rows'])
    # method by method, so the short searches of the thesis are done first and the long ones last
    tasks = [(i, n, name, folders) for name, search, needs, budget, label in METHODS for i in range(n)
             if all(have[k] for k in needs) and (i, name) not in done
             and not (quick and name in ('warm_cmaes_long', 'warm_cmaes_restarts_long', 'their_nsga'))]      # the small test leaves the long ones out
    print('%d runs to do' % len(tasks), flush=True)
    os.makedirs('runs', exist_ok=True)
    for row in pmap(run_one, tasks, jobs, in_order=False):
        saved['rows'].append(row)
        with open(out, 'w') as f:        # written after every run
            json.dump(saved, f)
    summarise(saved_files(quick))


if __name__ == '__main__':
    main()
