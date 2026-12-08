# How do our searches compare with the SpiegeLib paper, on their own sounds?
#
# Shier, Tzanetakis and McNally (2020) put the data of their FM sound match
# experiment online: 25 target sounds from the Dexed synth, the matches of
# their six methods as audio, and their scores.
#   https://doi.org/10.5281/zenodo.3722784   (CC BY 4.0)
#
# This script
#   1. downloads that data once (33 MB) into sounds/paper/
#   2. runs our searches on their 25 targets, and their six methods rebuilt
#   3. scores every match, theirs and ours, with their measure: the mean
#      absolute error of 20 MFCCs. mfcc() below is that measure written out
#      (it is librosa.feature.mfcc, as SpiegeLib calls it). Before anything
#      else their 150 published scores are recomputed from their audio to
#      check it.
#   4. also scores every match, theirs and ours, with our measures
#   5. adds their targets and all matches to the viewer
#
#   python compare_paper.py -j 8            our own synth, writes runs/compare_paper.json
#   SYNTH=fm python compare_paper.py -j 8   the FM synth (synth_fm.py), writes runs/compare_paper_fm.json
#   python compare_paper.py table           prints the table from the saved files of both synths
#   python compare_paper.py rescore         scores the saved matches again, without searching
#   python compare_paper.py quick           a small test: 4 targets, 1000 renders, networks from the quick folders
#
# The result file is written after every run. Started again, the script only
# does what is not in the file yet.
#
# The six methods of the paper also run here on our synths, rebuilt from
# their source: the four networks (paper_nets.py, trained on sounds of the
# synth in use) and the two searches (paper_search.py). So their methods and
# ours can be compared on the same synth, which their published audio (from
# Dexed itself) does not allow for our own synth.
#
# What is not equal, and why the numbers need care:
# - Their sounds come from Dexed, and their methods search Dexed. A perfect
#   match exists for them. Our own synth can not make these sounds (it has no
#   sine wave). The FM synth is built like their Dexed set up and can.
# - Their measure counts everything down to 80 dB under the loudest point.
#   Their files have very quiet extra tones there (72 dB and more under the
#   peak, the same in every file) that only their chain of programs makes.
#   So the measure is also given with a range of 60 dB.
# - Our own synth is 16 kHz, so its matches have nothing above 8 kHz. For it
#   their measure is also given with that band removed from all sounds. The
#   FM synth makes its match at 44.1 kHz like Dexed.
# - Their note is held for the whole second. Our own synth lets go after 0.7 s.

import glob
import importlib.util
import json
import os
import sys
import time
import urllib.request
import zipfile
import numpy as np
import scipy.fft
import scipy.signal
import soundfile
import torch

import synth
import warmstart
from synth import render, N
from losses import multiscale_floor, log_spectral_distance, match_level, LOSSES
from search import run_cmaes, run_ga_cmaes, run_grad, run_estimate, run_warm_cmaes, run_warm_grad, more_renders
from search import run_warm_cmaes_restarts
import paper_nets
from paper_nets import run_their_net
from paper_search import run_their_ga, run_their_nsga, to_44k, mfcc_error
from paper_search import run_cmaes_mfcc, run_warm_cmaes_mfcc, run_cmaes_two_stage, run_warm_cmaes_two_stage, run_warm_nsga
from evaluate import report_card
from run import save_wav, reference
from parallel import jobs_from_args, pmap

URL = 'https://zenodo.org/records/3722784/files/evaluation.zip?download=1'
DATA = os.path.join('sounds', 'paper')
N_TARGETS = 25
BUDGET = 10000
NOTE_HZ = 440 * 2 ** ((48 - 69) / 12)      # every target is midi note 48
# with the second synth the matches get its name in front, so both sets can stand side by side in the viewer
PREFIX = '' if synth.NAME == 'own' else synth.NAME + '_'

# their six methods: folder in the data, name in the tables. the order is the order in their score file
THEIRS = [('mlp', 'MLP'), ('lstm', 'LSTM'), ('bi_lstm', 'LSTM++'), ('cnn', 'CNN'),
          ('ga', 'genetic algorithm'), ('nsga', 'NSGA-III')]
# ours: name, search, what it needs, name in the tables. needs: 'net' is our network (warmstart.py),
# 'their_nets' the networks of the paper (paper_nets.py), 'deap' the package their searches are built on
OURS = [('estimate', run_estimate, ('net',), 'network estimate alone, no search'),
        ('cmaes', run_cmaes, (), 'CMA-ES, cold start'),
        ('ga_cmaes', run_ga_cmaes, (), 'genetic then CMA-ES, cold start'),
        ('warm_cmaes', run_warm_cmaes, ('net',), 'CMA-ES, warm start'),
        ('warm_cmaes_restarts', run_warm_cmaes_restarts, ('net',), 'CMA-ES, warm start, with restarts'),
        ('grad', run_grad, (), 'gradient, cold start'),
        ('warm_grad', run_warm_grad, ('net',), 'gradient, warm start')]
# the six methods of the paper, rebuilt from their source and run on the synth in use
REBUILT = [('their_' + name, run_their_net(name), ('their_nets',), label) for name, label in THEIRS[:4]]
REBUILT += [('their_ga', run_their_ga, ('deap',), 'genetic algorithm'), ('their_nsga', run_their_nsga, ('deap',), 'NSGA-III')]
# combinations of their parts and ours (the last block of paper_search.py)
MIXED = [('cmaes_mfcc', run_cmaes_mfcc, (), 'CMA-ES with their objective, cold start'),
         ('warm_cmaes_mfcc', run_warm_cmaes_mfcc, ('net',), 'CMA-ES with their objective, warm start'),
         ('cmaes_two_stage', run_cmaes_two_stage, (), 'CMA-ES, their objective then our loss, cold start'),
         ('warm_cmaes_two_stage', run_warm_cmaes_two_stage, ('net',), 'CMA-ES, their objective then our loss, warm start'),
         ('warm_nsga', run_warm_nsga, ('net', 'deap'), 'NSGA-III, warm start')]
# ours with 2.5 times the renders (25000), a little more than NSGA-III of the paper uses
LONGER = [('cmaes_25k', more_renders(run_cmaes), (), 'CMA-ES, cold start'),
          ('warm_cmaes_25k', more_renders(run_warm_cmaes), ('net',), 'CMA-ES, warm start'),
          ('warm_cmaes_two_stage_25k', more_renders(run_warm_cmaes_two_stage), ('net',),
           'CMA-ES, their objective then our loss, warm start')]
# these run their own 100 generations, 20000 to 23000 renders. what they would give back at our
# number of renders is noted on the way (the same name), the end gets _full
THEIR_SEARCHES = ('their_ga', 'their_nsga', 'warm_nsga')
# of the combinations only this one goes into the viewer, the list under a target is long enough
MIXED_IN_VIEWER = ['warm_cmaes_two_stage']


# ---------------------------------------------------------------- their data

def get_data():
    """Downloads and unpacks the data of the paper, once."""
    if os.path.exists(os.path.join(DATA, 'evaluation', 'audio', 'output_0.wav')):
        return
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, 'evaluation.zip')
    if not os.path.exists(path):
        print('downloading the data of the paper (33 MB)', flush=True)
        urllib.request.urlretrieve(URL, path)
    with zipfile.ZipFile(path) as z:
        z.extractall(DATA)


def read(path):
    x, sr = soundfile.read(path, dtype='float32')
    assert sr == 44100, path
    return x


def their_match(method, i):
    # the file names are not regular (ga_predicition_3.wav), so look for the number
    return read(glob.glob(os.path.join(DATA, 'evaluation', method, '*_%d.wav' % i))[0])


def to_16k(x):
    """44.1 kHz -> 16 kHz, cut or padded to the one second our synth makes."""
    y = scipy.signal.resample_poly(x, 160, 441)[:N]
    return np.pad(y, (0, N - len(y)))


def below_8k(x):
    """The same sound with everything above 8 kHz removed."""
    return to_44k(to_16k(x), len(x))


# ---------------------------------------------------------------- their measure

def check_measure():
    """Recomputes their published scores from their audio. Returns the largest difference."""
    with open(os.path.join(DATA, 'evaluation', 'evaluation_scores.json')) as f:
        published = json.load(f)
    worst = 0.0
    for i in range(N_TARGETS):
        target = read(os.path.join(DATA, 'evaluation', 'audio', 'output_%d.wav' % i))
        for k, (method, label) in enumerate(THEIRS):
            ours = mfcc_error(target, their_match(method, i))
            worst = max(worst, abs(ours - published['target_%d' % i]['source_%d' % k]['mean_abs_error']))
    return worst


# ---------------------------------------------------------------- the experiment

def prepare(i):
    """Target number i: at 44.1 kHz as in their file, and as the search gets it."""
    t44 = read(os.path.join(DATA, 'evaluation', 'audio', 'output_%d.wav' % i))
    # their sounds are quiet (peak about 0.13). for the search the target is at 16 kHz
    # and at the peak level of our synths. matches are scaled back for their measure.
    t16 = to_16k(t44)
    gain = 0.9 / (np.abs(t16).max() + 1e-8)
    return t44, torch.tensor(t16 * gain, dtype=torch.float64)[None, :], gain


def score(row, t44, target, m16, m44):
    """All scores of one match. m16: at 16 kHz and at the level of the search target,
    shape (1, N). m44: at 44.1 kHz and at the level of their file."""
    with torch.no_grad():
        row['loss'] = multiscale_floor(m16, target).item()
        row['lsd'] = log_spectral_distance(m16, target).item()
    row['mfcc'] = mfcc_error(t44, m44)                                   # as published
    row['mfcc_60'] = mfcc_error(t44, m44, range_db=60)
    row['mfcc_low'] = mfcc_error(below_8k(t44), below_8k(m44))           # everything above 8 kHz removed from both
    row['card'] = report_card(target, m16)
    return row


def our_match(params, t44, target, gain):
    """The sound of settings of the synth in use: at 16 kHz for our measures, at 44.1 kHz for theirs."""
    with torch.no_grad():
        m16 = match_level(render(params[None, :]), target)
        if synth.NAME == 'fm':
            # this synth makes its sound at 44.1 kHz, like Dexed. brought to the loudness of their file
            m44 = synth.render_full(params[None, :]).numpy().flatten()[:len(t44)]
            m44 = m44 * np.sqrt((t44 ** 2).mean() / (m44 ** 2).mean())
        else:
            m44 = to_44k(m16.numpy().flatten() / gain, len(t44))
    return m16, m44


def their_rows(i):
    """The six matches of the paper for target i, with all scores."""
    t44, target, gain = prepare(i)
    rows, shown = [], []
    for method, label in THEIRS:
        m44 = their_match(method, i)
        m16 = torch.tensor(to_16k(m44) * gain, dtype=torch.float64)[None, :]
        rows.append(score({'target': 'paper_%02d' % i, 'method': method, 'synth': 'dexed'}, t44, target, m16, m44))
        shown.append({'name': 'paper_' + method, 'audio': m16.numpy().flatten().tolist(), 'params': None, 'history': []})
    return rows, shown


def run_one(task):
    """One method on one of their targets, with the synth in use.
    task = (number, method, budget, full, folders of the networks)."""
    i, name, budget, full, folders = task
    warmstart.OUT, paper_nets.OUT = folders
    search = {m[0]: m[1] for m in OURS + REBUILT + MIXED + LONGER}[name]
    tid = 'paper_%02d' % i
    t44, target, gain = prepare(i)
    rows, shown = [], []
    t0 = time.time()

    def done(name, best, history, seconds, in_viewer=True):
        m16, m44 = our_match(best, t44, target, gain)
        row = score({'target': tid, 'method': name, 'synth': synth.NAME, 'seconds': seconds, 'renders': history[-1][0],
                     'params': best.tolist()}, t44, target, m16, m44)
        rows.append(row)
        if history[-1][0] == 1:
            history = [(1, history[0][1]), (budget, history[0][1])]      # an estimate is a flat line in the loss plot
        if in_viewer:
            shown.append({'name': PREFIX + name.replace('_full', ''), 'audio': m16.numpy().flatten().tolist(),
                          'params': best.tolist(), 'history': [list(h) for h in history],
                          'budget': max(budget, history[-1][0])})
        print('%-9s %-15s loss %7.4f   mfcc error %6.2f   %6d renders   %4.0f s' % (
            tid, name, row['loss'], row['mfcc'], row['renders'], seconds), flush=True)

    # whatever uses the features of the paper gets the target the way they are made for: at 44.1 kHz.
    # with the FM synth that is their file itself, the synth plays at the level of Dexed
    their_target = t44 if synth.NAME == 'fm' else None
    if name in THEIR_SEARCHES:
        steps = []
        best, history = search(target, multiscale_floor, budget=None if full else budget, seed=200 + i,
                               on_step=lambda r, loss, p: steps.append((r, loss, p, time.time() - t0)),
                               target_full=their_target)
        early = [s for s in steps if s[0] <= budget]
        done(name, early[-1][2], [(r, loss) for r, loss, p, t in early], early[-1][3], in_viewer=False)
        if full:
            done(name + '_full', best, history, time.time() - t0, in_viewer=name in MIXED_IN_VIEWER + [m[0] for m in REBUILT])
    elif name in [m[0] for m in REBUILT]:
        best, history = search(target, multiscale_floor, target_full=their_target)
        done(name, best, history, time.time() - t0)
    elif name in [m[0] for m in MIXED] + ['warm_cmaes_two_stage_25k']:
        best, history = search(target, multiscale_floor, budget=budget, seed=200 + i, target_full=their_target)
        done(name, best, history, time.time() - t0, in_viewer=name in MIXED_IN_VIEWER)
    elif name in [m[0] for m in LONGER]:
        best, history = search(target, multiscale_floor, budget=budget, seed=200 + i)
        done(name, best, history, time.time() - t0, in_viewer=False)
    else:
        best, history = search(target, multiscale_floor, budget=budget, seed=200 + i)
        done(name, best, history, time.time() - t0)
    return rows, {'id': tid, 'number': i, 'budget': budget, 'target': target.numpy().flatten().tolist(), 'runs': shown}


def published(i, budget):
    """The six matches of the paper for target i (their audio), scored. They stand next to our own synth."""
    t44, target, gain = prepare(i)
    rows, shown = their_rows(i)
    return rows, {'id': 'paper_%02d' % i, 'number': i, 'budget': budget, 'target': target.numpy().flatten().tolist(), 'runs': shown}


def rescore(saved):
    """Scores every saved match again, for when a measure changed. Nothing is searched."""
    rows = []
    for i in sorted(set(int(r['target'][-2:]) for r in saved['rows'])):
        t44, target, gain = prepare(i)
        if synth.NAME == 'own':
            rows += their_rows(i)[0]
        for r in saved['rows']:
            if r['target'] == 'paper_%02d' % i and r.get('params'):
                m16, m44 = our_match(torch.tensor(r['params']), t44, target, gain)
                keep = {k: r[k] for k in ('target', 'method', 'seconds', 'renders', 'params') if k in r}
                rows.append(score(keep | {'synth': synth.NAME}, t44, target, m16, m44))
    saved['rows'] = rows
    return saved


def add_to_viewer(item):
    """Puts one of their targets with its matches into runs/results.json and writes the wav files.
    Matches that are already there under another name stay (those of the other synth)."""
    path = os.path.join('runs', 'results.json')
    if not os.path.exists(path):
        return
    with open(path) as f:
        results = json.load(f)
    tid = item['id']
    target = torch.tensor([item['target']])
    entry = next((t for t in results['targets'] if t['id'] == tid), None)
    if entry is None:
        save_wav(tid + '_target.wav', target)
        entry = {'id': tid, 'label': 'paper sound %d (Dexed, C3)' % item['number'], 'group': 'paper',
                 'file': tid + '_target.wav', 'true': None, 'note_hz': NOTE_HZ, 'main_loss': 'multiscale_floor',
                 'reference': reference(target, 'multiscale_floor'), 'runs': []}
        results['targets'].append(entry)
    if synth.NAME != 'own':
        # the viewer needs the names and ranges of the settings of this synth to show them
        results.setdefault('synths', {})[synth.NAME] = {
            'params': [{'name': n, 'lo': lo, 'hi': hi, 'log': log, 'unit': u} for (n, lo, hi, log, u) in synth.PARAMS]}
    for s in item['runs']:
        audio = torch.tensor([s['audio']])
        fname = tid + '_' + s['name'] + '.wav'
        save_wav(fname, audio)
        with torch.no_grad():
            sc = {k: fn(audio, target).item() for k, fn in LOSSES.items()}
        run = {'name': s['name'], 'method': s['name'], 'loss': 'multiscale_floor', 'budget': s.get('budget', item['budget']),
               'file': fname, 'params': s['params'], 'history': s['history'], 'scores': sc, 'param_error': None,
               'card': report_card(target, audio)}
        if s['params'] is None:
            # a match from the paper: it has no settings of our synths and can not be run again.
            # in the loss plot it is a flat line at the loss its audio gets
            run['external'] = True
            run['history'] = [[1, sc['multiscale_floor']], [item['budget'], sc['multiscale_floor']]]
        elif synth.NAME != 'own':
            run['synth'] = synth.NAME      # its settings are those of the other synth
        entry['runs'] = [r for r in entry['runs'] if r['name'] != s['name']] + [run]
    with open(path, 'w') as f:
        json.dump(results, f)


def med(values):
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])


def summarise(files, quick=False):
    """One table from the saved results of both synths."""
    rows = [r for saved in files for r in saved['rows']]
    n = len(set(r['target'] for r in rows))
    print()
    print('their measure recomputed from their audio: largest difference to their published scores %.4f' % files[0]['check'])
    print()
    print('### %d target sounds of the SpiegeLib paper, %d renders for our searches' % (n, files[0]['budget']))
    print()
    print('| method | MFCC error, mean (their measure, as published) | MFCC error, median | '
          'MFCC error with a range of 60 dB, mean | MFCC error with everything above 8 kHz removed, mean | '
          'floor loss, median (our measure) | log spectral distance, median | in tune (within 10 cents) | '
          'harmonics off, median |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    def named(methods):
        out = []
        for m, s, needs, label in methods:
            if m in THEIR_SEARCHES:
                out += [(m, label + ', stopped at %d renders' % files[0]['budget']),
                        (m + '_full', label + ', their 100 generations')]
            else:
                out.append((m, label))
        return out

    groups = [('dexed', 'theirs, as published (their audio): ', [(m, label) for m, label in THEIRS])]
    for which, synth_name in (('own', 'own synth'), ('fm', 'FM synth')):
        groups += [(which, 'ours, %s: ' % synth_name, named(OURS)), (which, 'theirs rebuilt, %s: ' % synth_name, named(REBUILT)),
                   (which, 'mix, %s: ' % synth_name, named(MIXED)),
                   (which, 'ours with %d renders, %s: ' % (2.5 * files[0]['budget'], synth_name), named(LONGER))]
    def cell(values, fmt, f=np.mean):
        # a file saved before a column existed has no values for it. "rescore" fills them in
        return '-' if any(v is None for v in values) else fmt % f(values)

    stale = False
    for which, prefix, methods in groups:
        for method, label in methods:
            # files from before the second synth do not say which synth: theirs are marked, the rest is our own
            r = [x for x in rows if x['method'] == method
                 and x.get('synth', 'dexed' if x.get('theirs') else 'own') == which]
            if not r:
                continue
            stale = stale or any('mfcc_60' not in x for x in r)
            print('| %s%s | %s | %s | %s | %s | %s | %s dB | %d of %d | %s dB |' % (
                prefix, label, cell([x['mfcc'] for x in r], '%.2f'), cell([x['mfcc'] for x in r], '%.2f', med),
                cell([x.get('mfcc_60') for x in r], '%.2f'), cell([x['mfcc_low'] for x in r], '%.2f'),
                cell([x['loss'] for x in r], '%.2f', med), cell([x['lsd'] for x in r], '%.1f', med),
                sum(abs(x['card']['pitch_cents']) < 10 for x in r), len(r),
                cell([x['card']['harmonics_db'] for x in r], '%.1f', med)))
    if stale:
        print()
        print('"-": saved before that column existed. "python compare_paper.py rescore" fills it in without searching again.')

    # what every method costs: per target, and once for training a network
    quick = '_quick' if quick else ''
    needs = {m[0]: m[2] for m in OURS + REBUILT + MIXED + LONGER}
    print()
    print('### what every method costs')
    print()
    print('per target: one run. once: training the network the method needs, for all targets together. '
          'seconds are from this computer, a search uses one cpu core')
    print()
    print('| method | renders per target, median | seconds per target, median | once: renders for training | '
          'once: minutes (rendering + training) |')
    print('| --- | --- | --- | --- | --- |')
    for which, prefix, methods in groups[1:]:
        end = quick if which == 'own' else '_' + which + quick
        for method, label in methods:
            r = [x for x in rows if x['method'] == method and x.get('synth', 'own') == which and not x.get('theirs')]
            if not r:
                continue
            need = needs[method.replace('_full', '')]
            cost = None
            if 'net' in need:
                cost = warmstart.training_cost('warm' + end)
            elif 'their_nets' in need:
                cost = paper_nets.training_cost(method.replace('their_', ''), 'paper_nets' + end)
            renders = [x.get('renders', 1 if method == 'estimate' else files[0]['budget']) for x in r]
            print('| %s%s | %d | %.1f | %s | %s |' % ((prefix, label, med(renders), med([x['seconds'] for x in r]))
                                                       + warmstart.cost_cells(cost)))


def saved_files(quick=False):
    """The result files that exist, our own synth first."""
    found = []
    for name in ('own', 'fm'):
        path = out_path(name, quick)
        if os.path.exists(path):
            with open(path) as f:
                found.append(json.load(f))
    return found


def out_path(name, quick=False):
    return os.path.join('runs', 'compare_paper%s%s.json' % ('' if name == 'own' else '_' + name, '_quick' if quick else ''))


def main():
    jobs, args = jobs_from_args(sys.argv[1:])
    quick = 'quick' in args
    out = out_path(synth.NAME, quick)
    if 'table' in args:
        summarise(saved_files(quick), quick)
        return
    get_data()
    if 'rescore' in args:
        with open(out) as f:
            saved = rescore(json.load(f))
        with open(out, 'w') as f:
            json.dump(saved, f)
        summarise(saved_files(quick), quick)
        return
    n, budget = (4, 1000) if quick else (N_TARGETS, BUDGET)
    folders = tuple(m.OUT + '_quick' if quick else m.OUT for m in (warmstart, paper_nets))
    check = check_measure()
    print('their measure recomputed from their audio: largest difference to their published scores %.4f' % check, flush=True)

    # what can run here
    have = {'net': os.path.exists(os.path.join(folders[0], 'estimator_settings.pt')),
            'their_nets': os.path.exists(os.path.join(folders[1], 'cnn.pt')),
            'deap': importlib.util.find_spec('deap') is not None}
    if not have['net']:
        print('no trained network in %s/, so the warm started searches are left out. warmstart.py trains it.' % folders[0])
    if not have['their_nets']:
        print('no networks of the paper in %s/, so they are left out. paper_nets.py trains them.' % folders[1])
    if not have['deap']:
        print('the package deap is missing, so the two searches of the paper are left out. pip install deap')

    # a run that was stopped goes on where it was: what is in the saved file is not done again
    saved = {'budget': budget, 'check': check, 'synth': synth.NAME, 'rows': []}
    if os.path.exists(out):
        with open(out) as f:
            old = json.load(f)
        if old['budget'] == budget and old.get('synth', 'own') == synth.NAME:
            if any('mfcc_60' not in r for r in old['rows']):
                print('the saved file is from before the last measures, scoring its matches again', flush=True)
                old = rescore(old)
            saved['rows'] = old['rows']
            print('%d results are in %s already and are kept' % (len(saved['rows']), out), flush=True)
    os.makedirs('runs', exist_ok=True)

    def save(rows, item):
        saved['rows'] += rows
        with open(out, 'w') as f:
            json.dump(saved, f)
        if not quick:
            add_to_viewer(item)

    done = set((r['target'], r['method']) for r in saved['rows'])
    if synth.NAME == 'own':
        for i in range(n):
            if ('paper_%02d' % i, THEIRS[0][0]) not in done:
                save(*published(i, budget))
    tasks = []
    for name, search, needs, label in OURS + REBUILT + MIXED + LONGER:
        last = name + '_full' if name in THEIR_SEARCHES and not quick else name
        tasks += [(i, name, budget, not quick, folders) for i in range(n)
                  if all(have[k] for k in needs) and ('paper_%02d' % i, last) not in done]
    print('%d runs to do' % len(tasks), flush=True)
    for rows, item in pmap(run_one, tasks, jobs, in_order=False):      # saved after every run
        save(rows, item)
    summarise(saved_files(quick), quick)


if __name__ == '__main__':
    main()
