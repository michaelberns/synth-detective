# Does a warm start help the search?
#
# A parameter estimation network predicts the settings (warmstart.py), and the
# search is initialised at that estimate. Compared with a cold start, on our 8 own targets
# and on the 8 recorded notes, with five seeds each and 10000 renders.
#
#   python warmstart.py -j 8         first, once: trains the network
#   python compare_warm.py -j 8      writes runs/compare_warm.json and prints the tables
#   python compare_warm.py table     only prints the tables again from the saved file
#   python compare_warm.py quick     a small test: one seed, 2000 renders, network from warm_quick/
#
# The first seed of every new search is also added to runs/results.json with
# its wav file, so the viewer shows it next to the searches of run.py.
#
# The seeds of own target i are i, 10 + i, ... 40 + i, the same as in
# compare_seeds.py, so genetic then CMA-ES gives the runs of the five seed
# table again.

import functools
import json
import os
import statistics
import sys
import time
import torch

import warmstart
from synth import render, rand, N_PARAMS, PARAMS
from losses import multiscale, multiscale_floor, log_spectral_distance
from search import run_cmaes, run_ga_cmaes, run_estimate, run_warm_cmaes, run_warm_grad
from evaluate import report_card
from run import SOUNDS, load_wav, save_wav, score_match
from parallel import jobs_from_args, pmap

N_TARGETS = 8
BUDGET = 10000
SEED_STEPS = [0, 10, 20, 30, 40]
MARKS = [500, 1000, 2000, 5000, 10000]      # the best loss so far is noted at these numbers of renders
OUT = os.path.join('runs', 'compare_warm.json')

# name, search, which network it starts from (None = cold start), name in the tables
METHODS = [
    ('cmaes', run_cmaes, None, 'CMA-ES, cold start'),
    ('ga_cmaes', run_ga_cmaes, None, 'genetic then CMA-ES, cold start'),
    ('warm_cmaes', run_warm_cmaes, 'settings', 'CMA-ES, warm start'),
    ('warm_grad', run_warm_grad, 'settings', 'gradient, warm start'),
    ('warm_cmaes_sound', run_warm_cmaes, 'sound', 'CMA-ES, warm start (spectral loss network)'),
]
NOTES = [s for s in SOUNDS if s[0] == 'suited']
# these go into the viewer. genetic then CMA-ES is there already, from run.py with the same seed
IN_VIEWER = ['estimate', 'cmaes', 'warm_cmaes', 'warm_grad']


def semitones(p_found, p_true):
    lo, hi = PARAMS[0][1], PARAMS[0][2]
    return 12 * torch.log2(torch.tensor(hi / lo)).item() * (p_found - p_true)


def best_at(history, renders):
    """The best loss a search had found after this many renders. None if it had not started yet."""
    seen = [loss for (r, loss) in history if r <= renders]
    return seen[-1] if seen else None


def run_target(task):
    """Every search with every seed on one target. task = (kind, number, budget, seed steps, network folder)."""
    kind, i, budget, seed_steps, folder = task
    warmstart.OUT = folder
    if kind == 'synth':
        true_params = rand(N_TARGETS, N_PARAMS, generator=torch.Generator().manual_seed(475))
        p_true = true_params[i]
        with torch.no_grad():
            target = render(p_true[None, :])
        tid, loss_fn, first_seed, midi = 't%02d' % i, multiscale, i, None
    else:
        group, fname, label, midi = NOTES[i]
        target = load_wav(os.path.join('sounds', group, fname))
        tid, loss_fn, first_seed, p_true = fname[:-4], multiscale_floor, 100 + i, None

    def score(row, best, history):
        with torch.no_grad():
            audio = render(best[None, :])
            row['loss'] = loss_fn(audio, target).item()
            row['lsd'] = log_spectral_distance(audio, target).item()
        row['at'] = {str(m): best_at(history, m) for m in MARKS if m <= budget}
        row['params'] = best.tolist()
        if p_true is not None:
            row['param_error'] = (best - p_true).abs().mean().item()
            row['pitch_st'] = semitones(best[0].item(), p_true[0].item())
        else:
            row['card'] = report_card(target, audio)
        return row

    rows, shown = [], []
    loss_name = 'multiscale' if kind == 'synth' else 'multiscale_floor'
    nets = [n for n in ('settings', 'sound') if os.path.exists(os.path.join(folder, 'estimator_%s.pt' % n))]
    # the network estimate alone, no search. it does not depend on a seed
    for net in nets:
        best, history = run_estimate(target, loss_fn, kind=net)
        rows.append(score({'kind': kind, 'target': tid, 'method': 'estimate_' + net, 'seed': None, 'seconds': 0.0}, best, history))
        rows[-1]['at'] = {}
        if net == 'settings':
            # in the loss plot the estimate is a flat line: this is where every warm start begins
            shown.append({'target': tid, 'name': 'estimate', 'loss': loss_name, 'budget': budget, 'seed': None,
                          'params': best.tolist(), 'history': [[1, history[0][1]], [budget, history[0][1]]]})
    for name, search, net, label in METHODS:
        if net and net not in nets:
            continue
        if net:
            search = functools.partial(search, kind=net)
        for step in seed_steps:
            t0 = time.time()
            best, history = search(target, loss_fn, budget=budget, seed=first_seed + step)
            row = {'kind': kind, 'target': tid, 'method': name, 'seed': first_seed + step, 'seconds': time.time() - t0}
            rows.append(score(row, best, history))
            print('%-7s %-17s seed %3d   loss %8.4f   %4.0f s' % (tid, name, row['seed'], row['loss'], row['seconds']),
                  flush=True)
            if step == 0 and name in IN_VIEWER:
                shown.append({'target': tid, 'name': name, 'loss': loss_name, 'budget': budget, 'seed': row['seed'],
                              'params': best.tolist(), 'history': [list(h) for h in history]})
    return rows, shown


def add_to_viewer(shown):
    """Adds finished searches to runs/results.json and writes their wav files,
    the same way run.py does, so the viewer lists them under their target."""
    path = os.path.join('runs', 'results.json')
    if not shown or not os.path.exists(path):
        return
    with open(path) as f:
        results = json.load(f)
    for s in shown:
        entry = next((t for t in results['targets'] if t['id'] == s['target']), None)
        if entry is None:
            continue
        if entry['true']:
            with torch.no_grad():
                target = render(torch.tensor([entry['true']]))
        else:
            target = load_wav(os.path.join('runs', entry['file']))
        audio, scores, param_error, card = score_match(entry, target, torch.tensor(s['params']))
        fname = entry['id'] + '_' + s['name'] + '.wav'
        save_wav(fname, audio)
        new = {'name': s['name'], 'method': s['name'], 'loss': s['loss'], 'budget': s['budget'], 'file': fname,
               'seed': s['seed'], 'params': s['params'], 'history': s['history'], 'scores': scores,
               'param_error': param_error, 'card': card}
        # a new run of the same search replaces the old one
        entry['runs'] = [r for r in entry['runs'] if r['name'] != s['name']] + [new]
    with open(path, 'w') as f:
        json.dump(results, f)


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def cell(x, fmt='%.2f'):
    return '-' if x is None else fmt % x


def summarise(rows, budget):
    marks = [m for m in MARKS if m <= budget]
    labels = {name: label for (name, search, net, label) in METHODS}
    labels.update(estimate_settings='network estimate alone, no search',
                  estimate_sound='network estimate alone (spectral loss network)')
    order = ['estimate_settings', 'estimate_sound'] + [m[0] for m in METHODS]

    for kind, title, low in (('synth', 'our own targets (multi scale loss)', 0.1),
                             ('note', 'recorded notes (multi scale loss with a floor)', None)):
        part = [r for r in rows if r['kind'] == kind]
        if not part:
            continue
        targets = sorted(set(r['target'] for r in part))
        print()
        print('### %s' % title)
        print()
        print('median loss after this many renders, over all runs')
        print()
        print('| search | ' + ' | '.join(str(m) for m in marks) + ' |')
        print('| --- |' + ' --- |' * len(marks))
        for name in order:
            r = [x for x in part if x['method'] == name]
            if not r:
                continue
            if name.startswith('estimate_'):
                print('| %s | %s after 1 render |' % (labels[name], cell(med([x['loss'] for x in r]))) + ' |' * (len(marks) - 1))
                continue
            # genetic then CMA-ES plans its two parts by the full budget, so only its end point can be compared
            cells = [cell(med([x['at'].get(str(m)) for x in r])) if (name != 'ga_cmaes' or m == budget) else '-' for m in marks]
            print('| %s | %s |' % (labels[name], ' | '.join(cells)))

        print()
        if kind == 'synth':
            print('the end of the runs (%d renders)' % budget)
            print()
            print('| search | runs | below 0.1 | below 0.5 | above 1 | pitch within half a semitone | '
                  'mean setting error | log spectral distance, median | best to worst seed, median over the targets |')
            print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
            for name in order:
                r = [x for x in part if x['method'] == name]
                if not r:
                    continue
                losses = [x['loss'] for x in r]
                spread = '-'
                if not name.startswith('estimate_'):
                    per = [[x['loss'] for x in r if x['target'] == t] for t in targets]
                    spread = '%.2f' % statistics.median([max(p) - min(p) for p in per if p])
                print('| %s | %d | %d | %d | %d | %d | %.3f | %.1f dB | %s |' % (
                    labels[name], len(r), sum(v < 0.1 for v in losses), sum(v < 0.5 for v in losses),
                    sum(v > 1 for v in losses), sum(abs(x['pitch_st']) < 0.5 for x in r),
                    statistics.mean([x['param_error'] for x in r]), med([x['lsd'] for x in r]), spread))
        else:
            print('the end of the runs (%d renders). in tune = within 10 cents of the note' % budget)
            print()
            print('| search | runs | in tune | harmonics off, median | loudness off, median | log spectral distance, median |')
            print('| --- | --- | --- | --- | --- | --- |')
            for name in order:
                r = [x for x in part if x['method'] == name]
                if not r:
                    continue
                print('| %s | %d | %d | %.1f dB | %.1f dB | %.1f dB |' % (
                    labels[name], len(r), sum(abs(x['card']['pitch_cents']) < 10 for x in r),
                    med([x['card']['harmonics_db'] for x in r]), med([x['card']['loudness_db'] for x in r]),
                    med([x['lsd'] for x in r])))


def main():
    jobs, args = jobs_from_args(sys.argv[1:])
    if 'table' in args:
        with open(OUT) as f:
            saved = json.load(f)
        summarise(saved['rows'], saved['budget'])
        return
    quick = 'quick' in args
    budget, seed_steps, folder = (2000, SEED_STEPS[:1], 'warm_quick') if quick else (BUDGET, SEED_STEPS, 'warm')
    out = OUT.replace('.json', '_quick.json') if quick else OUT
    if not os.path.exists(os.path.join(folder, 'estimator_settings.pt')):
        print('no trained network in %s/. Run "python warmstart.py%s" first.' % (folder, ' quick' if quick else ''))
        return

    tasks = [('synth', i, budget, seed_steps, folder) for i in range(N_TARGETS)]
    tasks += [('note', i, budget, seed_steps, folder) for i, s in enumerate(NOTES)
              if os.path.exists(os.path.join('sounds', s[0], s[1]))]
    rows = []
    os.makedirs('runs', exist_ok=True)
    for part, shown in pmap(run_target, tasks, jobs):
        rows += part
        with open(out, 'w') as f:        # written after every target, a stopped run still leaves something
            json.dump({'budget': budget, 'rows': rows}, f)
        if not quick:
            add_to_viewer(shown)
    summarise(rows, budget)


if __name__ == '__main__':
    main()
