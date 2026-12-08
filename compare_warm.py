# Does a warm start help the search? And how do the methods of the SpiegeLib
# paper do on our sounds?
#
# A parameter estimation network predicts the settings (warmstart.py), and the
# search is initialised at that estimate. Compared with a cold start, on our 8 own targets
# and on the 8 recorded notes, with five seeds each and 10000 renders.
#
# On the same targets and with the same seeds, the six methods of the paper,
# rebuilt from their source and run on our synth: the four networks
# (paper_nets.py) and the two searches (paper_search.py). Their searches run
# their own 100 generations, 20000 to 23000 renders. What they would give
# back at 10000 renders is noted on the way, so both can be compared. Our
# best searches also run with 25000 renders for the same reason.
#
# And the set up of Shier's thesis (2021), where the warm start comes from:
# its short NSGA-III (about 2000 renders) and its hybrid, the warm start NSGA
# (about 850 renders), against our CMA-ES with the same numbers of renders.
#
#   python warmstart.py -j 8         first, once: trains our network
#   python paper_nets.py -j 8        once: trains the four networks of the paper
#   python compare_warm.py -j 8      writes runs/compare_warm.json and prints the tables
#   python compare_warm.py table     only prints the tables again from the saved file
#   python compare_warm.py quick     a small test: one seed, 2000 renders, networks from the quick folders
#
# The result file is written after every run. Started again, the script only
# does what is not in the file yet.
#
# The first seed of every new search is also added to runs/results.json with
# its wav file, so the viewer shows it next to the searches of run.py.
#
# The seeds of own target i are i, 10 + i, ... 40 + i, the same as in
# compare_seeds.py, so genetic then CMA-ES gives the runs of the five seed
# table again.

import functools
import importlib.util
import json
import os
import statistics
import sys
import time
import torch

import warmstart
import paper_nets
from synth import render, rand, N_PARAMS, PARAMS
from losses import multiscale, multiscale_floor, log_spectral_distance, match_level
from search import run_cmaes, run_ga_cmaes, run_estimate, run_warm_cmaes, run_warm_grad, more_renders, fixed_renders
from search import run_warm_cmaes_restarts
from paper_nets import run_their_net
from paper_search import run_their_ga, run_their_nsga, to_44k, mfcc_error
from paper_search import run_cmaes_mfcc, run_warm_cmaes_mfcc, run_cmaes_two_stage, run_warm_cmaes_two_stage, run_warm_nsga
from paper_search import run_thesis_nsga, run_thesis_ws_nsga
from evaluate import report_card
from run import SOUNDS, load_wav, save_wav, score_match
from parallel import jobs_from_args, pmap

N_TARGETS = 8
BUDGET = 10000
SEED_STEPS = [0, 10, 20, 30, 40]
MARKS = [500, 1000, 2000, 5000, 10000]      # the best loss so far is noted at these numbers of renders
OUT = os.path.join('runs', 'compare_warm.json')

# name, search, what it needs, name in the tables. needs: 'settings' and 'sound' are our two
# networks (warmstart.py), 'deap' is the package the searches of the paper are built on
METHODS = [
    ('cmaes', run_cmaes, (), 'CMA-ES, cold start'),
    ('ga_cmaes', run_ga_cmaes, (), 'genetic then CMA-ES, cold start'),
    ('warm_cmaes', run_warm_cmaes, ('settings',), 'CMA-ES, warm start'),
    ('warm_grad', run_warm_grad, ('settings',), 'gradient, warm start'),
    ('warm_cmaes_sound', functools.partial(run_warm_cmaes, kind='sound'), ('sound',),
     'CMA-ES, warm start (spectral loss network)'),
    ('warm_cmaes_restarts', run_warm_cmaes_restarts, ('settings',), 'CMA-ES, warm start, with restarts'),
    # the two searches of the paper (paper_search.py)
    ('their_ga', run_their_ga, ('deap',), 'paper: genetic algorithm, stopped at our number of renders'),
    ('their_nsga', run_their_nsga, ('deap',), 'paper: NSGA-III, stopped at our number of renders'),
    # combinations of their parts and ours (the last block of paper_search.py)
    ('cmaes_mfcc', run_cmaes_mfcc, (), 'mix: CMA-ES with their objective, cold start'),
    ('warm_cmaes_mfcc', run_warm_cmaes_mfcc, ('settings',), 'mix: CMA-ES with their objective, warm start'),
    ('cmaes_two_stage', run_cmaes_two_stage, (), 'mix: CMA-ES, their objective then our loss, cold start'),
    ('warm_cmaes_two_stage', run_warm_cmaes_two_stage, ('settings',), 'mix: CMA-ES, their objective then our loss, warm start'),
    ('warm_nsga', run_warm_nsga, ('settings', 'deap'), 'mix: NSGA-III, warm start, stopped at our number of renders'),
    # ours with 2.5 times the renders (25000), a little more than NSGA-III of the paper uses
    ('cmaes_25k', more_renders(run_cmaes), (), 'CMA-ES, cold start, 2.5 times the renders'),
    ('warm_cmaes_25k', more_renders(run_warm_cmaes), ('settings',), 'CMA-ES, warm start, 2.5 times the renders'),
    ('warm_cmaes_two_stage_25k', more_renders(run_warm_cmaes_two_stage), ('settings',),
     'mix: CMA-ES, their objective then our loss, warm start, 2.5 times the renders'),
    # the set up of Shier's thesis: few renders. its NSGA-III has about 2000, its hybrid (WS-NSGA) about 850.
    # the WS-NSGA once from the LSTM++ of the paper, as in the thesis, and once from our estimator
    ('thesis_nsga', run_thesis_nsga, ('deap',), 'thesis: NSGA-III (100 candidates, 25 generations)'),
    ('thesis_ws_nsga', run_thesis_ws_nsga, ('deap', 'their_nets'), 'thesis: WS-NSGA from the LSTM++ (10 generations)'),
    ('thesis_ws_nsga_ours', functools.partial(run_thesis_ws_nsga, net='ours'), ('deap', 'settings'),
     'thesis: WS-NSGA from our estimator (10 generations)'),
    ('warm_cmaes_850', fixed_renders(run_warm_cmaes, 850), ('settings',), 'CMA-ES, warm start, 850 renders'),
    ('cmaes_850', fixed_renders(run_cmaes, 850), (), 'CMA-ES, cold start, 850 renders'),
    ('warm_cmaes_2000', fixed_renders(run_warm_cmaes, 2000), ('settings',), 'CMA-ES, warm start, 2000 renders'),
    ('cmaes_2000', fixed_renders(run_cmaes, 2000), (), 'CMA-ES, cold start, 2000 renders'),
]
# these end before our number of renders, so they are left out of the table of the loss over the renders
SHORT_RUNS = ('thesis_nsga', 'thesis_ws_nsga', 'thesis_ws_nsga_ours', 'warm_cmaes_850', 'cmaes_850',
              'warm_cmaes_2000', 'cmaes_2000')
# these run their own 100 generations, 20000 to 23000 renders. the end of that gets _full
THEIR_SEARCHES = {'their_ga': 'paper: genetic algorithm, their 100 generations',
                  'their_nsga': 'paper: NSGA-III, their 100 generations',
                  'warm_nsga': 'mix: NSGA-III, warm start, their 100 generations'}
# networks alone, no search and no seed: ours, then the four of the paper (paper_nets.py)
ESTIMATES = [('estimate_settings', functools.partial(run_estimate, kind='settings'), ('settings',),
              'network estimate alone, no search'),
             ('estimate_sound', functools.partial(run_estimate, kind='sound'), ('sound',),
              'network estimate alone (spectral loss network)')]
ESTIMATES += [('their_' + name, run_their_net(name), ('their_nets',), 'paper: %s, network alone' % label)
              for name, label in paper_nets.NETS]
NOTES = [s for s in SOUNDS if s[0] == 'suited']
# these go into the viewer. genetic then CMA-ES is there already, from run.py with the same seed
IN_VIEWER = ['estimate_settings', 'cmaes', 'warm_cmaes', 'warm_grad', 'their_ga_full', 'their_nsga_full',
             'warm_cmaes_two_stage', 'warm_cmaes_restarts'] + [
    'their_' + name for name, label in paper_nets.NETS]


def semitones(p_found, p_true):
    lo, hi = PARAMS[0][1], PARAMS[0][2]
    return 12 * torch.log2(torch.tensor(hi / lo)).item() * (p_found - p_true)


def best_at(history, renders):
    """The best loss a search had found after this many renders. None if it had not started yet."""
    seen = [loss for (r, loss) in history if r <= renders]
    return seen[-1] if seen else None


def target_id(kind, i):
    return 't%02d' % i if kind == 'synth' else NOTES[i][1][:-4]


def get_target(kind, i):
    """The target, its true settings if it has any, the loss its searches use, and its first seed."""
    if kind == 'synth':
        true_params = rand(N_TARGETS, N_PARAMS, generator=torch.Generator().manual_seed(475))
        with torch.no_grad():
            target = render(true_params[i][None, :])
        return target, true_params[i], multiscale, i
    group, fname, label, midi = NOTES[i]
    return load_wav(os.path.join('sounds', group, fname)), None, multiscale_floor, 100 + i


def their_measure(audio, target):
    """The measure of the paper (MFCC error), on the match brought to the loudness of the target.
    Three numbers. The first is the measure as published: it counts everything down to 80 dB under the
    loudest point of the sound. In a recording that is mostly noise. The other two are the same measure
    counting down to 60 dB and to 40 dB only, as our loss with a floor does."""
    t, m = to_44k(target.numpy()[0]), to_44k(match_level(audio, target).numpy()[0])
    return {'mfcc': mfcc_error(t, m), 'mfcc_60': mfcc_error(t, m, 60.0), 'mfcc_40': mfcc_error(t, m, 40.0)}


def score(row, kind, i, best, history, budget):
    """All numbers we keep about one run."""
    target, p_true, loss_fn, first_seed = get_target(kind, i)
    with torch.no_grad():
        audio = render(best[None, :])
        row['loss'] = loss_fn(audio, target).item()
        row['lsd'] = log_spectral_distance(audio, target).item()
        row.update(their_measure(audio, target))
    row['at'] = {str(m): best_at(history, m) for m in MARKS if m <= budget} if history[-1][0] > 1 else {}
    row['renders'] = history[-1][0]
    row['params'] = best.tolist()
    if p_true is not None:
        row['param_error'] = (best - p_true).abs().mean().item()
        row['pitch_st'] = semitones(best[0].item(), p_true[0].item())
    else:
        row['card'] = report_card(target, audio)
    return row


def run_one(task):
    """One search with one seed on one target, or one network alone.
    task = (kind of target, its number, method, seed step, budget, full, folders of the networks)."""
    kind, i, name, step, budget, full, folders = task
    warmstart.OUT, paper_nets.OUT = folders
    target, p_true, loss_fn, first_seed = get_target(kind, i)
    tid = target_id(kind, i)
    loss_name = 'multiscale' if kind == 'synth' else 'multiscale_floor'
    rows, shown = [], []
    t0 = time.time()

    def done(name, seed, best, history, seconds):
        row = {'kind': kind, 'target': tid, 'method': name, 'seed': seed, 'seconds': seconds}
        rows.append(score(row, kind, i, best, history, budget))
        print('%-7s %-17s seed %4s   loss %8.4f   %6d renders   %4.0f s' % (
            tid, name, '-' if seed is None else seed, row['loss'], row['renders'], seconds), flush=True)
        if name in IN_VIEWER and step in (None, 0):
            if history[-1][0] == 1:
                # in the loss plot an estimate is a flat line: this is where every warm start begins
                history = [(1, history[0][1]), (budget, history[0][1])]
            shown.append({'target': tid, 'name': name.replace('estimate_settings', 'estimate').replace('_full', ''),
                          'loss': loss_name, 'budget': max(budget, history[-1][0]), 'seed': seed,
                          'params': best.tolist(), 'history': [list(h) for h in history]})

    if step is None:
        search = {m[0]: m[1] for m in ESTIMATES}[name]
        best, history = search(target, loss_fn)
        done(name, None, best, history, time.time() - t0)
        return rows, shown
    search = {m[0]: m[1] for m in METHODS}[name]
    seed = first_seed + step
    if name in THEIR_SEARCHES:
        steps = []
        best, history = search(target, loss_fn, budget=None if full else budget, seed=seed,
                               on_step=lambda r, loss, p: steps.append((r, loss, p, time.time() - t0)))
        early = [s for s in steps if s[0] <= budget]
        done(name, seed, early[-1][2], [(r, loss) for r, loss, p, t in early], early[-1][3])
        if full:
            done(name + '_full', seed, best, history, time.time() - t0)
    else:
        best, history = search(target, loss_fn, budget=budget, seed=seed)
        done(name, seed, best, history, time.time() - t0)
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


def summarise(rows, budget, folders=None):
    marks = [m for m in MARKS if m <= budget]
    labels = {m[0]: m[3] for m in ESTIMATES + METHODS}
    labels.update({name + '_full': label for name, label in THEIR_SEARCHES.items()})
    order = [m[0] for m in ESTIMATES + METHODS] + [name + '_full' for name in THEIR_SEARCHES]
    alone = [m[0] for m in ESTIMATES]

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
            if not r or name.endswith(('_full', '_25k')) or name in SHORT_RUNS:     # a longer run is the same run up to there
                continue
            if name in alone:
                print('| %s | %s after 1 render |' % (labels[name], cell(med([x['loss'] for x in r]))) + ' |' * (len(marks) - 1))
                continue
            # genetic then CMA-ES plans its two parts by the full budget, so only its end point can be compared
            cells = [cell(med([x['at'].get(str(m)) for x in r])) if (name != 'ga_cmaes' or m == budget) else '-' for m in marks]
            print('| %s | %s |' % (labels[name], ' | '.join(cells)))

        def renders(r):
            return '%d' % med([x.get('renders', 1 if x['method'] in alone else budget) for x in r])

        def their(r, key='mfcc'):
            return cell(med([x.get(key) for x in r]))

        print()
        if kind == 'synth':
            print('the end of the runs')
            print()
            print('| search | runs | renders, median | loss, median | below 0.1 | below 0.5 | above 1 | '
                  'pitch within half a semitone | mean setting error | log spectral distance, median | '
                  'MFCC error, median (the measure of the paper) | best to worst seed, median over the targets |')
            print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
            for name in order:
                r = [x for x in part if x['method'] == name]
                if not r:
                    continue
                losses = [x['loss'] for x in r]
                spread = '-'
                if name not in alone:
                    per = [[x['loss'] for x in r if x['target'] == t] for t in targets]
                    spread = '%.2f' % statistics.median([max(p) - min(p) for p in per if p])
                print('| %s | %d | %s | %.3f | %d | %d | %d | %d | %.3f | %.1f dB | %s | %s |' % (
                    labels[name], len(r), renders(r), med(losses), sum(v < 0.1 for v in losses),
                    sum(v < 0.5 for v in losses), sum(v > 1 for v in losses), sum(abs(x['pitch_st']) < 0.5 for x in r),
                    statistics.mean([x['param_error'] for x in r]), med([x['lsd'] for x in r]), their(r), spread))
        else:
            print('the end of the runs. in tune = within 10 cents of the note')
            print()
            print('| search | runs | renders, median | loss, median | in tune | harmonics off, median | '
                  'loudness off, median | log spectral distance, median | MFCC error, median (the measure of the paper) | '
                  'the same down to 60 dB only | down to 40 dB only |')
            print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
            for name in order:
                r = [x for x in part if x['method'] == name]
                if not r:
                    continue
                print('| %s | %d | %s | %.2f | %d | %.1f dB | %.1f dB | %.1f dB | %s | %s | %s |' % (
                    labels[name], len(r), renders(r), med([x['loss'] for x in r]),
                    sum(abs(x['card']['pitch_cents']) < 10 for x in r),
                    med([x['card']['harmonics_db'] for x in r]), med([x['card']['loudness_db'] for x in r]),
                    med([x['lsd'] for x in r]), their(r), their(r, 'mfcc_60'), their(r, 'mfcc_40')))

    # what every method costs: per target, and once for training a network
    folders = folders or (warmstart.OUT, paper_nets.OUT)
    needs = {m[0]: m[2] for m in ESTIMATES + METHODS}
    print()
    print('### what every method costs')
    print()
    print('per target: one run. once: training the network the method needs, for all targets together. '
          'seconds are from this computer, a search uses one cpu core')
    print()
    print('| search | renders per target, median | seconds per target, median | once: renders for training | '
          'once: minutes (rendering + training) |')
    print('| --- | --- | --- | --- | --- |')
    for name in order:
        r = [x for x in rows if x['method'] == name]
        if not r:
            continue
        need = needs[name.replace('_full', '')]
        cost = None
        if 'settings' in need or 'sound' in need:
            cost = warmstart.training_cost(folders[0])
        elif 'their_nets' in need:
            cost = paper_nets.training_cost('bi_lstm' if name == 'thesis_ws_nsga' else name.replace('their_', ''), folders[1])
        print('| %s | %d | %.1f | %s | %s |' % ((labels[name], med([x.get('renders', 1 if name in alone else budget) for x in r]),
                                                 med([x['seconds'] for x in r])) + warmstart.cost_cells(cost)))


def main():
    jobs, args = jobs_from_args(sys.argv[1:])
    if 'table' in args:
        with open(OUT) as f:
            saved = json.load(f)
        summarise(saved['rows'], saved['budget'])
        return
    quick = 'quick' in args
    budget, seed_steps = (2000, SEED_STEPS[:1]) if quick else (BUDGET, SEED_STEPS)
    folders = tuple(m.OUT + '_quick' if quick else m.OUT for m in (warmstart, paper_nets))
    out = OUT.replace('.json', '_quick.json') if quick else OUT
    if not os.path.exists(os.path.join(folders[0], 'estimator_settings.pt')):
        print('no trained network in %s/. Run "python warmstart.py%s" first.' % (folders[0], ' quick' if quick else ''))
        return

    # what can run here
    have = {'settings': True,
            'sound': os.path.exists(os.path.join(folders[0], 'estimator_sound.pt')),
            'their_nets': os.path.exists(os.path.join(folders[1], 'cnn.pt')),
            'deap': importlib.util.find_spec('deap') is not None}
    if not have['their_nets']:
        print('no networks of the paper in %s/, so they are left out. paper_nets.py trains them.' % folders[1])
    if not have['deap']:
        print('the package deap is missing, so the two searches of the paper are left out. pip install deap')

    targets = [('synth', i) for i in range(N_TARGETS)]
    targets += [('note', i) for i, s in enumerate(NOTES) if os.path.exists(os.path.join('sounds', s[0], s[1]))]

    # a run that was stopped goes on where it was: what is in the saved file is not done again
    rows = []
    if os.path.exists(out):
        with open(out) as f:
            old = json.load(f)
        if old['budget'] == budget:
            rows = old['rows']
            print('%d results are in %s already and are kept' % (len(rows), out), flush=True)
            number = {target_id(kind, i): (kind, i) for kind, i in targets}
            for r in rows:
                if 'mfcc_40' not in r:      # saved before the measure of the paper was added here
                    with torch.no_grad():
                        r.update(their_measure(render(torch.tensor([r['params']])), get_target(*number[r['target']])[0]))
    done = set((r['target'], r['method'], r['seed']) for r in rows)

    tasks = []
    for kind, i in targets:
        tid = target_id(kind, i)
        tasks += [(kind, i, name, None, budget, not quick, folders) for name, search, needs, label in ESTIMATES
                  if all(have[n] for n in needs) and (tid, name, None) not in done]
        first_seed = i if kind == 'synth' else 100 + i
        for name, search, needs, label in METHODS:
            last = name + '_full' if name in THEIR_SEARCHES and not quick else name
            tasks += [(kind, i, name, step, budget, not quick, folders) for step in seed_steps
                      if all(have[n] for n in needs) and (tid, last, first_seed + step) not in done]
    print('%d runs to do' % len(tasks), flush=True)
    os.makedirs('runs', exist_ok=True)
    for part, shown in pmap(run_one, tasks, jobs, in_order=False):
        rows += part
        with open(out, 'w') as f:        # written after every run
            json.dump({'budget': budget, 'rows': rows}, f)
        if not quick:
            add_to_viewer(shown)
    summarise(rows, budget, folders)


if __name__ == '__main__':
    main()
