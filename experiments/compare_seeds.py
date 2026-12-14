# How much does the result depend on the random seed?
# Genetic then CMA-ES on our 8 own targets, with 4 more seeds for each target.
# Together with the run in run.py (seed = number of the target) that makes
# five seeds per target.
#
#   python -m experiments.compare_seeds -j 8     writes runs/seed_spread.json and prints the table, 8 targets at once
#   python -m experiments.compare_seeds table    prints the table again from the saved file
#
# Needs runs/results.json from run.py for the table at the end.

import json
import os
import statistics
import sys
import torch

from method.synth import render
from method.losses import multiscale
from method.search import run_ga_cmaes
from experiments.experiment import RUNS, own_targets, semitones
from experiments.parallel import jobs_from_args, pmap

N_TARGETS = 8
BUDGET = 10000
SEED_STEPS = [10, 20, 30, 40]     # the seeds for target i are 10 + i, 20 + i, 30 + i, 40 + i
OUT = os.path.join(RUNS, 'seed_spread.json')


def run_target(i):
    true_params = own_targets(N_TARGETS)
    with torch.no_grad():
        target = render(true_params[i:i + 1])
    rows = []
    for step in SEED_STEPS:
        best, history = run_ga_cmaes(target, multiscale, budget=BUDGET, seed=step + i)
        with torch.no_grad():
            loss = multiscale(render(best[None, :]), target).item()
        rows.append({'target': i, 'seed': step + i, 'loss': loss,
                     'param_error': (best - true_params[i]).abs().mean().item(),
                     'pitch_st': semitones(best[0].item(), true_params[i, 0].item())})
        print(rows[-1], flush=True)
    return rows


def summarise(rows):
    path = os.path.join(RUNS, 'results.json')
    if not os.path.exists(path):
        print('no runs/results.json, so no table. run run.py first')
        return
    with open(path) as f:
        targets = [t for t in json.load(f)['targets'] if t['true']]
    print()
    print('| target | loss of the five seeds | median | best | worst |')
    print('| --- | --- | --- | --- | --- |')
    every, medians, in_tune = [], [], 0
    for i, t in enumerate(targets):
        first = [r for r in t['runs'] if r['name'] == 'ga_cmaes'][0]
        losses = [first['scores']['multiscale']] + [r['loss'] for r in rows if r['target'] == i]
        pitch = [semitones(first['params'][0], t['true'][0])] + [r['pitch_st'] for r in rows if r['target'] == i]
        every += losses
        medians.append(statistics.median(losses))
        in_tune += sum(abs(x) < 0.5 for x in pitch)
        shown = ', '.join('%.3f' % x if x < 0.1 else '%.2f' % x for x in losses)
        print('| %s %s | %s | %.2f | %.3f | %.2f |' % (t['id'], t['label'], shown, medians[-1], min(losses), max(losses)))
    print()
    print('median of all %d runs: %.2f' % (len(every), statistics.median(every)))
    print('median of the target medians: %.2f' % statistics.median(medians))
    print('below 0.1: %d, below 0.5: %d, above 1: %d' % (
        sum(x < 0.1 for x in every), sum(x < 0.5 for x in every), sum(x > 1 for x in every)))
    print('pitch within half a semitone: %d of %d' % (in_tune, len(every)))


if __name__ == '__main__':
    jobs, args = jobs_from_args(sys.argv[1:])
    if 'table' in args:
        if not os.path.exists(OUT):
            raise SystemExit(OUT + ' is missing. "python -m experiments.compare_seeds" runs the experiment and writes it.')
        with open(OUT) as f:
            summarise(json.load(f))
        sys.exit()
    rows = []
    os.makedirs(RUNS, exist_ok=True)
    for part in pmap(run_target, range(N_TARGETS), jobs):
        rows += part
        with open(OUT, 'w') as f:
            json.dump(rows, f)
    summarise(rows)
