# Compares four ways to search on the same targets with the same render budget:
#
#   ga          genetic algorithm
#   grad        gradient method from random starts
#   grad_pitch  gradient method, every restart begins at the estimated pitch of the target
#   hybrid      genetic algorithm for half the budget, then gradient method from its best candidates
#
#   python compare_methods.py          writes runs/compare.csv and prints a summary
#
# All use the multi scale spectral loss.

import csv
import math
import sys
import numpy as np
import torch

from synth import rand, render, N_PARAMS, PARAMS
from losses import multiscale
from parallel import jobs_from_args, pmap
from search import run_ga, run_grad, run_grad_pitch, run_hybrid, estimate_pitch

N_TARGETS = 12      # the first 8 are the same targets as in run.py
SEEDS = [0, 1]
BUDGET = 2000
METHODS = {'ga': run_ga, 'grad': run_grad, 'grad_pitch': run_grad_pitch, 'hybrid': run_hybrid}


def to_hz(p):
    lo, hi = PARAMS[0][1], PARAMS[0][2]
    return lo * (hi / lo) ** p


def run_target(i):
    true_params = rand(N_TARGETS, N_PARAMS, generator=torch.Generator().manual_seed(475))
    p_true = true_params[i]
    with torch.no_grad():
        target = render(p_true[None, :])
    true_hz = to_hz(p_true[0].item())
    est_off = 12 * math.log2(estimate_pitch(target) / true_hz)
    rows = []
    for seed in SEEDS:
        for name, search in METHODS.items():
            best, history = search(target, multiscale, budget=BUDGET, seed=100 * seed + i)
            with torch.no_grad():
                loss = multiscale(render(best[None, :]), target).item()
            rows.append({
                'target': 't%02d' % i, 'seed': seed, 'method': name,
                'loss': round(loss, 4),
                'param_error': round((best - p_true).abs().mean().item(), 4),
                'pitch_off_semitones': round(12 * math.log2(to_hz(best[0].item()) / true_hz), 2),
                'estimate_off_semitones': round(est_off, 2),
                'renders': history[-1][0],
            })
            print(rows[-1], flush=True)
    return rows


def summarise(rows):
    print()
    print('%-11s %10s %10s %14s %12s' % ('method', 'mean loss', 'median', 'setting error', 'pitch right'))
    for name in METHODS:
        r = [x for x in rows if x['method'] == name]
        ok = sum(abs(x['pitch_off_semitones']) < 0.5 for x in r)
        print('%-11s %10.2f %10.2f %14.3f %8d / %d' % (
            name, np.mean([x['loss'] for x in r]), np.median([x['loss'] for x in r]),
            np.mean([x['param_error'] for x in r]), ok, len(r)))
    one = [x for x in rows if x['method'] == 'ga' and x['seed'] == SEEDS[0]]
    ok = sum(abs(x['estimate_off_semitones']) < 0.5 for x in one)
    print('pitch estimate alone is right for %d of %d targets' % (ok, len(one)))


def save(rows, path='runs/compare.csv'):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    # optional: target numbers on the command line, to run only some of them
    jobs, args = jobs_from_args(sys.argv[1:])      # -j N runs N targets at once
    which = [int(a) for a in args] or range(N_TARGETS)
    rows = []
    for part in pmap(run_target, which, jobs):
        rows += part
    save(rows)
    summarise(rows)
