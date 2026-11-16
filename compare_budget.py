# What happens with more renders? Runs five searches on 12 targets with a
# small budget (2000 renders) and a large one (10000 renders).
#
#   python compare_budget.py          writes runs/compare_budget.csv
#   pip install cma                   needed for the three CMA-ES searches

import csv
import math
import sys
import numpy as np
import torch

from synth import rand, render, N_PARAMS
from losses import multiscale
from parallel import jobs_from_args, pmap
from search import run_ga, run_hybrid, run_cmaes, run_cmaes_restarts, run_ga_cmaes
from compare_methods import to_hz

N_TARGETS = 12
BUDGETS = [2000, 10000]
METHODS = {'ga': run_ga, 'hybrid': run_hybrid, 'cmaes': run_cmaes, 'cmaes_restarts': run_cmaes_restarts,
           'ga_cmaes': run_ga_cmaes}


def run_target(i):
    true_params = rand(N_TARGETS, N_PARAMS, generator=torch.Generator().manual_seed(475))
    p_true = true_params[i]
    with torch.no_grad():
        target = render(p_true[None, :])
    rows = []
    for budget in BUDGETS:
        for name, search in METHODS.items():
            best, history = search(target, multiscale, budget=budget, seed=i)
            with torch.no_grad():
                loss = multiscale(render(best[None, :]), target).item()
            rows.append({
                'target': 't%02d' % i, 'budget': budget, 'method': name,
                'loss': round(loss, 4),
                'param_error': round((best - p_true).abs().mean().item(), 4),
                'worst_param_error': round((best - p_true).abs().max().item(), 4),
                'pitch_off_semitones': round(12 * math.log2(to_hz(best[0].item()) / to_hz(p_true[0].item())), 3),
            })
            print(rows[-1], flush=True)
    return rows


def summarise(rows):
    print()
    print('%-7s %-15s %10s %14s %12s %12s' % ('budget', 'method', 'median loss', 'setting error', 'pitch right', 'loss < 0.5'))
    for budget in BUDGETS:
        for name in METHODS:
            r = [x for x in rows if x['method'] == name and x['budget'] == budget]
            print('%-7d %-15s %10.2f %14.3f %8d / %d %8d / %d' % (
                budget, name, np.median([x['loss'] for x in r]), np.mean([x['param_error'] for x in r]),
                sum(abs(x['pitch_off_semitones']) < 0.5 for x in r), len(r),
                sum(x['loss'] < 0.5 for x in r), len(r)))


def save(rows, path='runs/compare_budget.csv'):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    jobs, args = jobs_from_args(sys.argv[1:])      # -j N runs N targets at once
    which = [int(a) for a in args] or range(N_TARGETS)
    rows = []
    for part in pmap(run_target, which, jobs):
        rows += part
    save(rows)
    summarise(rows)
