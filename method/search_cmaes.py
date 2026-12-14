# CMA-ES, the Covariance Matrix Adaptation Evolution Strategy (Hansen and
# Ostermeier 2001), with the cma package. Three ways to start it: from the
# middle of every setting (cold start), from several random places, and from
# the best candidate of a short genetic search.
#
# The warm start, from the estimate of a network, is in search_warm.py.
#
# Like every search it gets the target audio, a similarity measure and a
# budget counted in synth renders, and returns the best settings it found
# plus the history [(renders so far, best loss so far), ...]. on_step is
# optional: it is called after every step with (renders, best loss, best
# settings), and if it returns 'stop' the search ends early.

import numpy as np
import torch
from method.synth import render, rand, N_PARAMS
from method.search_genetic import run_ga


def run_cmaes(target, loss_fn, budget=2000, pop_size=32, sigma=0.25, seed=0, on_step=None, start=None):
    """CMA-ES (Hansen and Ostermeier 2001), using the cma package.
    Like the genetic algorithm it only needs the loss of each candidate. The
    difference: it keeps a mean and a covariance matrix of the good candidates
    and samples the next round from them, so the step size and the search
    directions adapt while it runs.
    start: optional settings to begin at. The middle of every setting if not given."""
    import cma
    es = cma.CMAEvolutionStrategy([0.5] * N_PARAMS if start is None else start.tolist(), sigma,
                                  {'bounds': [0, 1], 'popsize': pop_size, 'seed': seed + 1, 'verbose': -9})
    best_loss, best_p = float('inf'), None
    history = []
    renders = 0
    with torch.no_grad():
        while renders + pop_size <= budget:
            cand = es.ask()
            pop = torch.tensor(np.array(cand))
            fit = loss_fn(render(pop), target)
            es.tell(cand, fit.tolist())
            renders += pop_size
            if fit.min().item() < best_loss:
                best_loss = fit.min().item()
                best_p = pop[fit.argmin()].clone()
            history.append((renders, best_loss))
            if on_step and on_step(renders, best_loss, best_p) == 'stop':
                break
    return best_p, history


def run_cmaes_restarts(target, loss_fn, budget=2000, pop_size=32, starts=4, seed=0, on_step=None):
    """CMA-ES with several starts, against the wrong pitch trap.
    Half of the budget is split over a few short runs that begin at random
    places. The run that got furthest then continues with the other half."""
    import cma
    g = torch.Generator().manual_seed(seed)
    short = (budget // 2) // starts
    best_loss, best_p = float('inf'), None
    history = []
    renders = 0

    def advance(es, n):
        nonlocal best_loss, best_p, renders
        run_best = float('inf')
        done = 0
        while done + pop_size <= n:
            cand = es.ask()
            pop = torch.tensor(np.array(cand))
            with torch.no_grad():
                fit = loss_fn(render(pop), target)
            es.tell(cand, fit.tolist())
            done += pop_size
            renders += pop_size
            run_best = min(run_best, fit.min().item())
            if fit.min().item() < best_loss:
                best_loss = fit.min().item()
                best_p = pop[fit.argmin()].clone()
            history.append((renders, best_loss))
            if on_step and on_step(renders, best_loss, best_p) == 'stop':
                break
        return run_best

    runs = []
    for k in range(starts):
        x0 = rand(N_PARAMS, generator=g).tolist()
        es = cma.CMAEvolutionStrategy(x0, 0.25, {'bounds': [0, 1], 'popsize': pop_size,
                                                 'seed': 1000 * seed + k + 1, 'verbose': -9})
        runs.append((advance(es, short), k, es))
    winner = min(runs)[2]
    advance(winner, budget - renders)
    return best_p, history


def run_ga_cmaes(target, loss_fn, budget=2000, pop_size=32, sigma=0.1, seed=0, on_step=None):
    """Genetic algorithm for the first fifth of the budget, then CMA-ES starts
    at its best candidate with a small step size and uses the rest."""
    import cma
    ga_best, history = run_ga(target, loss_fn, budget=budget // 5, pop_size=pop_size, seed=seed, on_step=on_step)
    renders = history[-1][0]
    best_loss, best_p = history[-1][1], ga_best
    es = cma.CMAEvolutionStrategy(ga_best.tolist(), sigma,
                                  {'bounds': [0, 1], 'popsize': pop_size, 'seed': seed + 1, 'verbose': -9})
    with torch.no_grad():
        while renders + pop_size <= budget:
            cand = es.ask()
            pop = torch.tensor(np.array(cand))
            fit = loss_fn(render(pop), target)
            es.tell(cand, fit.tolist())
            renders += pop_size
            if fit.min().item() < best_loss:
                best_loss = fit.min().item()
                best_p = pop[fit.argmin()].clone()
            history.append((renders, best_loss))
            if on_step and on_step(renders, best_loss, best_p) == 'stop':
                break
    return best_p, history
