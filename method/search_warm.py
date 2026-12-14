# Warm start: a network estimates the settings from the target audio, and the
# search begins at that estimate. The network is trained once by
# warmstart.py. kind = 'settings' or 'sound' picks which of its two networks
# is used.
#
# run_warm_cmaes_restarts is our final method: CMA-ES from the estimate, and
# when a run has converged a new one starts.
#
# Like every search it gets the target audio, a similarity measure and a
# budget counted in synth renders, and returns the best settings it found
# plus the history [(renders so far, best loss so far), ...]. on_step is
# optional: it is called after every step with (renders, best loss, best
# settings), and if it returns 'stop' the search ends early.

import numpy as np
import torch
from method.synth import render, rand, randn, N_PARAMS
from method.search_cmaes import run_cmaes
from method.search_gradient import run_grad


def run_estimate(target, loss_fn, budget=1, seed=0, on_step=None, kind='settings'):
    """No search at all: the estimate of the network is the answer. One render."""
    from method.warmstart import estimate
    p = estimate(target, kind)
    with torch.no_grad():
        loss = loss_fn(render(p[None, :]), target).item()
    if on_step:
        on_step(1, loss, p)
    return p, [(1, loss)]


def run_warm_cmaes(target, loss_fn, budget=2000, pop_size=32, sigma=0.1, seed=0, on_step=None, kind='settings'):
    """Warm started CMA-ES: the mean starts at the network estimate, with a
    small step size. The estimate counts as one render."""
    p0, history = run_estimate(target, loss_fn, on_step=on_step, kind=kind)
    loss0 = history[0][1]

    def shifted(renders, loss, params):
        # keep counting renders after the estimate, and never report worse than the estimate
        if on_step:
            if loss > loss0:
                return on_step(1 + renders, loss0, p0)
            return on_step(1 + renders, loss, params)

    best, h = run_cmaes(target, loss_fn, budget=budget - 1, pop_size=pop_size, sigma=sigma, seed=seed,
                        on_step=shifted, start=p0)
    history = history + [(1 + r, min(l, loss0)) for (r, l) in h]
    if h[-1][1] > loss0:
        best = p0
    return best, history


def run_warm_cmaes_restarts(target, loss_fn, budget=2000, pop_size=32, seed=0, on_step=None, kind='settings'):
    """Warm started CMA-ES that starts again when it has converged, until the renders are used up.

    A CMA-ES run that has converged gains nothing from more renders: its candidates all lie on one
    point. Plain run_warm_cmaes keeps sampling there. Here the run ends when it has converged (the
    step size or the gain of the last rounds is under a small limit) and a new run begins:

      1. from the estimate, step size 0.1. This is run_warm_cmaes with the same seed, so up to the
         point where it converges both searches are the same
      2. from the estimate, step size 0.02. For a good estimate next to a narrow dip that the wider
         first run stepped over
      3. and on: from a random place, step size 0.25, like a cold start. For a wrong estimate

    The best candidate of all runs is the answer. Restarts are a standard part of CMA-ES
    (Auger and Hansen 2005, Hansen 2009). The estimate counts as one render."""
    import cma
    p0, history = run_estimate(target, loss_fn, on_step=on_step, kind=kind)
    best_loss, best_p = history[0][1], p0
    g = torch.Generator().manual_seed(seed)
    renders, run = 1, 0
    with torch.no_grad():
        while renders + pop_size <= budget:
            x0, sigma = (p0, 0.1) if run == 0 else (p0, 0.02) if run == 1 else (rand(N_PARAMS, generator=g), 0.25)
            es = cma.CMAEvolutionStrategy(x0.tolist(), sigma, {
                'bounds': [0, 1], 'popsize': pop_size, 'seed': seed + 1 if run == 0 else 1000 * seed + run, 'verbose': -9,
                'tolx': 1e-4, 'tolfun': 1e-4})
            while renders + pop_size <= budget and not es.stop():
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
                    return best_p, history
            run += 1
    return best_p, history


def run_warm_grad(target, loss_fn, budget=2000, restarts=8, lr=0.02, spread=0.05, seed=0, on_step=None, kind='settings'):
    """Warm started gradient method. The first restart is the network estimate
    itself, the others are the estimate with a little noise on it. The
    estimate counts as one render."""
    p0, history = run_estimate(target, loss_fn, on_step=on_step, kind=kind)
    loss0 = history[0][1]
    g = torch.Generator().manual_seed(seed)
    start = (p0[None, :] + spread * randn(restarts, N_PARAMS, generator=g)).clamp(0, 1)
    start[0] = p0

    def shifted(renders, loss, params):
        if on_step:
            if loss > loss0:
                return on_step(1 + renders, loss0, p0)
            return on_step(1 + renders, loss, params)

    best, h = run_grad(target, loss_fn, budget=budget - 1, lr=lr, seed=seed, on_step=shifted, start=start)
    history = history + [(1 + r, min(l, loss0)) for (r, l) in h]
    if h[-1][1] > loss0:
        best = p0
    return best, history
