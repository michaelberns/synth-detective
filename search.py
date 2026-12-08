# The search methods. All get the target audio, a similarity measure and
# a budget counted in synth renders, and return the best settings they found
# plus the history [(renders so far, best loss so far), ...].
#
# on_step is optional. It is called after every step with (renders, best loss,
# best settings) so the server can show the search while it runs. If it
# returns 'stop' the search ends early.

import numpy as np
import torch
from synth import render, rand, randn, N_PARAMS, PARAMS, PITCH_RANGE, SR


def run_ga(target, loss_fn, budget=2000, pop_size=32, mut_rate=0.2, mut_size=0.1, seed=0, on_step=None,
           return_pop=False):
    g = torch.Generator().manual_seed(seed)
    history = []
    with torch.no_grad():
        pop = rand(pop_size, N_PARAMS, generator=g)
        fit = loss_fn(render(pop), target)
        renders = pop_size
        history.append((renders, fit.min().item()))
        if on_step:
            on_step(renders, fit.min().item(), pop[fit.argmin()])

        while renders + pop_size <= budget:
            # tournament selection: pick two at random, the better one becomes a parent
            def pick():
                a = torch.randint(pop_size, (pop_size,), generator=g)
                b = torch.randint(pop_size, (pop_size,), generator=g)
                return torch.where(fit[a] < fit[b], a, b)

            mom, dad = pop[pick()], pop[pick()]

            # crossover: every setting comes from one of the two parents
            mask = rand(pop_size, N_PARAMS, generator=g) < 0.5
            kids = torch.where(mask, mom, dad)

            # mutation: nudge some settings a little
            hit = rand(pop_size, N_PARAMS, generator=g) < mut_rate
            noise = randn(pop_size, N_PARAMS, generator=g) * mut_size
            kids = torch.clamp(kids + hit * noise, 0, 1)

            # keep the best one from the last round unchanged
            kids[0] = pop[fit.argmin()]

            pop = kids
            fit = loss_fn(render(pop), target)
            renders += pop_size
            history.append((renders, fit.min().item()))
            if on_step and on_step(renders, fit.min().item(), pop[fit.argmin()]) == 'stop':
                break

    if return_pop:
        return pop, fit, history
    return pop[fit.argmin()].clone(), history


def run_grad(target, loss_fn, budget=2000, restarts=8, lr=0.05, seed=0, on_step=None, start=None):
    # start: optional (restarts, N_PARAMS) settings to begin from. random if not given.
    g = torch.Generator().manual_seed(seed)
    if start is None:
        start = rand(restarts, N_PARAMS, generator=g)
    restarts = start.shape[0]
    start = start.clamp(0.02, 0.98)
    # optimise z, settings = sigmoid(z), so they can never leave 0..1
    z = torch.log(start / (1 - start)).requires_grad_()
    opt = torch.optim.Adam([z], lr=lr)

    best_loss = float('inf')
    best_p = None
    history = []
    renders = 0
    for step in range(budget // restarts):
        p = torch.sigmoid(z)
        loss = loss_fn(render(p), target)        # one loss per restart
        renders += restarts

        i = loss.argmin().item()
        if loss[i].item() < best_loss:
            best_loss = loss[i].item()
            best_p = p[i].detach().clone()
        history.append((renders, best_loss))
        if on_step and on_step(renders, best_loss, best_p) == 'stop':
            break

        opt.zero_grad()
        loss.sum().backward()
        opt.step()

    return best_p, history


def estimate_pitch(target):
    """Pitch of the target in Hz from the autocorrelation, limited to the pitch range of the synth."""
    x = target.flatten().numpy()
    x = x[1600:1600 + 8192]                      # skip the first 100 ms (attack)
    spec = np.abs(np.fft.rfft(x, 2 * len(x))) ** 2
    # autocorrelation. padding the spectrum with zeros gives it at 8 points per
    # sample. with whole samples only, a bright sound whose period falls between
    # two samples loses its first peak and comes out an octave too low.
    fine = 8
    ac = np.fft.irfft(spec, fine * 2 * len(x))[:fine * len(x)]
    lo_hz, hi_hz = PITCH_RANGE
    lag_min, lag_max = int(fine * SR / hi_hz), int(fine * SR / lo_hz)
    part = ac[lag_min:lag_max + 1]
    # multiples of the period score just as high, so take the shortest lag that is close to the best
    lag = lag_min + int(np.where(part >= 0.9 * part.max())[0][0])
    # that point is on the way up to a peak, walk to the top of it
    while lag < lag_max and ac[lag + 1] > ac[lag]:
        lag += 1
    # the top lies between two points: fit a parabola through the three points around it
    a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c) if (b >= a and b >= c and a - 2 * b + c != 0) else 0.0
    return fine * SR / (lag + shift)


def run_grad_pitch(target, loss_fn, budget=2000, restarts=8, lr=0.05, seed=0, on_step=None):
    """Gradient method, but every restart begins at the estimated pitch of the target."""
    g = torch.Generator().manual_seed(seed)
    start = rand(restarts, N_PARAMS, generator=g)
    lo, hi = PARAMS[0][1], PARAMS[0][2]
    hz = min(max(estimate_pitch(target), lo), hi)
    start[:, 0] = np.log(hz / lo) / np.log(hi / lo)
    return run_grad(target, loss_fn, budget=budget, lr=lr, seed=seed, on_step=on_step, start=start)


def run_hybrid(target, loss_fn, budget=2000, pop_size=32, top=8, lr=0.02, seed=0, on_step=None):
    """Genetic algorithm for the first half of the budget, then the gradient
    method starts from the best different candidates of the last population."""
    ga_budget = budget // 2
    pop, fit, history = run_ga(target, loss_fn, budget=ga_budget, pop_size=pop_size, seed=seed,
                               on_step=on_step, return_pop=True)
    used = history[-1][0]
    ga_best, ga_loss = pop[fit.argmin()].clone(), fit.min().item()

    # the population has copies in it, so pick the best ones that are not the same
    start = []
    for i in fit.argsort().tolist():
        if all((pop[i] - s).abs().max() > 1e-6 for s in start):
            start.append(pop[i])
        if len(start) == top:
            break
    start = torch.stack(start)

    def shifted(renders, loss, params):
        # keep counting renders from where the genetic part stopped
        if on_step:
            if loss > ga_loss:
                return on_step(used + renders, ga_loss, ga_best)
            return on_step(used + renders, loss, params)

    best, h2 = run_grad(target, loss_fn, budget=budget - used, lr=lr, seed=seed, on_step=shifted, start=start)
    history = history + [(used + r, min(l, ga_loss)) for (r, l) in h2]
    if h2[-1][1] > ga_loss:
        best = ga_best
    return best, history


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


# ---- warm start: a parameter estimation network predicts the settings from the
# target audio, and the search is initialised at that estimate.
# The network is trained once by warmstart.py. kind = 'settings' or 'sound'
# picks which of the two networks is used (see warmstart.py).

def run_estimate(target, loss_fn, budget=1, seed=0, on_step=None, kind='settings'):
    """No search at all: the estimate of the network is the answer. One render."""
    from warmstart import estimate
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


def more_renders(search, factor=2.5):
    """The same search with 2.5 times the renders it is given. Our searches get 10000 renders, the
    NSGA-III of the SpiegeLib paper uses 23000. This gives ours 25000, to compare at their number too."""
    def run(target, loss_fn, budget=2000, **more):
        return search(target, loss_fn, budget=int(factor * budget), **more)
    return run


def fixed_renders(search, renders):
    """The same search with a set number of renders, whatever the experiment gives it. For the comparison
    with Shier's thesis, whose searches use about 850 and about 2000 renders."""
    def run(target, loss_fn, budget=None, **more):
        return search(target, loss_fn, budget=renders, **more)
    return run
