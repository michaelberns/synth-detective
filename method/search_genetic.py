# The genetic algorithm. It keeps a population of settings, lets the better
# ones have children (crossover), changes a few settings of every child a
# little (mutation), and keeps the best one of a round unchanged.
#
# Like every search it gets the target audio, a similarity measure and a
# budget counted in synth renders, and returns the best settings it found
# plus the history [(renders so far, best loss so far), ...]. on_step is
# optional: it is called after every step with (renders, best loss, best
# settings), and if it returns 'stop' the search ends early.

import torch
from method.synth import render, rand, randn, N_PARAMS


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
