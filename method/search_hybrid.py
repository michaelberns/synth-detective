# The two first searches combined: the genetic algorithm finds the area, then
# gradient descent refines the best candidates it ended with.
#
# Like every search it gets the target audio, a similarity measure and a
# budget counted in synth renders, and returns the best settings it found
# plus the history [(renders so far, best loss so far), ...]. on_step is
# optional: it is called after every step with (renders, best loss, best
# settings), and if it returns 'stop' the search ends early.

import torch
from method.search_genetic import run_ga
from method.search_gradient import run_grad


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
