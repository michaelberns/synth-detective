# The two search methods. Both get the target audio, a similarity measure and
# a budget counted in synth renders, and return the best settings they found
# plus the history [(renders so far, best loss so far), ...].
#
# on_step is optional. It is called after every step with (renders, best loss,
# best settings) so the server can show the search while it runs. If it
# returns 'stop' the search ends early.

import torch
from synth import render, N_PARAMS


def run_ga(target, loss_fn, budget=2000, pop_size=32, mut_rate=0.2, mut_size=0.1, seed=0, on_step=None):
    g = torch.Generator().manual_seed(seed)
    history = []
    with torch.no_grad():
        pop = torch.rand(pop_size, N_PARAMS, generator=g)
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
            mask = torch.rand(pop_size, N_PARAMS, generator=g) < 0.5
            kids = torch.where(mask, mom, dad)

            # mutation: nudge some settings a little
            hit = torch.rand(pop_size, N_PARAMS, generator=g) < mut_rate
            noise = torch.randn(pop_size, N_PARAMS, generator=g) * mut_size
            kids = torch.clamp(kids + hit * noise, 0, 1)

            # keep the best one from the last round unchanged
            kids[0] = pop[fit.argmin()]

            pop = kids
            fit = loss_fn(render(pop), target)
            renders += pop_size
            history.append((renders, fit.min().item()))
            if on_step and on_step(renders, fit.min().item(), pop[fit.argmin()]) == 'stop':
                break

    return pop[fit.argmin()].clone(), history


def run_grad(target, loss_fn, budget=2000, restarts=8, lr=0.05, seed=0, on_step=None):
    g = torch.Generator().manual_seed(seed)
    start = torch.rand(restarts, N_PARAMS, generator=g).clamp(0.02, 0.98)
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
