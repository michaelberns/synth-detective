"""Genetic algorithm over normalised synth parameters.

Tournament selection, uniform crossover, Gaussian mutation, elitism.
The fitness is any similarity measure from `losses` (lower is better).
Every candidate render is counted so methods can be compared at equal budget.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .params import N_PARAMS
from .losses import get_loss


@dataclass
class GAConfig:
    population: int = 64
    generations: int = 30
    elite: int = 4
    tournament: int = 3
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2     # probability that a gene mutates
    mutation_sigma: float = 0.1    # std of the Gaussian step in 0-1 units
    sigma_decay: float = 0.97      # sigma multiplied by this each generation
    max_renders: int | None = None  # stop early once this many renders are used


@dataclass
class SearchResult:
    best_params: torch.Tensor
    best_loss: float
    history: list = field(default_factory=list)   # per generation / step best loss
    renders: int = 0
    seconds: float = 0.0
    population: torch.Tensor | None = None       # final population (sorted best first)
    population_loss: torch.Tensor | None = None
    snapshots: list = field(default_factory=list)  # best params per generation (for the demo)
    method: str = ""


def _evaluate(synth, loss_fn, pop, target, chunk=32):
    out = []
    with torch.no_grad():
        for i in range(0, pop.shape[0], chunk):
            audio = synth(pop[i:i + chunk])
            out.append(loss_fn(audio, target))
    return torch.cat(out)


def genetic_search(synth, target: torch.Tensor, loss="mss", config: GAConfig | None = None,
                   seed: int = 0, init: torch.Tensor | None = None, callback=None) -> SearchResult:
    """Run the GA. `target` is audio (N,). `init` optionally seeds part of the population."""
    cfg = config or GAConfig()
    loss_fn = get_loss(loss)
    g = torch.Generator().manual_seed(seed)
    device = target.device
    t0 = time.time()

    pop = torch.rand(cfg.population, N_PARAMS, generator=g).to(device)
    if init is not None:
        k = min(init.shape[0], cfg.population)
        pop[:k] = init[:k].to(device)
    fit = _evaluate(synth, loss_fn, pop, target)
    renders = cfg.population
    sigma = cfg.mutation_sigma
    history, snapshots = [], []

    for gen in range(cfg.generations):
        order = torch.argsort(fit)
        pop, fit = pop[order], fit[order]
        history.append(float(fit[0]))
        snapshots.append(pop[0].clone())
        if callback is not None:
            callback(gen, pop[0].clone(), float(fit[0]), renders)
        if cfg.max_renders is not None and renders + cfg.population > cfg.max_renders:
            break
        if gen == cfg.generations - 1:
            break

        n_children = cfg.population - cfg.elite
        # tournament selection of two parents per child
        cand = torch.randint(0, cfg.population, (2, n_children, cfg.tournament), generator=g)
        cand_fit = fit.cpu()[cand]
        winners = cand.gather(2, cand_fit.argmin(dim=2, keepdim=True)).squeeze(2)  # (2, n_children)
        p1, p2 = pop[winners[0]], pop[winners[1]]
        # uniform crossover
        do_cx = (torch.rand(n_children, 1, generator=g) < cfg.crossover_rate).to(device)
        mask = (torch.rand(n_children, N_PARAMS, generator=g) < 0.5).to(device)
        children = torch.where(do_cx & mask, p2, p1)
        # gaussian mutation
        mut = (torch.rand(n_children, N_PARAMS, generator=g) < cfg.mutation_rate).to(device)
        noise = (torch.randn(n_children, N_PARAMS, generator=g) * sigma).to(device)
        children = (children + mut * noise).clamp(0.0, 1.0)
        child_fit = _evaluate(synth, loss_fn, children, target)
        renders += n_children
        pop = torch.cat([pop[:cfg.elite], children])
        fit = torch.cat([fit[:cfg.elite], child_fit])
        sigma *= cfg.sigma_decay

    order = torch.argsort(fit)
    pop, fit = pop[order], fit[order]
    return SearchResult(best_params=pop[0].clone(), best_loss=float(fit[0]), history=history,
                        renders=renders, seconds=time.time() - t0, population=pop,
                        population_loss=fit, snapshots=snapshots, method="ga")
