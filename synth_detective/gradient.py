"""Gradient refinement: Adam on synth parameters through the differentiable synth.

Parameters are optimised as unconstrained logits and squashed with a sigmoid so
they stay in [0,1]. Several starting points are optimised in parallel in one
batch, because each row's loss is independent and Adam is element-wise. One
step of a batch of S starts counts as S renders (the backward pass is extra
compute, reported through wall-clock time).
"""
from __future__ import annotations

import time

import torch

from .params import N_PARAMS, random_params
from .losses import get_loss
from .genetic import SearchResult


def _logit(x, eps=1e-4):
    x = x.clamp(eps, 1 - eps)
    return torch.log(x) - torch.log(1 - x)


def gradient_search(synth, target: torch.Tensor, loss="mss", starts: torch.Tensor | None = None,
                    n_starts: int = 8, steps: int = 200, lr: float = 0.03, seed: int = 0,
                    max_renders: int | None = None, callback=None, patience: int | None = None) -> SearchResult:
    """Refine `starts` (S, N_PARAMS) with Adam. Random starts if none given."""
    loss_fn = get_loss(loss)
    device = target.device
    t0 = time.time()
    if starts is None:
        starts = random_params(n_starts, seed=seed, device=device)
    starts = starts.detach().to(device)
    S = starts.shape[0]
    z = torch.nn.Parameter(_logit(starts))
    opt = torch.optim.Adam([z], lr=lr)
    best_loss = torch.full((S,), float("inf"), device=device)
    best_params = starts.clone()
    history, snapshots = [], []
    renders = 0
    since_improve = 0
    for step in range(steps):
        if max_renders is not None and renders + S > max_renders:
            break
        opt.zero_grad()
        p = torch.sigmoid(z)
        audio = synth(p)
        l = loss_fn(audio, target)  # (S,)
        l.sum().backward()
        renders += S
        with torch.no_grad():
            improved = l < best_loss
            best_loss = torch.where(improved, l.detach(), best_loss)
            best_params[improved] = p.detach()[improved]
            # ignore non-finite gradients (safety for degenerate renders)
            z.grad[~torch.isfinite(z.grad)] = 0.0
        hist_val = float(best_loss.min())
        if history and hist_val >= history[-1] - 1e-6:
            since_improve += 1
        else:
            since_improve = 0
        history.append(hist_val)
        i = int(best_loss.argmin())
        snapshots.append(best_params[i].clone())
        if callback is not None:
            callback(step, best_params[i].clone(), hist_val, renders)
        if patience is not None and since_improve >= patience:
            break
        opt.step()
    i = int(best_loss.argmin())
    order = torch.argsort(best_loss)
    return SearchResult(best_params=best_params[i].clone(), best_loss=float(best_loss[i]), history=history,
                        renders=renders, seconds=time.time() - t0, population=best_params[order],
                        population_loss=best_loss[order], snapshots=snapshots, method="gd")
