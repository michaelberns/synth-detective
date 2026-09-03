"""The combined pipeline and a single entry point for all methods.

    run_method("ga" | "gd" | "hybrid", synth, target, loss, budget, seed)

`budget` is the number of synth renders the method is allowed. The hybrid
spends `ga_fraction` of it on the genetic stage and the rest on Adam from the
top-k genetic candidates. With `pitch_seed=True` a pitch tracker (pyin) runs on
the target and half of the GA population, or all gradient starts, begin at that
pitch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .genetic import GAConfig, genetic_search, SearchResult
from .gradient import gradient_search
from .params import random_params

METHODS = ["ga", "gd", "hybrid"]


@dataclass
class HybridConfig:
    ga_fraction: float = 0.6
    top_k: int = 8
    population: int = 64
    lr: float = 0.03


def pitch_seeded_starts(target: torch.Tensor, n: int, seed: int = 0, sr: int = 16000) -> torch.Tensor:
    """Random starts whose pitch parameter is set from a pitch tracker on the target."""
    import librosa
    import numpy as np
    from .params import PARAM_INDEX, hz_to_midi, PARAM_SPEC
    y = target.detach().cpu().numpy().astype(np.float32)
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=1200, sr=sr, frame_length=2048)
    starts = random_params(n, seed=seed, device=target.device)
    if voiced is not None and np.any(voiced):
        hz = float(np.nanmedian(f0[voiced]))
        spec = PARAM_SPEC[PARAM_INDEX["pitch"]]
        m = (hz_to_midi(hz) - spec.low) / (spec.high - spec.low)
        starts[:, PARAM_INDEX["pitch"]] = float(min(max(m, 0.0), 1.0))
    return starts


def run_method(method: str, synth, target: torch.Tensor, loss="mss", budget: int = 2000, seed: int = 0,
               ga_config: GAConfig | None = None, hybrid: HybridConfig | None = None,
               n_starts: int = 8, lr: float = 0.03, pitch_seed: bool = False, callback=None) -> SearchResult:
    hc = hybrid or HybridConfig()
    if method == "ga":
        cfg = ga_config or GAConfig(population=hc.population)
        cfg.generations = max(1, budget // cfg.population)
        cfg.max_renders = budget
        init = pitch_seeded_starts(target, cfg.population // 2, seed) if pitch_seed else None
        return genetic_search(synth, target, loss, cfg, seed=seed, init=init, callback=callback)

    if method == "gd":
        starts = pitch_seeded_starts(target, n_starts, seed) if pitch_seed else None
        steps = max(1, budget // n_starts)
        return gradient_search(synth, target, loss, starts=starts, n_starts=n_starts, steps=steps, lr=lr,
                               seed=seed, max_renders=budget, callback=callback)

    if method == "hybrid":
        t0 = time.time()
        ga_budget = int(budget * hc.ga_fraction)
        cfg = ga_config or GAConfig(population=hc.population)
        cfg.generations = max(1, ga_budget // cfg.population)
        cfg.max_renders = ga_budget
        init = pitch_seeded_starts(target, cfg.population // 2, seed) if pitch_seed else None
        ga = genetic_search(synth, target, loss, cfg, seed=seed, init=init, callback=callback)
        starts = ga.population[:hc.top_k]
        remaining = budget - ga.renders
        steps = max(1, remaining // starts.shape[0])
        gd = gradient_search(synth, target, loss, starts=starts, steps=steps, lr=hc.lr, seed=seed,
                             max_renders=remaining,
                             callback=(lambda s, p, l, r, off=ga.renders: callback(s + len(ga.history), p, l, r + off)) if callback else None)
        # keep whichever stage ended better (gd should not be worse, but be safe)
        if gd.best_loss <= ga.best_loss:
            best_params, best_loss = gd.best_params, gd.best_loss
        else:
            best_params, best_loss = ga.best_params, ga.best_loss
        return SearchResult(best_params=best_params, best_loss=best_loss, history=ga.history + gd.history,
                            renders=ga.renders + gd.renders, seconds=time.time() - t0,
                            population=gd.population, population_loss=gd.population_loss,
                            snapshots=ga.snapshots + gd.snapshots, method="hybrid")

    raise ValueError(f"unknown method {method!r}, choose from {METHODS}")
