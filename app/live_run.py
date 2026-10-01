"""Run the four search methods one after another in a background thread.

The Streamlit page polls `ComparisonRun` a few times per second and redraws
its placeholders. Keeping the search off the script thread means a rerun
(a click on Stop, a change of page) never kills a method half way: the
thread carries on, and the next script run re-attaches to it.
"""
from __future__ import annotations

import threading
import time
import traceback

import torch

from synth_detective.losses import all_distances, get_loss
from synth_detective.params import PARAM_NAMES, param_error, random_params
from synth_detective.pipeline import run_method

# (key, run_method name, pitch_seed forced on)
METHOD_PLAN = [
    ("ga", "ga", False),
    ("gd", "gd", False),
    ("hybrid", "hybrid", False),
    ("hybrid_pitch", "hybrid", True),
]
METHOD_KEYS = [k for k, _, _ in METHOD_PLAN]


def loss_ceiling(synth, target: torch.Tensor, loss: str, n: int = 64, seed: int = 0) -> float:
    """Median loss of random candidates: a fixed top for the shared loss chart."""
    with torch.no_grad():
        values = get_loss(loss)(synth(random_params(n, seed=seed)), target)
    return float(values.median()) * 1.15


class ComparisonRun:
    """Mutable state shared between the worker thread and the page."""

    def __init__(self, synth, target, target_name, truth, loss, budget, seed, pitch_seed):
        self.synth = synth
        self.target = target
        self.target_name = target_name
        self.truth = truth
        self.loss = loss
        self.budget = int(budget)
        self.seed = int(seed)
        self.pitch_seed = bool(pitch_seed)
        self.y_max = loss_ceiling(synth, target, loss, seed=self.seed)
        self.stop = False
        self.done = False
        self.error: str | None = None
        self.current: str | None = None
        self.status = {k: "waiting" for k in METHOD_KEYS}
        self.live: dict[str, dict] = {}           # key -> latest callback payload
        self.history = {k: [] for k in METHOD_KEYS}  # key -> [(renders, best loss)]
        self.results: dict[str, dict] = {}        # key -> finished summary
        self.started_at: dict[str, float] = {}

    # ---------------------------------------------------------------- worker
    def start(self):
        threading.Thread(target=self._work, daemon=True, name="synth-detective-run").start()

    def _work(self):
        try:
            for key, method, forced_pitch in METHOD_PLAN:
                if self.stop:
                    self.status[key] = "skipped"
                    continue
                self._run_one(key, method, forced_pitch or self.pitch_seed)
        except Exception:  # surfaced on the page
            self.error = traceback.format_exc()
        finally:
            self.current = None
            self.done = True

    def _run_one(self, key, method, pitch_seed):
        self.current = key
        self.status[key] = "running"
        self.started_at[key] = time.time()

        def cb(step, params, best, renders):
            self.history[key].append((int(renders), float(best)))
            self.live[key] = {"step": step, "params": params, "loss": float(best), "renders": int(renders)}

        res = run_method(method, self.synth, self.target, loss=self.loss, budget=self.budget,
                         seed=self.seed, pitch_seed=pitch_seed, callback=cb)
        with torch.no_grad():
            audio = self.synth(res.best_params.reshape(1, -1))[0]
        summary = {
            "params": res.best_params.detach().clone(),
            "audio": audio,
            "loss": float(res.best_loss),
            "renders": int(res.renders),
            "seconds": float(res.seconds),
            "distances": all_distances(audio, self.target),
        }
        if self.truth is not None:
            err = param_error(res.best_params, self.truth)
            summary["errors"] = {k: float(err[i]) for i, k in enumerate(PARAM_NAMES)}
            summary["err_mean"] = float(err.mean())
            summary["err_pitch_semitones"] = float(err[0] * 48.0)
        self.results[key] = summary
        self.status[key] = "done"

    # ---------------------------------------------------------------- queries
    @property
    def running(self) -> bool:
        return not self.done

    def elapsed(self, key) -> float:
        t0 = self.started_at.get(key)
        return 0.0 if t0 is None else time.time() - t0
