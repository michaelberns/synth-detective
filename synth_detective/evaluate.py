"""Run any method on any target set with the same budget and write CSV rows.

One row per (method, loss, target, seed) with:
    best loss under the guiding measure, distance under every measure,
    per-parameter absolute error (synthetic targets only), success flag,
    renders used, wall-clock seconds.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .params import PARAM_NAMES, param_error
from .losses import all_distances, LOSS_NAMES
from .pipeline import run_method
from .data import load_library, search_library, get_target, load_synthetic, synthetic_truth, SYNTH_DIR
from .synth import Synth

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SUCCESS_THRESHOLDS = {"mss": 1.0, "logmel": 1.0, "mfcc": 2.0, "wave_l2": 0.3}


def evaluate_one(method, synth, target, loss, budget, seed, truth=None, target_name="", **kw) -> dict:
    res = run_method(method, synth, target, loss=loss, budget=budget, seed=seed, **kw)
    with torch.no_grad():
        audio = synth(res.best_params)[0]
    dists = all_distances(audio, target)
    row = {"target": target_name, "method": method, "loss": loss, "seed": seed, "budget": budget,
           "best_loss": res.best_loss, "renders": res.renders, "seconds": round(res.seconds, 3),
           "success": int(dists[loss] <= SUCCESS_THRESHOLDS.get(loss, 1.0))}
    row.update({f"dist_{k}": v for k, v in dists.items()})
    row.update({f"found_{k}": float(res.best_params[i]) for i, k in enumerate(PARAM_NAMES)})
    if truth is not None:
        err = param_error(res.best_params, truth)
        row.update({f"err_{k}": float(err[i]) for i, k in enumerate(PARAM_NAMES)})
        row["err_mean"] = float(err.mean())
        row["err_pitch_semitones"] = float(err[0] * 48.0)
    return row, res


def select_targets(target_set: str, n: int | None = None, query: str = "", seed: int = 0):
    """Return a list of (name, audio, truth_or_None). target_set: synthetic | nsynth | clips | all | search."""
    lib = load_library()
    if target_set == "search":
        df = search_library(lib, query=query)
    elif target_set == "all":
        df = lib
    else:
        df = search_library(lib, source=target_set, query=query)
    if n is not None and len(df) > n:
        df = df.sample(n=n, random_state=seed).sort_index()
    truths = {}
    if (SYNTH_DIR / "params.csv").exists():
        sd = load_synthetic()
        truths = {r["name"]: synthetic_truth(r) for _, r in sd.iterrows()}
    out = []
    for _, r in df.iterrows():
        out.append((r["name"], get_target(r, align=(r["source"] == "clips")), truths.get(r["name"])))
    return out


def run_evaluation(methods=("ga", "gd", "hybrid"), losses=("mss",), target_set="synthetic", n_targets=20,
                   budget=2000, seeds=(0,), out_csv: Path | None = None, verbose=True, resume=True, **kw) -> pd.DataFrame:
    synth = Synth()
    targets = select_targets(target_set, n_targets)
    out_csv = Path(out_csv) if out_csv else RESULTS_DIR / f"eval_{target_set}_b{budget}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    done = set()
    if resume and out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = {(r["target"], r["method"], r["loss"], r["seed"]) for r in rows}
    total = len(targets) * len(methods) * len(losses) * len(seeds)
    i = len(done)
    for name, audio, truth in targets:
        for loss in losses:
            for method in methods:
                for seed in seeds:
                    if (name, method, loss, seed) in done:
                        continue
                    i += 1
                    t0 = time.time()
                    row, _ = evaluate_one(method, synth, audio, loss, budget, seed, truth, name, **kw)
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
                    if verbose:
                        print(f"[{i}/{total}] {name} {method} {loss} seed{seed}: loss={row['best_loss']:.4f} "
                              f"renders={row['renders']} {time.time()-t0:.1f}s", flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics per method and loss."""
    cols = ["best_loss", "success", "renders", "seconds"] + [c for c in df.columns if c.startswith("dist_")]
    if "err_mean" in df.columns:
        cols += ["err_mean", "err_pitch_semitones"] + [c for c in df.columns if c.startswith("err_") and c not in ("err_mean", "err_pitch_semitones")]
    return df.groupby(["loss", "method"])[cols].mean().round(4)


def paired_tests(df: pd.DataFrame, metric: str = "best_loss", loss: str | None = None) -> pd.DataFrame:
    """Wilcoxon signed-rank test between every pair of methods, paired by (target, seed)."""
    from scipy.stats import wilcoxon
    from itertools import combinations
    d = df if loss is None else df[df["loss"] == loss]
    piv = d.pivot_table(index=["target", "seed"], columns="method", values=metric)
    rows = []
    for a, b in combinations(sorted(piv.columns), 2):
        x = piv[[a, b]].dropna()
        if len(x) < 5:
            continue
        try:
            stat, p = wilcoxon(x[a], x[b])
        except ValueError:
            stat, p = np.nan, np.nan
        rows.append({"metric": metric, "a": a, "b": b, "n": len(x), "mean_a": x[a].mean(), "mean_b": x[b].mean(),
                     "a_wins": int((x[a] < x[b]).sum()), "wilcoxon_p": p})
    return pd.DataFrame(rows)
