"""Per-parameter uncertainty from repeated runs with different seeds.

If several independent searches land on the same value for a parameter, the
target constrains that parameter. If they scatter, either the parameter does
not matter for this sound or several settings are equally good. We report the
standard deviation per parameter (in 0-1 units) and, on synthetic targets,
compare it with the actual error so we can see if spread predicts error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .params import PARAM_NAMES
from .pipeline import run_method


def multi_seed(method, synth, target, loss="mss", budget=2000, seeds=range(5), callback=None, **kw):
    """Run the method for each seed. Returns (params (S, P), losses (S,), results)."""
    params, losses, results = [], [], []
    for s in seeds:
        r = run_method(method, synth, target, loss=loss, budget=budget, seed=int(s), **kw)
        params.append(r.best_params)
        losses.append(r.best_loss)
        results.append(r)
        if callback is not None:
            callback(int(s), r)
    return torch.stack(params), torch.tensor(losses), results


def uncertainty_report(params: torch.Tensor, losses: torch.Tensor, truth: torch.Tensor | None = None,
                       pitch_circular: bool = False) -> pd.DataFrame:
    """One row per parameter: mean, std, min, max across runs (+ error of the best run if truth known)."""
    p = params.detach().cpu().numpy()
    best = int(losses.argmin())
    rows = []
    for i, name in enumerate(PARAM_NAMES):
        row = {"param": name, "mean": p[:, i].mean(), "std": p[:, i].std(ddof=0), "min": p[:, i].min(),
               "max": p[:, i].max(), "best_run_value": p[best, i]}
        if truth is not None:
            t = float(truth[i])
            row["truth"] = t
            row["best_run_abs_error"] = abs(p[best, i] - t)
            row["mean_abs_error"] = float(np.mean(np.abs(p[:, i] - t)))
        rows.append(row)
    df = pd.DataFrame(rows)
    # label: tight (<0.05), moderate, loose (>0.2)
    df["trust"] = pd.cut(df["std"], bins=[-1, 0.05, 0.2, 10], labels=["tight", "moderate", "loose"])
    return df


def spread_vs_error(reports: list[pd.DataFrame]) -> pd.DataFrame:
    """Pool several reports (one per target) and correlate std with error, per parameter and overall."""
    from scipy.stats import spearmanr
    df = pd.concat(reports, ignore_index=True)
    rows = []
    for name, g in df.groupby("param"):
        if g["std"].nunique() > 1 and "mean_abs_error" in g:
            rho, p = spearmanr(g["std"], g["mean_abs_error"])
        else:
            rho, p = np.nan, np.nan
        rows.append({"param": name, "n": len(g), "mean_std": g["std"].mean(), "mean_err": g.get("mean_abs_error", pd.Series(dtype=float)).mean(),
                     "spearman_rho": rho, "p": p})
    if df["std"].nunique() > 1 and "mean_abs_error" in df:
        rho, p = spearmanr(df["std"], df["mean_abs_error"])
        rows.append({"param": "ALL", "n": len(df), "mean_std": df["std"].mean(), "mean_err": df["mean_abs_error"].mean(),
                     "spearman_rho": rho, "p": p})
    return pd.DataFrame(rows)
