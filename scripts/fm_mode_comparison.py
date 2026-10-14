"""Compare Synth(fm_mode="legacy") against Synth(fm_mode="carrier") on identifiability.

For each mode, `n` synthetic targets (same random parameters in both modes) are
rendered into `out_dir/<mode>` and four measurements are made with the logmel loss:

  1. pyin pitch estimate within 1 semitone of the true pitch
  2. pitch sweep (other params at truth / at neutral 0.5): argmin within 1 semitone
  3. Adam from truth + 0.05 normalised noise: final loss and pitch-within-1-semitone
  4. GA and hybrid at a fixed budget: pitch-within-1-semitone and mean parameter error

Usage: python scripts/fm_mode_comparison.py --n 40 --budget 1500 --out-dir /tmp/fm_cmp --md results/fm_mode_comparison.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_detective.synth import Synth  # noqa: E402
from synth_detective.params import PARAM_INDEX, PARAM_SPEC, N_PARAMS, hz_to_midi  # noqa: E402
from synth_detective.losses import get_loss  # noqa: E402
from synth_detective.gradient import gradient_search  # noqa: E402
from synth_detective.pipeline import run_method  # noqa: E402
from synth_detective.data import make_synthetic_targets, load_synthetic, synthetic_truth, load_audio  # noqa: E402

PI = PARAM_INDEX["pitch"]
SPEC = PARAM_SPEC[PI]
SEMITONE = 1.0 / (SPEC.high - SPEC.low)  # one semitone in normalised pitch units


def pitch_ok(found_norm, true_norm) -> bool:
    return bool(abs(float(found_norm) - float(true_norm)) <= SEMITONE)


def pyin_norm(y: np.ndarray, sr: int = 16000) -> float:
    import librosa
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=1200, sr=sr, frame_length=2048)
    if voiced is None or not np.any(voiced):
        return float("nan")
    return (hz_to_midi(float(np.nanmedian(f0[voiced]))) - SPEC.low) / (SPEC.high - SPEC.low)


@torch.no_grad()
def pitch_sweep(synth, loss_fn, target, base: torch.Tensor, n_grid: int = 193) -> float:
    """Return the normalised pitch with the lowest loss when every other param is `base`."""
    grid = torch.linspace(0, 1, n_grid)
    pop = base[None, :].repeat(n_grid, 1)
    pop[:, PI] = grid
    losses = []
    for i in range(0, n_grid, 32):
        losses.append(loss_fn(synth(pop[i:i + 32]), target))
    losses = torch.cat(losses)
    return float(grid[int(losses.argmin())])


def run_mode(mode: str, n: int, budget: int, out_dir: Path, seed: int, noise: float, log,
             search_seed: int = 0) -> pd.DataFrame:
    """`seed` renders the targets; `search_seed` must differ or the truth lands in the GA's initial population."""
    assert search_seed != seed
    synth = Synth(fm_mode=mode)
    loss_fn = get_loss("logmel")
    d = out_dir / mode
    make_synthetic_targets(n, seed=seed, out_dir=d, synth=synth)
    df = load_synthetic(d)
    rows = []
    g = torch.Generator().manual_seed(seed + 1)
    for i, row in df.iterrows():
        t0 = time.time()
        truth = synthetic_truth(row)
        target = load_audio(d / row["file"])
        y = target.numpy()
        r = {"mode": mode, "name": row["name"], "true_pitch": float(truth[PI])}
        # 1. pyin
        pn = pyin_norm(y)
        r["pyin_pitch"] = pn
        r["pyin_ok"] = bool(np.isfinite(pn) and pitch_ok(pn, truth[PI]))
        # 2. sweeps
        r["sweep_truth_ok"] = pitch_ok(pitch_sweep(synth, loss_fn, target, truth.clone()), truth[PI])
        r["sweep_neutral_ok"] = pitch_ok(pitch_sweep(synth, loss_fn, target, torch.full((N_PARAMS,), 0.5)), truth[PI])
        # 3. Adam from truth + noise (4 noisy starts, 200 steps)
        starts = (truth[None, :] + noise * torch.randn(4, N_PARAMS, generator=g)).clamp(0, 1)
        gd = gradient_search(synth, target, "logmel", starts=starts, steps=200, lr=0.03, seed=search_seed)
        r["adam_loss"] = gd.best_loss
        r["adam_pitch_ok"] = pitch_ok(float(gd.best_params[PI]), truth[PI])
        r["adam_err"] = float((gd.best_params - truth).abs().mean())
        # 4. GA and hybrid
        for m in ("ga", "hybrid"):
            res = run_method(m, synth, target, loss="logmel", budget=budget, seed=search_seed)
            r[f"{m}_loss"] = res.best_loss
            r[f"{m}_pitch_ok"] = pitch_ok(float(res.best_params[PI]), truth[PI])
            r[f"{m}_err"] = float((res.best_params - truth).abs().mean())
        rows.append(r)
        log(f"[{mode}] {i + 1}/{n} {row['name']} {time.time() - t0:.1f}s "
            f"pyin={r['pyin_ok']} swT={r['sweep_truth_ok']} swN={r['sweep_neutral_ok']} "
            f"adam={r['adam_loss']:.3f}/{r['adam_pitch_ok']} ga={r['ga_pitch_ok']} hy={r['hybrid_pitch_ok']}")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for mode, g in df.groupby("mode"):
        out[mode] = {
            "pyin pitch within 1 st": g["pyin_ok"].mean(),
            "sweep (others at truth) within 1 st": g["sweep_truth_ok"].mean(),
            "sweep (others at 0.5) within 1 st": g["sweep_neutral_ok"].mean(),
            "Adam from truth+0.05: mean final loss": g["adam_loss"].mean(),
            "Adam from truth+0.05: median final loss": g["adam_loss"].median(),
            "Adam from truth+0.05: pitch within 1 st": g["adam_pitch_ok"].mean(),
            "GA: pitch within 1 st": g["ga_pitch_ok"].mean(),
            "GA: mean param error": g["ga_err"].mean(),
            "GA: mean final loss": g["ga_loss"].mean(),
            "hybrid: pitch within 1 st": g["hybrid_pitch_ok"].mean(),
            "hybrid: mean param error": g["hybrid_err"].mean(),
            "hybrid: mean final loss": g["hybrid_loss"].mean(),
        }
    return pd.DataFrame(out)


def to_markdown(summary: pd.DataFrame, n: int, budget: int, seconds: float) -> str:
    lines = ["# FM mode comparison: legacy vs carrier", "",
             "`Synth(fm_mode=\"legacy\")` renders harmonic k as `sin(k * (2*pi*f0*t + I*sin(2*pi*f0*r*t)))`, "
             "so harmonic k has modulation index `k*I`. `Synth(fm_mode=\"carrier\")` renders "
             "`sin(k*2*pi*f0*t + I*sin(2*pi*f0*r*t))`, so every harmonic has modulation index `I`.", "",
             f"{n} synthetic targets per mode (same random parameters, seed 1234), logmel loss, "
             f"search budget {budget} renders (search seed 0), Adam: 4 starts at truth + 0.05 normalised Gaussian noise, "
             f"200 steps, lr 0.03. Pitch sweep: 193-point grid (0.25 semitone). "
             f"'within 1 st' = within one semitone of the true pitch. Param error = mean absolute "
             f"normalised (0-1) error over all 10 parameters. Total run time {seconds / 60:.1f} min.", "",
             "| metric | legacy | carrier |", "|---|---|---|"]
    for k in summary.index:
        a, b = summary.loc[k, "legacy"], summary.loc[k, "carrier"]
        fmt = (lambda v: f"{100 * v:.0f}%") if ("within" in k) else (lambda v: f"{v:.3f}")
        lines.append(f"| {k} | {fmt(a)} | {fmt(b)} |")
    lines.append("")
    lines.append("Reproduce: `python scripts/fm_mode_comparison.py --n %d --budget %d`" % (n, budget))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--out-dir", type=Path, required=True, help="scratch folder for the rendered targets")
    ap.add_argument("--md", type=Path, default=Path("results/fm_mode_comparison.md"))
    ap.add_argument("--modes", nargs="+", default=["legacy", "carrier"])
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    dfs = [run_mode(m, args.n, args.budget, args.out_dir, args.seed, args.noise, log) for m in args.modes]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(args.out_dir / "fm_mode_comparison_rows.csv", index=False)
    summary = summarize(df)
    print(summary.to_string())
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(to_markdown(summary, args.n, args.budget, time.time() - t0))
    print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
