"""Plot each similarity measure as a function of pitch shift, time shift and gain.

    python scripts/loss_surfaces.py
Writes results/loss_surface_<axis>.png and results/loss_surfaces.csv.
Also checks numerically that each loss gradient matches finite differences.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_detective.synth import Synth  # noqa: E402
from synth_detective.losses import LOSSES  # noqa: E402
from synth_detective.params import PARAM_INDEX  # noqa: E402
from synth_detective.evaluate import RESULTS_DIR  # noqa: E402


def main():
    torch.manual_seed(0)
    synth = Synth()
    base = torch.tensor([0.5, 0.66, 0.3, 0.0, 0.8, 0.2, 0.2, 0.5, 0.7, 0.5])
    target = synth(base)[0]
    rows = []
    RESULTS_DIR.mkdir(exist_ok=True)

    # pitch shift in semitones: pitch param spans 48 semitones
    semis = np.linspace(-14, 14, 141)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, fn in LOSSES.items():
        vals = []
        for s in semis:
            p = base.clone(); p[PARAM_INDEX["pitch"]] += s / 48.0
            vals.append(float(fn(synth(p), target)[0]))
            rows.append({"axis": "pitch_semitones", "x": s, "loss": name, "value": vals[-1]})
        axes[0].plot(semis, np.array(vals) / max(vals), label=name)
    axes[0].set_title("loss vs pitch shift (semitones)"); axes[0].legend(); axes[0].set_xlabel("semitones")
    for x in [-12, -7, 0, 7, 12]:
        axes[0].axvline(x, color="grey", lw=0.5, ls="--")

    # time shift in ms
    shifts = np.arange(-100, 101, 2)
    for name, fn in LOSSES.items():
        vals = []
        for ms in shifts:
            n = int(ms * 16)
            y = torch.roll(target, n)
            vals.append(float(fn(y[None], target)[0]))
            rows.append({"axis": "time_shift_ms", "x": ms, "loss": name, "value": vals[-1]})
        axes[1].plot(shifts, np.array(vals) / max(vals), label=name)
    axes[1].set_title("loss vs time shift (ms)"); axes[1].set_xlabel("ms")

    # gain in dB
    gains = np.linspace(-24, 12, 73)
    for name, fn in LOSSES.items():
        vals = []
        for g in gains:
            y = target * 10 ** (g / 20)
            vals.append(float(fn(y[None], target)[0]))
            rows.append({"axis": "gain_db", "x": g, "loss": name, "value": vals[-1]})
        axes[2].plot(gains, np.array(vals) / (max(vals) + 1e-9), label=name)
    axes[2].set_title("loss vs gain (dB)"); axes[2].set_xlabel("dB")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "loss_surfaces.png", dpi=120)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "loss_surfaces.csv", index=False)
    print("saved", RESULTS_DIR / "loss_surfaces.png")

    # gradient check: analytic vs central finite difference, in float64.
    # The pitch axis is so rugged (see the plot) that the step must be tiny: with
    # eps=1e-3 in 0-1 units (0.05 semitones) the slope already changes sign.
    print("\ngradient check (analytic vs finite difference, float64, eps=1e-8):")
    synth64 = Synth().double()
    base64 = base.double()
    target64 = synth64(base64)[0]
    p0 = base64.clone(); p0[PARAM_INDEX["pitch"]] += 0.5 / 48
    eps = 1e-8
    for name, fn in LOSSES.items():
        p = p0.clone().requires_grad_(True)
        fn(synth64(p), target64)[0].backward()
        for pname in ["pitch", "cutoff", "waveform", "attack"]:
            i = PARAM_INDEX[pname]
            pp, pm = p0.clone(), p0.clone()
            pp[i] += eps; pm[i] -= eps
            fd = (float(fn(synth64(pp), target64)[0]) - float(fn(synth64(pm), target64)[0])) / (2 * eps)
            an = float(p.grad[i])
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-9)
            print(f"  {name:8s} d/d{pname:9s} analytic={an:+12.4f} finite_diff={fd:+12.4f} rel_err={rel:.2e}")


if __name__ == "__main__":
    main()
