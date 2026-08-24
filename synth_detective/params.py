"""Parameter specification.

Every synth parameter is searched in a normalised 0-1 range. The mapping to
real units is chosen so that equal steps in 0-1 are roughly equal steps in
perception: pitch is linear in MIDI note (log frequency), cutoff, FM ratio,
resonance and envelope times are logarithmic, sustain and waveform mix are
linear.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ParamSpec:
    name: str
    low: float
    high: float
    scale: str  # "lin" or "log"
    unit: str
    description: str


PARAM_SPEC: list[ParamSpec] = [
    ParamSpec("pitch", 36.0, 84.0, "lin", "midi", "Oscillator pitch, MIDI note 36 (C2) to 84 (C6)"),
    ParamSpec("waveform", 0.0, 3.0, "lin", "index", "Continuous crossfade sine(0) -> triangle(1) -> saw(2) -> square(3)"),
    ParamSpec("fm_ratio", 0.5, 8.0, "log", "ratio", "FM modulator frequency as a ratio of carrier"),
    ParamSpec("fm_amount", 0.0, 6.0, "lin", "index", "FM modulation index"),
    ParamSpec("cutoff", 100.0, 8000.0, "log", "Hz", "Low-pass filter cutoff"),
    ParamSpec("resonance", 0.5, 10.0, "log", "Q", "Low-pass filter resonance (Q)"),
    ParamSpec("attack", 0.001, 0.5, "log", "s", "Envelope attack time"),
    ParamSpec("decay", 0.01, 1.0, "log", "s", "Envelope decay time"),
    ParamSpec("sustain", 0.0, 1.0, "lin", "level", "Envelope sustain level"),
    ParamSpec("release", 0.01, 1.0, "log", "s", "Envelope release time"),
]
PARAM_NAMES = [p.name for p in PARAM_SPEC]
N_PARAMS = len(PARAM_SPEC)
PARAM_INDEX = {p.name: i for i, p in enumerate(PARAM_SPEC)}


def _lo_hi(like):
    lo = torch.tensor([p.low for p in PARAM_SPEC], dtype=torch.float32)
    hi = torch.tensor([p.high for p in PARAM_SPEC], dtype=torch.float32)
    is_log = torch.tensor([p.scale == "log" for p in PARAM_SPEC])
    if isinstance(like, torch.Tensor):
        lo, hi, is_log = lo.to(like.device), hi.to(like.device), is_log.to(like.device)
    return lo, hi, is_log


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Map normalised parameters in [0,1] (…, N_PARAMS) to real units."""
    x = x.clamp(0.0, 1.0)
    lo, hi, is_log = _lo_hi(x)
    lin = lo + x * (hi - lo)
    log = torch.exp(torch.log(lo.clamp_min(1e-9)) + x * (torch.log(hi) - torch.log(lo.clamp_min(1e-9))))
    return torch.where(is_log, log, lin)


def normalize(real: torch.Tensor) -> torch.Tensor:
    """Inverse of `denormalize`."""
    lo, hi, is_log = _lo_hi(real)
    lin = (real - lo) / (hi - lo)
    log = (torch.log(real.clamp_min(1e-9)) - torch.log(lo.clamp_min(1e-9))) / (torch.log(hi) - torch.log(lo.clamp_min(1e-9)))
    return torch.where(is_log, log, lin).clamp(0.0, 1.0)


def midi_to_hz(midi):
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def hz_to_midi(hz):
    return 69.0 + 12.0 * math.log2(max(hz, 1e-6) / 440.0)


def random_params(n: int, seed: int | None = None, device="cpu") -> torch.Tensor:
    """Uniform random normalised parameters, shape (n, N_PARAMS)."""
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    return torch.rand(n, N_PARAMS, generator=g).to(device)


def params_to_dict(x: torch.Tensor, real: bool = True) -> dict:
    """One parameter vector to a {name: value} dict (real units by default)."""
    x = x.detach().reshape(-1)
    v = denormalize(x) if real else x
    return {n: float(v[i]) for i, n in enumerate(PARAM_NAMES)}


def dict_to_params(d: dict, real: bool = True) -> torch.Tensor:
    x = torch.tensor([float(d[n]) for n in PARAM_NAMES], dtype=torch.float32)
    return normalize(x) if real else x


def describe_params(x: torch.Tensor) -> str:
    d = params_to_dict(x)
    out = []
    for p in PARAM_SPEC:
        v = d[p.name]
        if p.name == "pitch":
            out.append(f"pitch = {v:.2f} midi ({midi_to_hz(v):.1f} Hz)")
        else:
            out.append(f"{p.name} = {v:.4g} {p.unit}")
    return "\n".join(out)


def param_error(found: torch.Tensor, truth: torch.Tensor) -> np.ndarray:
    """Absolute error per parameter in normalised units (0-1). Returns (N_PARAMS,)."""
    return (found.detach().reshape(-1) - truth.detach().reshape(-1)).abs().cpu().numpy()
