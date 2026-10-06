import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synth_detective import N_SAMPLES, N_PARAMS  # noqa: E402
from synth_detective.synth import Synth  # noqa: E402
from synth_detective.params import denormalize, normalize, random_params, PARAM_INDEX  # noqa: E402
from synth_detective.losses import LOSSES  # noqa: E402
from synth_detective.genetic import genetic_search, GAConfig  # noqa: E402
from synth_detective.gradient import gradient_search  # noqa: E402
from synth_detective.pipeline import run_method  # noqa: E402
from synth_detective.data import search_library  # noqa: E402
from synth_detective.align import onset_align  # noqa: E402

synth = Synth()


def test_param_roundtrip():
    x = random_params(16, seed=1)
    assert torch.allclose(normalize(denormalize(x)), x, atol=1e-5)


def test_synth_shape_and_finite():
    a = synth(random_params(4, seed=2))
    assert a.shape == (4, N_SAMPLES)
    assert torch.isfinite(a).all()
    assert torch.allclose(a.abs().amax(dim=-1), torch.ones(4), atol=1e-4)


def test_synth_gradients_flow_to_every_param():
    p = random_params(1, seed=3).requires_grad_(True)
    a = synth(p)
    target = synth(random_params(1, seed=4))
    LOSSES["mss"](a, target[0]).sum().backward()
    assert torch.isfinite(p.grad).all()
    assert (p.grad.abs() > 0).sum() >= N_PARAMS - 1  # sustain may have tiny gradient


def test_pitch_is_right():
    p = torch.full((1, N_PARAMS), 0.5)
    p[0, PARAM_INDEX["pitch"]] = 0.5  # midi 60 -> 261.6 Hz
    p[0, PARAM_INDEX["fm_amount"]] = 0.0
    p[0, PARAM_INDEX["waveform"]] = 0.0  # sine
    p[0, PARAM_INDEX["cutoff"]] = 1.0
    a = synth(p)[0].numpy()
    spec = np.abs(np.fft.rfft(a * np.hanning(len(a))))
    f = np.fft.rfftfreq(len(a), 1 / 16000)[np.argmax(spec)]
    assert abs(f - 261.6) < 3


@pytest.mark.parametrize("name", list(LOSSES))
def test_loss_zero_for_identical_and_monotonic(name):
    fn = LOSSES[name]
    t = synth(random_params(1, seed=5))[0]
    assert float(fn(t[None], t)[0]) < 1e-4
    # monotonic in added noise level
    rng = np.random.default_rng(0)
    noise = torch.tensor(rng.normal(size=N_SAMPLES), dtype=torch.float32)
    vals = [float(fn((t + s * noise)[None], t)[0]) for s in [0.01, 0.05, 0.2, 0.5]]
    assert all(a < b for a, b in zip(vals, vals[1:]))


@pytest.mark.parametrize("name", list(LOSSES))
def test_loss_gradient_matches_finite_difference(name):
    fn = LOSSES[name]
    base = random_params(1, seed=6)[0]
    target = synth(base)[0]
    p0 = base.clone(); p0[PARAM_INDEX["cutoff"]] = (p0[PARAM_INDEX["cutoff"]] - 0.1).clamp(0.05, 0.95)
    p = p0.clone().requires_grad_(True)
    fn(synth(p), target)[0].backward()
    i = PARAM_INDEX["cutoff"]
    eps = 1e-3
    pp, pm = p0.clone(), p0.clone(); pp[i] += eps; pm[i] -= eps
    fd = (float(fn(synth(pp), target)[0]) - float(fn(synth(pm), target)[0])) / (2 * eps)
    an = float(p.grad[i])
    assert np.sign(fd) == np.sign(an)
    assert abs(fd - an) <= 0.2 * max(abs(fd), abs(an), 1e-3) + 1e-3


def test_ga_improves():
    target = synth(random_params(1, seed=7))[0]
    r = genetic_search(synth, target, "mss", GAConfig(population=16, generations=6), seed=0)
    assert r.history[-1] <= r.history[0]
    assert r.renders == 16 + 5 * (16 - 4)


def test_gd_refines_near_solution():
    truth = random_params(1, seed=8)[0]
    target = synth(truth)[0]
    start = (truth + 0.03 * torch.randn(N_PARAMS)).clamp(0.01, 0.99)
    l0 = float(LOSSES["mss"](synth(start), target)[0])
    r = gradient_search(synth, target, "mss", starts=start[None], steps=40, lr=0.02)
    assert r.best_loss < l0


def test_hybrid_respects_budget():
    target = synth(random_params(1, seed=9))[0]
    r = run_method("hybrid", synth, target, "mss", budget=300, seed=0)
    assert r.renders <= 300
    assert r.method == "hybrid"


def test_search_library():
    import pandas as pd
    df = pd.DataFrame({"name": ["synth_0001", "brass_a", "x"], "source": ["synthetic", "nsynth", "clips"],
                       "family": ["synthetic", "brass", "clip"], "note": ["C4", "A3", ""],
                       "pitch_midi": [60.0, 57.0, np.nan], "duration": [1, 1, 2], "tags": ["saw bright", "brass warm", "clip"]})
    assert len(search_library(df, "saw")) == 1
    assert search_library(df, "brass a3").iloc[0]["name"] == "brass_a"
    assert len(search_library(df, "262hz")) == 1
    assert len(search_library(df, source="nsynth")) == 1
    assert len(search_library(df, pitch_range=(55, 58))) == 1
    assert len(search_library(df, tags=["bright"])) == 1


def test_onset_align():
    y = np.zeros(32000, dtype=np.float32)
    y[8000:] = np.sin(np.arange(24000) * 0.1).astype(np.float32)
    out = onset_align(y, 16000)
    assert out.shape == (16000,)
    assert np.abs(out[:50]).max() < 0.5  # starts just before the onset
    assert np.abs(out[200:1000]).max() > 0.5


def test_fm_mode_carrier():
    """Carrier FM mode renders, matches legacy when fm_amount is 0, and differs otherwise."""
    from synth_detective.params import PARAM_INDEX
    s_car = Synth(fm_mode="carrier")
    p = random_params(4, seed=7)
    p[:, PARAM_INDEX["fm_amount"]] = 0.0
    a, b = synth(p), s_car(p)
    assert a.shape == b.shape == (4, N_SAMPLES)
    assert torch.isfinite(b).all()
    assert torch.allclose(a, b, atol=1e-4)
    p[:, PARAM_INDEX["fm_amount"]] = 0.5
    assert not torch.allclose(synth(p), s_car(p), atol=1e-2)
    with pytest.raises(ValueError):
        Synth(fm_mode="nope")
