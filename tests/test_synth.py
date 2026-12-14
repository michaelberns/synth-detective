# The synth: ranges of the settings, the shape of the sound, pitch, envelope, gradient.
import math
import torch

from method import synth
from method.synth import render, to_real, PARAMS, N_PARAMS, SR, N
from method.search import estimate_pitch


def settings(**real):
    """Settings 0..1 for real values. What is not named sits in the middle of its range."""
    p = torch.full((1, N_PARAMS), 0.5)
    for i, (name, lo, hi, log, unit) in enumerate(PARAMS):
        if name in real:
            p[0, i] = math.log(real[name] / lo) / math.log(hi / lo) if log else (real[name] - lo) / (hi - lo)
    return p


def test_ten_settings_in_64_bit():
    assert N_PARAMS == 10
    assert torch.get_default_dtype() == torch.float64
    assert torch.get_num_threads() == 1


def test_ends_of_the_ranges():
    low, high = to_real(torch.zeros(1, N_PARAMS)), to_real(torch.ones(1, N_PARAMS))
    for name, lo, hi, log, unit in PARAMS:
        assert abs(low[name].item() - lo) < 1e-9 * hi
        assert abs(high[name].item() - hi) < 1e-9 * hi


def test_log_settings_are_log():
    mid = to_real(torch.full((1, N_PARAMS), 0.5))
    for name, lo, hi, log, unit in PARAMS:
        want = math.sqrt(lo * hi) if log else (lo + hi) / 2
        assert abs(mid[name].item() - want) < 1e-9 * hi


def test_shape_and_peak():
    p = synth.rand(4, N_PARAMS, generator=torch.Generator().manual_seed(1))
    x = render(p)
    assert x.shape == (4, N) and x.dtype == torch.float64
    assert torch.allclose(x.abs().max(dim=1).values, torch.full((4,), 0.9), atol=1e-6)


def test_same_settings_same_sound():
    p = synth.rand(2, N_PARAMS, generator=torch.Generator().manual_seed(2))
    assert torch.equal(render(p), render(p))
    # a sound does not depend on what else is in the batch
    assert torch.allclose(render(p)[1], render(p[1:])[0], atol=1e-12)


def test_pitch_is_the_pitch_setting():
    for hz in (110.0, 220.0, 440.0):
        x = render(settings(pitch=hz, wave_mix=0.0, fm_depth=0.0, cutoff=8000.0, sustain=1.0))
        cents = 1200 * math.log2(estimate_pitch(x) / hz)
        assert abs(cents) < 5, (hz, cents)


def test_note_ends_after_the_release():
    x = render(settings(release=0.01, sustain=1.0))
    end = int((synth.HOLD + 0.01) * SR) + 1
    assert x[0, end:].abs().max() < 1e-9
    assert x[0, int(0.5 * SR):int(0.6 * SR)].abs().max() > 0.1


def test_lower_cutoff_is_darker():
    bright = render(settings(pitch=220.0, cutoff=8000.0, fm_depth=0.0, wave_mix=0.0))
    dark = render(settings(pitch=220.0, cutoff=300.0, fm_depth=0.0, wave_mix=0.0))

    def share_above_2k(x):
        spec = torch.fft.rfft(x[0]).abs() ** 2
        return (spec[2000:].sum() / spec.sum()).item()      # one bin is 1 Hz for one second of sound

    assert share_above_2k(dark) < 0.1 * share_above_2k(bright)


def test_gradient_reaches_every_setting():
    p = torch.full((1, N_PARAMS), 0.4, requires_grad=True)
    target = render(torch.full((1, N_PARAMS), 0.6))
    ((render(p) - target) ** 2).mean().backward()
    assert torch.isfinite(p.grad).all()
    assert (p.grad.abs() > 0).all()
