# The similarity measures.
import math
import torch

from method import synth
from method.synth import render, N_PARAMS, SR, N
from method.losses import LOSSES, multiscale, multiscale_floor, match_level, rms, stft_mag, mel_filters, log_spectral_distance


def two_sounds():
    p = synth.rand(2, N_PARAMS, generator=torch.Generator().manual_seed(5))
    x = render(p)
    return x[:1], x[1:]


def test_the_five_measures():
    assert sorted(LOSSES) == ['logmel', 'mfcc', 'multiscale', 'multiscale_floor', 'waveform']


def test_zero_for_the_same_sound_and_more_for_another():
    x, y = two_sounds()
    for name, loss in LOSSES.items():
        assert loss(x, x).item() < 1e-5, name      # not exactly 0: the floor loss scales the match first
        assert loss(x, y).item() > 1e-3, name
        assert loss(torch.cat([x, y]), y).shape == (2,), name       # one number per sound of the batch


def test_a_full_scale_sine_has_magnitude_n_over_4():
    # the floor of the floor loss is counted from this level
    t = torch.arange(N) / SR
    sine = torch.sin(2 * math.pi * 1000 * t)[None, :]
    for n in (2048, 1024, 512, 256, 128, 64):
        peak = stft_mag(sine, n, n // 4)[0, :, 8].max().item()
        assert abs(peak / (n / 4) - 1) < 0.03, (n, peak)


def test_floor_loss_does_not_hear_loudness():
    x, y = two_sounds()
    assert abs(multiscale_floor(0.3 * x, y).item() - multiscale_floor(x, y).item()) < 1e-6
    # without the loudness step it does
    assert abs(multiscale_floor(0.3 * x, y, level=False).item() - multiscale_floor(x, y, level=False).item()) > 1e-3
    assert abs((rms(match_level(0.3 * x, y)) / rms(y)).item() - 1) < 1e-6


def test_floor_hides_what_is_far_below_hearing():
    x, y = two_sounds()
    noise = 1e-5 * synth.randn(1, N, generator=torch.Generator().manual_seed(6))      # 100 dB under full scale
    assert multiscale(x + noise, x).item() > 10 * multiscale_floor(x + noise, x).item()


def test_mel_filters():
    fb = mel_filters()
    assert fb.shape == (64, 513) and (fb >= 0).all() and (fb.sum(dim=1) > 0).all()


def test_log_spectral_distance():
    x, y = two_sounds()
    assert log_spectral_distance(x, x).item() < 1e-5
    assert log_spectral_distance(x, y).item() > 0.1
