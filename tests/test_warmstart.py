# The parameter estimation network of the warm start, and the cost of training it.
import os
import pytest
import torch

from method import synth
from method import warmstart
from method.synth import render, N_PARAMS
from method.warmstart import Estimator, features, training_seconds, cost_cells


def test_features_are_a_picture_of_64_by_32():
    x = render(synth.rand(2, N_PARAMS, generator=torch.Generator().manual_seed(31)))
    f = features(x)
    assert f.shape == (2, 1, 64, 32) and f.dtype == torch.float32
    # the sound is scaled to the same peak first, so a quiet sound looks like a loud one
    assert torch.allclose(features(0.1 * x), f, atol=1e-4)


def test_network_gives_valid_settings():
    torch.manual_seed(0)
    net = Estimator().float()
    out = net(features(render(synth.rand(3, N_PARAMS, generator=torch.Generator().manual_seed(32)))))
    assert out.shape == (3, N_PARAMS)
    assert (out > 0).all() and (out < 1).all()
    assert sum(w.numel() for w in net.parameters()) == 587338       # "about 590 000 weights"


def test_trained_network_if_it_is_there():
    if not os.path.exists(os.path.join(warmstart.OUT, 'estimator_settings.pt')):
        pytest.skip('no trained network, python -m method.warmstart trains it')
    true = synth.rand(16, N_PARAMS, generator=torch.Generator().manual_seed(33))
    with torch.no_grad():
        sounds = render(true)
    est = torch.stack([warmstart.estimate(sounds[i:i + 1]) for i in range(16)])
    assert (est >= 0.02).all() and (est <= 0.98).all()
    # far better than guessing, which is 0.33 off on average
    assert (est - true).abs().mean().item() < 0.15


def test_training_seconds():
    rounds = [{'seconds': 10.0 * (k + 1)} for k in range(6)]
    assert training_seconds(rounds) == (60.0, 0)
    # the computer slept for an hour inside the fourth round
    slept = [{'seconds': 10.0 * (k + 1) + (3600 if k >= 3 else 0)} for k in range(6)]
    seconds, n = training_seconds(slept)
    assert n == 1 and abs(seconds - 60.0) < 1e-9


def test_cost_cells():
    assert cost_cells(None) == ('-', '-')
    assert cost_cells({'renders': 62000, 'rendering': None, 'training': 1680.0, 'slept': 0}) == ('62000', '? + 28')
    assert cost_cells({'renders': 60000, 'rendering': 74.5, 'training': 15000.0, 'slept': 1}) == ('60000', '1 + 250 (slept)')
