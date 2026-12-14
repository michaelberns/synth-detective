# The measure and the searches of the SpiegeLib paper and of Shier's thesis, as rebuilt here.
import numpy as np
import pytest
import torch

from method import synth
from paper_methods import paper_search
from paper_methods.paper_search import mfcc, mfcc_13, mfcc_error, mel_filters, to_44k, spectral_summarized, fft_magnitude
from method.synth import render, N_PARAMS
from method.losses import multiscale


@pytest.fixture(scope='module')
def sounds():
    p = synth.rand(2, N_PARAMS, generator=torch.Generator().manual_seed(21))
    with torch.no_grad():
        x = render(p)
    return p, x, to_44k(x.numpy())


def test_resampling_to_44k(sounds):
    p, x, x44 = sounds
    assert x44.shape == (2, 44100)
    # the level stays about the same
    assert abs(np.sqrt((x44[0] ** 2).mean()) / x[0].pow(2).mean().sqrt().item() - 1) < 0.02


def test_features_have_the_shapes_of_the_paper(sounds):
    y = sounds[2][0]
    assert mfcc(y).shape == (20, 87)            # 20 MFCCs, hop 512
    assert mfcc_13(y).shape == (13, 44)         # the search feature: 13 MFCCs, hop 1024
    assert spectral_summarized(y).shape == (22,)
    assert fft_magnitude(y).shape == (22051,)
    fb = mel_filters(44100, 2048)
    assert fb.shape == (128, 1025) and (fb >= 0).all()


def test_mfcc_error(sounds):
    a, b = sounds[2]
    assert mfcc_error(a, a) == 0.0
    assert mfcc_error(a, b) > 0.1
    assert mfcc_error(a, b) == mfcc_error(b, a)
    # a smaller range leaves the quiet parts out, so the number changes
    assert mfcc_error(a, b, range_db=40.0) != mfcc_error(a, b)


def test_91_reference_points():
    tools = pytest.importorskip('deap.tools')
    assert len(tools.uniform_reference_points(3, 12)) == 91


def check(result, target, budget):
    best, history = result
    assert best.shape == (N_PARAMS,) and (best >= 0).all() and (best <= 1).all()
    assert history[-1][0] <= budget
    with torch.no_grad():
        assert abs(multiscale(render(best[None, :]), target).item() - history[-1][1]) < 1e-9


def test_their_two_searches(sounds):
    pytest.importorskip('deap')
    target = sounds[1][:1]
    # the genetic algorithm always has 300 candidates: here only its first population is rendered
    check(paper_search.run_their_ga(target, multiscale, budget=320, seed=1), target, 320)
    # NSGA-III with the numbers turned down, the way the searches of the thesis turn them down
    check(paper_search.run_their_nsga(target, multiscale, budget=200, seed=1, size=40, generations=3), target, 200)


def test_first_population_of_the_ws_nsga(sounds, monkeypatch):
    """The warm start of the thesis: the prediction, 49 mutated copies of it, 50 random candidates."""
    pytest.importorskip('deap')
    from paper_methods import paper_nets
    p, x, x44 = sounds
    guess = p[0].clamp(0.02, 0.98)
    monkeypatch.setattr(paper_nets, 'estimate', lambda y, name, folder=None: guess.clone())
    first = []
    real = paper_search.sound

    def spy(candidates):
        if not first:
            first.append(candidates.clone())
        return real(candidates)

    monkeypatch.setattr(paper_search, 'sound', spy)
    check(paper_search.run_thesis_ws_nsga(x[:1], multiscale, budget=200, seed=1), x[:1], 200)
    pop = first[0]
    assert pop.shape == (100, N_PARAMS)
    assert torch.allclose(pop[0], guess)
    # a copy is mutated in about one setting, so most of its settings are still those of the prediction
    same = (pop[:50] - guess).abs() < 1e-12
    assert same.double().mean() > 0.7
    assert ((pop[50:] - guess).abs() < 1e-12).double().mean() < 0.05


def test_cmaes_with_their_objective(sounds):
    target = sounds[1][:1]
    check(paper_search.run_cmaes_mfcc(target, multiscale, budget=96, seed=1), target, 96)
    best, history = paper_search.run_cmaes_two_stage(target, multiscale, budget=192, seed=1)
    check((best, history), target, 192)
