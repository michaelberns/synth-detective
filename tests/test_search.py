# The searches: they keep to the number of renders, stay inside 0..1, and the
# same seed gives the same result. The warm start is tested with a stand in for
# the network, so no trained network is needed.
import pytest
import torch

from method import synth
from method import search
from method import search_warm
from method import warmstart
from method.synth import render, N_PARAMS
from method.losses import multiscale

BUDGET = 128


@pytest.fixture(scope='module')
def target():
    true = synth.rand(1, N_PARAMS, generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        return true[0], render(true)


def check(result, budget):
    best, history = result
    assert best.shape == (N_PARAMS,)
    assert (best >= 0).all() and (best <= 1).all()
    renders = [r for r, loss in history]
    losses = [loss for r, loss in history]
    assert renders == sorted(renders) and renders[-1] <= budget
    assert all(b <= a + 1e-12 for a, b in zip(losses, losses[1:])), 'the best loss so far can not get worse'
    with torch.no_grad():
        assert abs(multiscale(render(best[None, :]), TARGET).item() - losses[-1]) < 1e-9
    return best, losses[-1]


@pytest.mark.parametrize('name', ['run_ga', 'run_grad', 'run_grad_pitch', 'run_hybrid', 'run_cmaes',
                                  'run_cmaes_restarts', 'run_ga_cmaes'])
def test_cold_searches(name, target):
    global TARGET
    TARGET = target[1]
    check(getattr(search, name)(TARGET, multiscale, budget=BUDGET, seed=1), BUDGET)


def test_same_seed_same_result(target):
    a, ha = search.run_cmaes(target[1], multiscale, budget=64, seed=4)
    b, hb = search.run_cmaes(target[1], multiscale, budget=64, seed=4)
    c, hc = search.run_cmaes(target[1], multiscale, budget=64, seed=5)
    assert torch.equal(a, b) and ha == hb
    assert not torch.equal(a, c)


def test_on_step_can_stop_a_search(target):
    seen = []

    def on_step(renders, loss, params):
        seen.append(renders)
        return 'stop' if len(seen) == 3 else None

    search.run_cmaes(target[1], multiscale, budget=2000, seed=1, on_step=on_step)
    assert len(seen) == 3


def test_more_and_fixed_renders(target):
    best, history = search.more_renders(search.run_cmaes)(target[1], multiscale, budget=32, seed=1)
    assert history[-1][0] == 64            # 2.5 times 32 are 80 renders, which is room for two rounds of 32
    best, history = search.fixed_renders(search.run_cmaes, 64)(target[1], multiscale, budget=5000, seed=1)
    assert history[-1][0] == 64


@pytest.fixture
def estimate_near_the_truth(monkeypatch, target):
    """Stands in for the trained network: the true settings, a little off."""
    p0 = (target[0] + 0.03).clamp(0.02, 0.98)
    monkeypatch.setattr(warmstart, 'estimate', lambda audio, kind='settings', folder=None: p0.clone())
    return p0


def test_warm_start_begins_at_the_estimate(target, estimate_near_the_truth):
    global TARGET
    TARGET = target[1]
    p0 = estimate_near_the_truth
    with torch.no_grad():
        loss0 = multiscale(render(p0[None, :]), TARGET).item()
    for run in (search.run_warm_cmaes, search.run_warm_grad, search.run_warm_cmaes_restarts):
        best, history = run(TARGET, multiscale, budget=BUDGET, seed=1)
        assert history[0] == (1, loss0), 'the estimate counts as one render'
        best, loss = check((best, history), BUDGET)
        assert loss <= loss0, 'a warm start never gives back less than its estimate'
    best, history = search.run_estimate(TARGET, multiscale)
    assert torch.equal(best, p0) and history == [(1, loss0)]


def test_restarts_are_the_plain_search_until_it_converges(target, estimate_near_the_truth):
    # with few renders the first run has not converged, so no restart happens
    a, ha = search.run_warm_cmaes(target[1], multiscale, budget=BUDGET, seed=2)
    b, hb = search.run_warm_cmaes_restarts(target[1], multiscale, budget=BUDGET, seed=2)
    assert torch.equal(a, b)
    assert [loss for r, loss in ha] == [loss for r, loss in hb]


def test_restarts_start_again_after_convergence(monkeypatch):
    # a run that has converged is followed by a new one: first from the estimate with a small step,
    # then from random places. Tested on a stand in for the synth (the settings are the sound) with a
    # loss that is a plain bowl, so thousands of renders cost nothing and a run converges soon
    import cma
    truth = torch.full((N_PARAMS,), 0.3)
    monkeypatch.setattr(search_warm, 'render', lambda p: p)
    monkeypatch.setattr(warmstart, 'estimate', lambda audio, kind='settings', folder=None: truth + 0.05)
    starts = []
    real = cma.CMAEvolutionStrategy

    def spy(x0, sigma, options):
        starts.append((sigma, list(x0)))
        return real(x0, sigma, options)

    monkeypatch.setattr(cma, 'CMAEvolutionStrategy', spy)

    def bowl(x, target):
        return ((x - target) ** 2).sum(dim=1)

    best, history = search.run_warm_cmaes_restarts(truth[None, :], bowl, budget=20000, seed=1)
    assert history[-1][0] <= 20000
    assert history[-1][1] < 1e-4
    sigmas = [s for s, x0 in starts]
    assert len(starts) >= 3, 'the first run has to converge inside the budget'
    assert sigmas[:2] == [0.1, 0.02], 'first the estimate with step 0.1, then with step 0.02'
    assert all(s == 0.25 for s in sigmas[2:]), 'then random places with step 0.25'
    assert starts[0][1] == starts[1][1] == (truth + 0.05).tolist()
    assert starts[2][1] != starts[0][1]
