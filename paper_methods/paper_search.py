# The two searches of the SpiegeLib paper (Shier, Tzanetakis and McNally 2020),
# rebuilt so they can run on our synths.
#
# Their library does not install next to ours (it pins old versions of scipy
# and numba and needs TensorFlow). So this file follows its source
# (spiegelib 0.0.4: estimator/basic_ga.py, estimator/nsga3.py, features/*.py)
# and their experiment (github.com/spiegelib/vst-fm-sound-match,
# sound_match_genetic.ipynb). Both searches sit on DEAP there and here, with
# the same operators and the same numbers:
#
#   genetic algorithm   population 300, 100 generations, tournament of 3, two
#                       point crossover (0.5), mutation (0.3) with DEAP's
#                       mutFlipBit at 0.05 per setting. One measure: the error
#                       of 13 MFCCs.
#   NSGA-III            population 300, 100 generations, simulated binary
#                       crossover (0.5, eta 30), polynomial mutation (0.5, eta
#                       20), reference points with 12 divisions. Three
#                       measures at once: the error of 13 MFCCs, of 22
#                       spectral numbers, and of the magnitude spectrum of the
#                       whole sound. At the end the candidate with the lowest
#                       MFCC error is taken.
#
# mutFlipBit is made for bits. On a setting between 0 and 1 it sets the
# setting to 0 (or to 1 if it was 0). That is what their code does, so it is
# kept.
#
# Their features come from librosa at 44.1 kHz. They are written out here in
# numpy (librosa is not needed) and were checked against librosa. Our own
# synth makes 16 kHz, so its sound is brought to 44.1 kHz for them. The score
# of the paper (mfcc_error) is here too.
#
#   pip install deap
#
# Both searches take the same arguments as ours in search.py. budget is in
# synth renders. Left out, they run their 100 generations, which is about
# 20000 renders for the genetic algorithm and 23000 for NSGA-III.

import math
import random
import numpy as np
import scipy.fft
import scipy.signal
import torch

from method import synth
from method.synth import render, N_PARAMS

SR = 44100      # their features are made for this rate


# ---------------------------------------------------------------- sound at 44.1 kHz

def to_44k(x, n=SR):
    """16 kHz -> 44.1 kHz, cut or padded to n samples. numpy, one sound or several in rows."""
    y = scipy.signal.resample_poly(np.asarray(x), 441, 160, axis=-1)[..., :n]
    return np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, n - y.shape[-1])])


def sound(p):
    """The sound of settings (batch, N_PARAMS) the way their features get it: 44.1 kHz, numpy."""
    with torch.no_grad():
        # the FM synth makes its sound at 44.1 kHz already, and at the level of Dexed
        return synth.render_full(p).numpy() if synth.NAME == 'fm' else to_44k(render(p).numpy())


# ---------------------------------------------------------------- their features (librosa, written out)

def frames(y, n_fft, hop):
    """Windowed frames of a sound, as columns: what librosa.stft cuts before its fft."""
    y = np.pad(np.asarray(y, dtype=np.float32), n_fft // 2, mode='reflect')
    win = scipy.signal.get_window('hann', n_fft, fftbins=True).astype(np.float32)
    n = 1 + (len(y) - n_fft) // hop
    return np.stack([y[i * hop:i * hop + n_fft] * win for i in range(n)], axis=1)


def hz_to_mel(f):
    f = np.asarray(f, dtype=float)
    mel = f / (200.0 / 3)
    log = f >= 1000.0
    mel[log] = 15.0 + np.log(f[log] / 1000.0) / (math.log(6.4) / 27.0)
    return mel


def mel_to_hz(m):
    m = np.asarray(m, dtype=float)
    f = m * (200.0 / 3)
    log = m >= 15.0
    f[log] = 1000.0 * np.exp((math.log(6.4) / 27.0) * (m[log] - 15.0))
    return f


def mel_filters(sr, n_fft, n_mels=128):
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    hz = mel_to_hz(np.linspace(hz_to_mel([0.0])[0], hz_to_mel([sr / 2])[0], n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        up = (freqs - hz[i]) / (hz[i + 1] - hz[i])
        down = (hz[i + 2] - freqs) / (hz[i + 2] - hz[i + 1])
        fb[i] = np.maximum(0, np.minimum(up, down)) * 2.0 / (hz[i + 2] - hz[i])
    return fb


_MEL = {}


def mfcc(y, sr=SR, n_fft=2048, hop=512, n_mfcc=20, range_db=80.0):
    """MFCCs per frame, the way librosa.feature.mfcc computes them with its default
    settings: 128 mel bands (Slaney), power in dB with 80 dB range, DCT."""
    if (sr, n_fft) not in _MEL:
        _MEL[(sr, n_fft)] = mel_filters(sr, n_fft)
    power = np.abs(np.fft.rfft(frames(y, n_fft, hop), axis=0)) ** 2
    db = 10 * np.log10(np.maximum(_MEL[(sr, n_fft)] @ power, 1e-10))
    db = np.maximum(db, db.max() - range_db)
    return scipy.fft.dct(db, type=2, norm='ortho', axis=0)[:n_mfcc]


def mfcc_error(target, match, range_db=80.0):
    """The score of the paper: mean absolute error between the 20 MFCCs of two sounds (44.1 kHz).
    range_db=60 is the same score with everything more than 60 dB under the loudest point left out."""
    return float(np.abs(mfcc(target, range_db=range_db) - mfcc(match, range_db=range_db)).mean())


def mfcc_13(y):
    """Their search feature: spgl.features.MFCC(num_mfccs=13, hop_size=1024)."""
    return mfcc(y, hop=1024, n_mfcc=13)


def spectral_summarized(y, sr=SR, n_fft=2048, hop=1024):
    """Their second search feature: spgl.features.SpectralSummarized(hop_size=1024). 22 numbers:
    mean and variance over time of centroid, bandwidth, flatness, rolloff and 7 bands of contrast."""
    S = np.abs(np.fft.rfft(frames(y, n_fft, hop), axis=0))               # magnitudes, (bins, frames)
    freq = np.linspace(0, sr / 2, n_fft // 2 + 1)
    total = S.sum(axis=0)
    share = S / np.where(total > np.finfo(S.dtype).tiny, total, 1.0)     # librosa leaves an empty frame as it is
    centroid = (freq[:, None] * share).sum(axis=0)
    bandwidth = np.sqrt((share * (freq[:, None] - centroid) ** 2).sum(axis=0))
    power = np.maximum(1e-10, S ** 2)
    flatness = np.exp(np.log(power).mean(axis=0)) / power.mean(axis=0)
    energy = np.cumsum(S, axis=0)
    rolloff = np.nanmin(np.where(energy < 0.85 * energy[-1], np.nan, 1) * freq[:, None], axis=0)
    # contrast: in 7 bands (0-200 Hz, then octaves) the loud end against the quiet end, in dB
    edges = np.concatenate([[0.0], 200.0 * 2.0 ** np.arange(7)])
    valley, peak = np.zeros((7, S.shape[1])), np.zeros((7, S.shape[1]))
    for k in range(7):
        band = (freq >= edges[k]) & (freq <= edges[k + 1])
        idx = np.flatnonzero(band)
        if k > 0:
            band[idx[0] - 1] = True
        if k == 6:
            band[idx[-1] + 1:] = True
        sub = S[band]
        if k < 6:
            sub = sub[:-1]
        n = int(max(np.rint(0.02 * band.sum()), 1))
        sub = np.sort(sub, axis=0)
        valley[k], peak[k] = sub[:n].mean(axis=0), sub[-n:].mean(axis=0)

    def db(x):
        d = 10 * np.log10(np.maximum(1e-10, x))
        return np.maximum(d, d.max() - 80.0)

    contrast = db(peak) - db(valley)
    out = []
    for row in [centroid, bandwidth, flatness, rolloff] + list(contrast):
        out += [row.mean(), row.var()]
    return np.array(out)


def fft_magnitude(y):
    """Their third search feature: spgl.features.FFT(output='magnitude'), the spectrum of the whole sound."""
    return np.abs(np.fft.fft(y)[:int(len(y) / 2 + 1)]).astype(np.float32)


def errors(features, sounds, target_features):
    """Mean absolute error of every sound to the target, one row per sound, one column per feature."""
    return [[float(np.abs(tf - f(y)).mean()) for f, tf in zip(features, target_features)] for y in sounds]


# ---------------------------------------------------------------- the two searches

def _run(target, loss_fn, features, setup, step, answer, budget, seed, on_step, target_full, start=None, spread=0.1,
         size=300, generations=100, thesis_start=False):
    """What both searches share: the population, the scoring in batches, the history in our loss.
    start: not in the paper. Settings for a warm start of the first population, see run_warm_nsga
    and run_thesis_ws_nsga. size and generations are 300 and 100 in the paper."""
    from deap import base, creator, tools
    random.seed(seed)
    # their features get the target at 44.1 kHz. for a target from Dexed that is the file itself
    t44 = np.asarray(target_full if target_full is not None else to_44k(target.numpy())[0], dtype=np.float32)
    target_features = [f(t44) for f in features]
    name = 'Paper%d' % len(features)
    if not hasattr(creator, name):
        creator.create(name + 'Fitness', base.Fitness, weights=(-1.0,) * len(features))
        creator.create(name, list, fitness=getattr(creator, name + 'Fitness'))
    toolbox = base.Toolbox()
    toolbox.register('individual', tools.initRepeat, getattr(creator, name), random.random, N_PARAMS)
    toolbox.register('population', tools.initRepeat, list, toolbox.individual)
    setup(toolbox, tools)

    renders = 0
    history = []

    def evaluate(population):
        """Renders and scores every candidate that has no score yet."""
        nonlocal renders
        todo = [ind for ind in population if not ind.fitness.valid]
        for a in range(0, len(todo), 100):
            part = todo[a:a + 100]
            ys = sound(torch.tensor(part, dtype=torch.float64).clamp(0, 1))[:, :len(t44)]
            for ind, e in zip(part, errors(features, ys, target_features)):
                ind.fitness.values = e
        renders += len(todo)

    def note(population):
        """Notes what the search would give back if it stopped now, and the loss of that in our measure."""
        p = torch.tensor(list(answer(population)), dtype=torch.float64).clamp(0, 1)
        with torch.no_grad():
            loss = loss_fn(render(p[None, :]), target).item()
        history.append((renders, loss))
        return p, (on_step(renders, loss, p) if on_step else None)

    pop = toolbox.population(n=size)
    if start is not None and thesis_start:
        # the warm start of Shier's thesis: the prediction itself, mutated copies of it for the rest
        # of the first half, and the second half stays random. the thesis does not say how the copies
        # are mutated. here it is one pass of the mutation of the search itself
        for k, ind in enumerate(pop[:size // 2]):
            ind[:] = start.tolist()
            if k:
                toolbox.mutate(ind)
    elif start is not None:
        # the first candidate is the start itself, the others are spread around it
        for k, ind in enumerate(pop):
            ind[:] = [min(1.0, max(0.0, x + (random.gauss(0, spread) if k else 0.0))) for x in start.tolist()]
    evaluate(pop)
    best, stop = note(pop)
    for gen in range(generations):
        # a generation renders about three quarters of a population new. with a budget the search stops before it is passed
        if stop == 'stop' or (budget is not None and renders + size > budget):
            break
        pop = step(toolbox, pop, evaluate)
        best, stop = note(pop)
    return best, history


def run_their_ga(target, loss_fn, budget=None, seed=0, on_step=None, target_full=None):
    """The genetic algorithm of the paper (spgl.estimator.BasicGA, which is DEAP's eaSimple)."""
    from deap import algorithms
    fame = []       # their answer is the best candidate ever seen (DEAP's hall of fame with one place)

    def setup(toolbox, tools):
        toolbox.register('mate', tools.cxTwoPoint)
        toolbox.register('mutate', tools.mutFlipBit, indpb=0.05)
        toolbox.register('select', tools.selTournament, tournsize=3)

    def step(toolbox, pop, evaluate):
        offspring = algorithms.varAnd(toolbox.select(pop, len(pop)), toolbox, 0.5, 0.3)
        evaluate(offspring)
        return offspring

    def answer(pop):
        top = min(pop, key=lambda ind: ind.fitness.values)
        if not fame or top.fitness.values < fame[0].fitness.values:
            fame[:] = [top]
        return fame[0]

    return _run(target, loss_fn, [mfcc_13], setup, step, answer, budget, seed, on_step, target_full)


def run_their_nsga(target, loss_fn, budget=None, seed=0, on_step=None, target_full=None, start=None, **more):
    """NSGA-III of the paper (spgl.estimator.NSGA3)."""
    from deap import algorithms

    def setup(toolbox, tools):
        toolbox.register('mate', tools.cxSimulatedBinaryBounded, low=0.0, up=1.0, eta=30.0)
        toolbox.register('mutate', tools.mutPolynomialBounded, low=0.0, up=1.0, eta=20.0, indpb=1.0 / N_PARAMS)
        toolbox.register('select', tools.selNSGA3, ref_points=tools.uniform_reference_points(3, 12))

    def step(toolbox, pop, evaluate):
        offspring = algorithms.varAnd(pop, toolbox, 0.5, 0.5)
        evaluate(offspring)
        return toolbox.select(pop + offspring, len(pop))

    def answer(pop):
        # their answer is the best of the population at the end: lowest MFCC error, then the other two
        return min(pop, key=lambda ind: ind.fitness.values)

    return _run(target, loss_fn, [mfcc_13, spectral_summarized, fft_magnitude], setup, step, answer,
                budget, seed, on_step, target_full, start, **more)


# ---------------------------------------------------------------- the searches of Shier's thesis
#
# J. Shier, "The synthesizer programming problem: improving the usability of sound synthesizers",
# M.Sc. thesis, University of Victoria, 2021, chapter 5. The same NSGA-III as in the paper, but
# short: 100 candidates and 25 generations, about 2000 renders. And the hybrid of the thesis, the
# warm start NSGA (WS-NSGA): a network predicts the settings, the first population is that
# prediction, 49 mutated copies of it and 50 random candidates, and the search runs 10 generations,
# about 850 renders. Its code is not public, so this follows the text of the thesis.

def run_thesis_nsga(target, loss_fn, budget=None, seed=0, on_step=None, target_full=None):
    """NSGA-III as it is run in the thesis: 100 candidates, 25 generations."""
    return run_their_nsga(target, loss_fn, budget, seed, on_step, target_full, size=100, generations=25)


def run_thesis_ws_nsga(target, loss_fn, budget=None, seed=0, on_step=None, target_full=None, net='bi_lstm'):
    """The warm start NSGA of the thesis: 100 candidates, half of them from the prediction of a network, 10 generations.
    net: 'bi_lstm' is the LSTM++ of the paper (paper_nets.py), the network the thesis uses. 'ours' is our estimator."""
    if net == 'ours':
        from method.warmstart import estimate
        start = estimate(target)
    else:
        from paper_methods.paper_nets import estimate
        start = estimate(np.asarray(target_full if target_full is not None else to_44k(target.numpy())[0],
                                    dtype=np.float32), net)
    return run_their_nsga(target, loss_fn, budget, seed, on_step, target_full, start=start, size=100, generations=10,
                          thesis_start=True)


# ---------------------------------------------------------------- combinations of our own
#
# Not in the paper. Their searches and ours differ in two things at once: the search itself and what
# it is told to make small (they: MFCC errors of the sound at 44.1 kHz, we: our multi scale loss).
# These mix the parts, to see which part matters.

def run_warm_nsga(target, loss_fn, budget=None, seed=0, on_step=None, target_full=None):
    """Their NSGA-III with a warm start: the first population lies around the estimate of our network
    (warmstart.py). The warm start for a genetic search is the proposal of Shier's thesis (2021)."""
    from method.warmstart import estimate
    return run_their_nsga(target, loss_fn, budget, seed, on_step, target_full, start=estimate(target))


def run_cmaes_mfcc(target, loss_fn, budget=2000, pop_size=32, sigma=0.25, seed=0, on_step=None, target_full=None,
                   start=None):
    """Our CMA-ES (run_cmaes in search.py, same settings) with the objective of their genetic algorithm:
    the error of 13 MFCCs. loss_fn is only used for the history, as in their searches above."""
    import cma
    t44 = np.asarray(target_full if target_full is not None else to_44k(target.numpy())[0], dtype=np.float32)
    target_features = [mfcc_13(t44)]
    es = cma.CMAEvolutionStrategy([0.5] * N_PARAMS if start is None else start.tolist(), sigma,
                                  {'bounds': [0, 1], 'popsize': pop_size, 'seed': seed + 1, 'verbose': -9})
    best_fit, best_p, best_loss = float('inf'), None, None
    history = []
    renders = 0
    while renders + pop_size <= budget:
        cand = es.ask()
        pop = torch.tensor(np.array(cand))
        fit = [e[0] for e in errors([mfcc_13], sound(pop)[:, :len(t44)], target_features)]
        es.tell(cand, fit)
        renders += pop_size
        if min(fit) < best_fit:
            best_fit, best_p = min(fit), pop[int(np.argmin(fit))].clone()
            with torch.no_grad():
                best_loss = loss_fn(render(best_p[None, :]), target).item()
        history.append((renders, best_loss))
        if on_step and on_step(renders, best_loss, best_p) == 'stop':
            break
    return best_p, history


def run_cmaes_two_stage(target, loss_fn, budget=2000, seed=0, on_step=None, target_full=None, start=None):
    """CMA-ES with their objective for the first half of the renders, then CMA-ES with our loss from
    where that ended (small step size, as in a warm start). The idea: the MFCC error is smooth and
    leads into the right region, our loss is sharp and finds the exact point there.
    Gives back the better of the two ends, judged by our loss."""
    from method.search import run_cmaes
    half = budget // 2
    first, h1 = run_cmaes_mfcc(target, loss_fn, half, sigma=0.25 if start is None else 0.1, seed=seed,
                               on_step=on_step, target_full=target_full, start=start)
    used = h1[-1][0]

    def shifted(renders, loss, params):
        if on_step:
            return on_step(used + renders, loss, params) if loss < h1[-1][1] else on_step(used + renders, h1[-1][1], first)

    second, h2 = run_cmaes(target, loss_fn, budget=budget - used, sigma=0.1, seed=seed, on_step=shifted,
                           start=first.clamp(0.02, 0.98))
    history = h1 + [(used + r, min(loss, h1[-1][1])) for r, loss in h2]
    return (second if h2[-1][1] < h1[-1][1] else first), history


def run_warm_cmaes_two_stage(target, loss_fn, budget=2000, seed=0, on_step=None, target_full=None):
    """The same from a warm start."""
    from method.warmstart import estimate
    return run_cmaes_two_stage(target, loss_fn, budget, seed, on_step, target_full, start=estimate(target))


def run_warm_cmaes_mfcc(target, loss_fn, budget=2000, seed=0, on_step=None, target_full=None):
    """The same from a warm start: begins at the estimate of our network with a small step size, like run_warm_cmaes."""
    from method.warmstart import estimate
    return run_cmaes_mfcc(target, loss_fn, budget, sigma=0.1, seed=seed, on_step=on_step, target_full=target_full,
                          start=estimate(target))
