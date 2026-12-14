# Gradient descent. The synth is written in torch, so the loss has a slope
# with respect to every setting. Adam follows that slope from several random
# starting points at once, and the best one counts.
#
# Also here: the pitch of a sound from its autocorrelation, and the gradient
# search that starts every run at that pitch (the fix we tried against the
# wrong pitch, it gave no gain).
#
# Like every search it gets the target audio, a similarity measure and a
# budget counted in synth renders, and returns the best settings it found
# plus the history [(renders so far, best loss so far), ...]. on_step is
# optional: it is called after every step with (renders, best loss, best
# settings), and if it returns 'stop' the search ends early.

import numpy as np
import torch
from method.synth import render, rand, N_PARAMS, PARAMS, PITCH_RANGE, SR


def run_grad(target, loss_fn, budget=2000, restarts=8, lr=0.05, seed=0, on_step=None, start=None):
    # start: optional (restarts, N_PARAMS) settings to begin from. random if not given.
    g = torch.Generator().manual_seed(seed)
    if start is None:
        start = rand(restarts, N_PARAMS, generator=g)
    restarts = start.shape[0]
    start = start.clamp(0.02, 0.98)
    # optimise z, settings = sigmoid(z), so they can never leave 0..1
    z = torch.log(start / (1 - start)).requires_grad_()
    opt = torch.optim.Adam([z], lr=lr)

    best_loss = float('inf')
    best_p = None
    history = []
    renders = 0
    for step in range(budget // restarts):
        p = torch.sigmoid(z)
        loss = loss_fn(render(p), target)        # one loss per restart
        renders += restarts

        i = loss.argmin().item()
        if loss[i].item() < best_loss:
            best_loss = loss[i].item()
            best_p = p[i].detach().clone()
        history.append((renders, best_loss))
        if on_step and on_step(renders, best_loss, best_p) == 'stop':
            break

        opt.zero_grad()
        loss.sum().backward()
        opt.step()

    return best_p, history


def estimate_pitch(target):
    """Pitch of the target in Hz from the autocorrelation, limited to the pitch range of the synth."""
    x = target.flatten().numpy()
    x = x[1600:1600 + 8192]                      # skip the first 100 ms (attack)
    spec = np.abs(np.fft.rfft(x, 2 * len(x))) ** 2
    # autocorrelation. padding the spectrum with zeros gives it at 8 points per
    # sample. with whole samples only, a bright sound whose period falls between
    # two samples loses its first peak and comes out an octave too low.
    fine = 8
    ac = np.fft.irfft(spec, fine * 2 * len(x))[:fine * len(x)]
    lo_hz, hi_hz = PITCH_RANGE
    lag_min, lag_max = int(fine * SR / hi_hz), int(fine * SR / lo_hz)
    part = ac[lag_min:lag_max + 1]
    # multiples of the period score just as high, so take the shortest lag that is close to the best
    lag = lag_min + int(np.where(part >= 0.9 * part.max())[0][0])
    # that point is on the way up to a peak, walk to the top of it
    while lag < lag_max and ac[lag + 1] > ac[lag]:
        lag += 1
    # the top lies between two points: fit a parabola through the three points around it
    a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c) if (b >= a and b >= c and a - 2 * b + c != 0) else 0.0
    return fine * SR / (lag + shift)


def run_grad_pitch(target, loss_fn, budget=2000, restarts=8, lr=0.05, seed=0, on_step=None):
    """Gradient method, but every restart begins at the estimated pitch of the target."""
    g = torch.Generator().manual_seed(seed)
    start = rand(restarts, N_PARAMS, generator=g)
    lo, hi = PARAMS[0][1], PARAMS[0][2]
    hz = min(max(estimate_pitch(target), lo), hi)
    start[:, 0] = np.log(hz / lo) / np.log(hi / lo)
    return run_grad(target, loss_fn, budget=budget, lr=lr, seed=seed, on_step=on_step, start=start)
