# The synthesizer. Everything is torch so the gradient method can go through it.
#
# All settings are numbers between 0 and 1. render() takes a batch of settings,
# shape (batch, N_PARAMS), and gives back audio, shape (batch, N).
#
# signal path:  oscillator (saw/square mix, with FM)  ->  lowpass filter  ->  ADSR envelope

import math
import os
import torch

# Everything is computed in 64 bit floats. With 32 bit floats the sum of 40
# harmonics and the fft carry rounding noise near -120 dB, and the log part of
# the multi scale loss compares down to that level. Losses under about 0.5
# were then partly rounding noise, and the same seed could end in another dip
# on another number of cpu threads. This line has to run before any tensor is
# made, so every file imports synth first.
torch.set_default_dtype(torch.float64)

# One cpu thread per process. With more threads PyTorch adds numbers up in
# another order, which changes a loss in the 12th digit. That is enough to send
# a search into another dip now and then (seen on a gradient search). With one
# thread the same seed gives the same result on any number of cpu cores. To use
# more cores, run several targets at once: every script takes -j N.
torch.set_num_threads(1)

SR = 16000
N = 16000        # one second
HOLD = 0.7       # the note is held for this long (s), then released
N_HARM = 40      # the oscillator is built from this many harmonics

# Hz. Also where estimate_pitch in search.py looks for the pitch of a sound, whichever synth is in use
PITCH_RANGE = (80.0, 640.0)

# name, lowest value, highest value, log scale?, unit
PARAMS = [
    ('pitch',     PITCH_RANGE[0], PITCH_RANGE[1], True, 'Hz'),
    ('wave_mix',  0.0,   1.0,    False, ''),     # 0 = saw, 1 = square
    ('fm_ratio',  0.5,   4.0,    False, ''),     # modulator frequency / pitch
    ('fm_depth',  0.0,   3.0,    False, 'rad'),
    ('cutoff',    100.0, 8000.0, True,  'Hz'),
    ('resonance', 0.5,   8.0,    False, 'Q'),
    ('attack',    0.002, 0.3,    True,  's'),
    ('decay',     0.01,  0.5,    True,  's'),
    ('sustain',   0.0,   1.0,    False, ''),
    ('release',   0.01,  0.3,    True,  's'),
]
N_PARAMS = len(PARAMS)


def rand(*size, generator):
    """Random numbers between 0 and 1. They are drawn as 32 bit floats and then
    widened, so a seed gives the same numbers (and the same targets) as before
    the change to 64 bit."""
    return torch.rand(*size, generator=generator, dtype=torch.float32).double()


def randn(*size, generator):
    """The same for normal distributed numbers."""
    return torch.randn(*size, generator=generator, dtype=torch.float32).double()


def to_real(p):
    """0..1 settings -> real values. Returns a dict, every entry has shape (batch, 1)."""
    out = {}
    for i, (name, lo, hi, log, unit) in enumerate(PARAMS):
        x = p[:, i:i + 1]
        if log:
            out[name] = lo * (hi / lo) ** x
        else:
            out[name] = lo + (hi - lo) * x
    return out


def render(p):
    v = to_real(p)
    t = torch.arange(N) / SR                      # (N,)
    f0 = v['pitch']                               # (batch, 1)

    # oscillator: sum of harmonics. saw has all harmonics at 1/k,
    # square has only the odd ones at 1/k. FM is the same phase wobble on every harmonic.
    k = torch.arange(1.0, N_HARM + 1)             # (K,)
    saw = 1 / k
    square = (k % 2) / k
    amps = (1 - v['wave_mix']) * saw + v['wave_mix'] * square     # (batch, K)
    amps = amps * (k * f0 < 0.45 * SR)            # drop harmonics above nyquist

    phase = 2 * math.pi * f0 * t                  # (batch, N)
    fm = v['fm_depth'] * torch.sin(phase * v['fm_ratio'])
    x = torch.zeros(p.shape[0], N)
    for i in range(N_HARM):                       # loop instead of one big tensor to save memory
        x = x + amps[:, i:i + 1] * torch.sin((i + 1) * phase + fm)

    # lowpass with resonance. the filter does not change over time, so we can
    # just multiply the spectrum with the filter curve (2 pole lowpass magnitude).
    X = torch.fft.rfft(x)
    f = torch.fft.rfftfreq(N, 1 / SR)
    r = f / v['cutoff']
    H = 1 / torch.sqrt((1 - r ** 2) ** 2 + (r / v['resonance']) ** 2)
    x = torch.fft.irfft(X * H, n=N)

    # ADSR made from clamps so it stays differentiable
    a, d, s, rel = v['attack'], v['decay'], v['sustain'], v['release']
    env = torch.clamp(t / a, 0, 1)
    env = env * (1 - (1 - s) * torch.clamp((t - a) / d, 0, 1))
    env = env * torch.clamp(1 - (t - HOLD) / rel, 0, 1)
    x = x * env

    # same peak level for every sound
    peak = x.abs().max(dim=1, keepdim=True).values
    return 0.9 * x / (peak + 1e-8)


# ---- which synth
#
# This file is our own synth. A second one, synth_fm.py, can take its place
# for a whole run:
#
#   SYNTH=fm python -m experiments.compare_paper
#
# Then the settings (PARAMS, N_PARAMS) and render() come from that file, and
# every search, the estimator and the scripts run on it as they are. Results
# and trained networks of the second synth carry its name in their file
# names, so the two never mix. The processes started by -j N get the same
# synth, they read the same SYNTH.
NAME = os.environ.get('SYNTH', 'own')
if NAME == 'fm':
    from method.synth_fm import PARAMS, N_PARAMS, render, render_full
elif NAME != 'own':
    raise ValueError('SYNTH=%s: there is no such synth. Leave it out for our own synth, or use SYNTH=fm' % NAME)
