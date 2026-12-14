# A second synth: two operator FM, a copy of the Dexed set up of the SpiegeLib
# paper (Shier, Tzanetakis and McNally 2020). Their 25 target sounds come from
# it, and our own synth can not make them (it has no sine wave).
#
#   SYNTH=fm python -m experiments.compare_paper      every script then runs on this synth
#
# signal path:  sine (operator 2, the modulator)  ->  shifts the phase of a
#               second sine (operator 1, the carrier, always at midi note 48)
#
# Operator 2 has an envelope, so the tone colour changes over the second.
#
# What is copied, and from where. Dexed is open source (github.com/asb2m10/dexed).
# The files below are from version 0.9.4, the one of the time of the paper.
#
# - The operators: Source/EngineMkI.cpp. Dexed has three sound engines and
#   starts with "Mark I", which works like the chips of the DX7: the sine
#   comes from a table of its logarithm, the level is added to it, and a
#   second table turns the sum back. The phase has 12 bits and the result 12
#   bits, so the sound carries quiet extra tones, 72 dB and more under the
#   peak. mki_sin() below is that calculation, number for number.
# - The envelope: Source/msfa/env.cc. It moves in steps of 64 samples:
#     start     up to level 99 at rate 89, both fixed in the paper. One step
#     then      to level_2 at rate_2
#     then      to level_3 at rate_3, and stays there
#   Falling, the level drops by a fixed amount per step. Rising, it closes in
#   on the top. A level is a loudness in steps of 0.75 dB, a rate is a speed.
#   Inside a step the level moves in a straight line (EngineMkI::compute).
# - The frequencies: Source/msfa/dx7note.cc and the settings file of the paper
#   (dexed_simple_fm.json). The paper sets the pitch envelope to level 0, which
#   is 4 octaves down, and the carrier to 16 times the note, which brings it
#   back to midi note 48. The modulator is 0.5 to 31 times the lowered note, so
#   it runs at 4 to 506 Hz, often far slower than the carrier.
# - The way out: Source/PluginProcessor.cpp and PluginFx.cpp. 16 bit, then a
#   filter that takes out very low frequencies.
#
# In the paper 9 Dexed settings are free. Two of them (rate 4, level 4) act
# only after the key is let go, in the last 10 ms. The three for the frequency
# (coarse, fine, detune) give one number, the ratio. That leaves the 5
# settings below.
#
# Not copied:
# - Levels and rates are whole numbers in Dexed and any number here. Every
#   whole number can be reached, so every sound of theirs can be made.
# - A step of the envelope that has nowhere to go waits a while in Dexed
#   (level_2 at 98 or 99). Here it moves on at once.
# - What the modulator does after the key is let go.
# - Each of their files starts with what the filter still held from the sound
#   rendered before it. That can not be known.
#
# The tables can not be differentiated. The gradient method gets the slope of
# the same synth without the tables (plain sine, plain power of two), and the
# sound is always the one with the tables.

import math
import numpy as np
import torch

SR = 16000        # what render() gives back, like our first synth
N = 16000
SR_FM = 44100     # what the sound is made at, like Dexed. The tables and the folding at
                  # half the sample rate only give the same sound at the same rate
STEP = 64         # samples per step of the envelope
STEPS = 696       # length of their files: 696 steps, 1.01 s
KEY_UP = 688      # the step in which the key is let go in their files
CARRIER = 49765   # what the phase of the carrier moves per sample, in 1 / 2 ** 24 turns (midi note 48, 130.81 Hz)
F0 = CARRIER / 2 ** 24 * SR_FM

# name, lowest value, highest value, log scale?, unit
PARAMS = [
    ('ratio',   0.5 / 16, 31 * 1.99 / 16, True, 'x'),      # modulator frequency / carrier frequency
    ('level_2', 0.0, 99.0, False, ''),
    ('level_3', 0.0, 99.0, False, ''),
    ('rate_2',  0.0, 99.0, False, ''),
    ('rate_3',  0.0, 99.0, False, ''),
]
N_PARAMS = len(PARAMS)
TOP = 15.0        # level 99 in octaves, the unit of env.cc. The engine counts down from 16


# ---------------------------------------------------------------- the envelope (env.cc)

# levels 0..19 are in a table, from 20 on a level counts as 28 + level
LEVEL_LUT = torch.tensor([0, 5, 9, 13, 17, 20, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 42, 43, 45, 46, 48.0])


def octaves(level):
    """DX7 level 0..99 -> octaves (Env::scaleoutlevel and Env::advance, with output level 99)."""
    low = level.clamp(0, 20)
    i = low.floor().clamp(max=19).long()
    table = LEVEL_LUT[i] + (LEVEL_LUT[i + 1] - LEVEL_LUT[i]) * (low - i)
    scaled = torch.where(level >= 20, 28 + level, table)
    return (scaled / 8 - 0.75).clamp(1 / 16, TOP)


def per_step(rate):
    """DX7 rate 0..99 -> octaves the level moves per step (Env::advance)."""
    q = (rate * 41 / 64).clamp(0, 63)
    k = torch.floor(q / 4)
    return (4 + q - 4 * k) * 2 ** (k - 16)


def envelope(v):
    """The level of the modulator in octaves at the end of every step, shape (batch, STEPS + 1)."""
    targets = [octaves(v['level_2']), octaves(v['level_3'])]
    speeds = [per_step(v['rate_2']), per_step(v['rate_3'])]
    level = torch.full_like(targets[0], TOP)          # rate 89 takes it to the top in the first step
    stage = torch.zeros_like(level)                   # 0 = on the way to level_2, 1 = to level_3, 2 = there
    levels = [torch.zeros_like(level), level]         # it starts at 0
    for _ in range(STEPS - 1):
        target = torch.where(stage < 1, targets[0], targets[1])
        speed = torch.where(stage < 1, speeds[0], speeds[1])
        up = target > level
        # rising: at least 6.7 octaves, then a share of what is left up to 17 octaves
        risen = torch.maximum(level, torch.full_like(level, 1716 / 256))
        risen = risen + torch.floor(17 - risen) * speed
        moved = torch.where(up, torch.minimum(risen, target), torch.maximum(level - speed, target))
        moved = torch.where(stage < 2, moved, level)
        stage = stage + ((moved == target) & (stage < 2))
        level = moved
        levels.append(level)
    return torch.cat(levels, dim=1)


# ---------------------------------------------------------------- the operators (EngineMkI.cpp)

def _tables():
    i = np.arange(1024)
    # the C code keeps the sine and the power in 32 bit floats before it rounds
    sine = np.sin((0.5 + i) / 1024 * np.pi / 2).astype(np.float32).astype(np.float64)
    log_sine = np.floor(-1024 * np.log2(sine) + 0.5)
    power = ((np.power(2.0, i / 1024) - 1) * 4096).astype(np.float32).astype(np.float64)
    return torch.tensor(log_sine, dtype=torch.long), torch.tensor(np.floor(power + 0.5), dtype=torch.long)


LOG_SINE, POWER = _tables()
SILENT = 16384 - 100      # an operator weaker than this is switched off for the step (kLevelThresh)


def mki_sin(phase, gain):
    """One sample of an operator, as whole numbers. phase: 2 ** 24 is one turn.
    gain: 1024 per octave under the top of the engine. Returns -4095..4094."""
    phi = (phase >> 12) & 0xFFFF
    index = phi & 1023
    quarter = phi & 3072
    index = torch.where((quarter == 1024) | (quarter == 3072), index ^ 1023, index)      # the table holds a quarter turn
    total = LOG_SINE[index] + gain
    result = (4096 + POWER[(total & 1023) ^ 1023]) >> (total >> 10)
    return torch.where(quarter >= 2048, -result - 1, result)


def gains(levels):
    """Levels in octaves at the step ends, (..., STEPS + 1) -> the gain number of the engine for
    every sample, (..., STEPS * STEP), and which samples are in a step loud enough to be computed."""
    after = 16384 - torch.floor(levels[..., 1:] * 1024).long()        # ENV_MAX - (level >> 14)
    before = torch.cat([torch.full_like(after[..., :1], 16383), after[..., :-1]], dim=-1)
    slope = (after - before + 32) >> 6
    gain = before[..., None] + slope[..., None] * (torch.arange(STEP) + 1)
    on = ((before <= SILENT) | (after <= SILENT))[..., None].expand_as(gain)
    return gain.reshape(*levels.shape[:-1], -1), on.reshape(*levels.shape[:-1], -1)


def render_full(p):
    """The sound as Dexed makes it: 44.1 kHz, 1.01 s, peak about 1/8. Shape (batch, 44544)."""
    from method import synth
    v = synth.to_real(p)
    n = STEPS * STEP
    k = torch.arange(n)
    mod_levels = envelope(v)                                                  # (batch, STEPS + 1)
    # the carrier is at level 99 after one step. when the key is let go it drops 1.25 octaves per step
    car_levels = torch.cat([torch.zeros(1), (TOP - 1.25 * torch.clamp(torch.arange(STEPS) - KEY_UP + 1.0, min=0)).clamp(min=1 / 16)])

    # the sound, in whole numbers as in the engine
    mod_freq = torch.round(CARRIER * v['ratio']).long()                       # (batch, 1)
    gain, on = gains(mod_levels)
    modulator = torch.where(on, mki_sin(mod_freq * k, gain) << 13, torch.zeros_like(gain))
    gain, on = gains(car_levels)
    exact = torch.where(on, mki_sin(CARRIER * k + modulator, gain), torch.zeros_like(modulator)) / 32768

    # the same without the tables, only for the slope: plain sine, level in a straight line inside a step
    frac = (torch.arange(STEP) + 1.0) / STEP

    def smooth_gain(levels):
        a, b = levels[..., :-1, None], levels[..., 1:, None]
        return 2 ** ((a + (b - a) * frac).reshape(*levels.shape[:-1], n) - TOP)

    turns = 2 * smooth_gain(mod_levels) * torch.sin(2 * math.pi * F0 * v['ratio'] * k / SR_FM)
    smooth = smooth_gain(car_levels) * torch.sin(2 * math.pi * (F0 * k / SR_FM + turns)) / 8
    x = smooth + (exact - smooth).detach()

    # Dexed takes out very low frequencies at the end: y[n] = x[n] - x[n-1] + (1 - 126 / sample rate) y[n-1].
    # Done on the spectrum. The zeros at the end keep the start from leaking into the end.
    pad = n + 4096
    z = torch.exp(-2j * math.pi * torch.fft.rfftfreq(pad))
    return torch.fft.irfft(torch.fft.rfft(x, n=pad) * (1 - z) / (1 - (1 - 126 / SR_FM) * z), n=pad)[:, :n]


def render(p):
    """The same sound at 16 kHz, one second, same peak level for every sound. Shape (batch, N)."""
    x = render_full(p)[:, :SR_FM]
    X = torch.fft.rfft(x)[:, :N // 2 + 1]          # everything above 8 kHz is cut off
    x = torch.fft.irfft(X, n=N) * (N / SR_FM)
    peak = x.abs().max(dim=1, keepdim=True).values
    return 0.9 * x / (peak + 1e-8)
