# Similarity measures. Each one takes x (batch, N) and the target y (1, N)
# and returns one number per batch entry. Lower = more similar.

import math
import torch
from method import synth      # sets 64 bit floats, has to come before the tensors below are made

SR = 16000


def stft_mag(x, n_fft, hop):
    win = torch.hann_window(n_fft)
    return torch.stft(x, n_fft, hop, window=win, return_complex=True).abs()


# multi scale spectral loss from DDSP (Engel et al. 2020):
# compare spectrograms at several window sizes, linear and log magnitude
def multiscale(x, y):
    total = 0
    for n in [2048, 1024, 512, 256, 128, 64]:
        X = stft_mag(x, n, n // 4)
        Y = stft_mag(y, n, n // 4)
        total = total + (X - Y).abs().mean(dim=(1, 2))
        total = total + (torch.log(X + 1e-5) - torch.log(Y + 1e-5)).abs().mean(dim=(1, 2))
    return total


def rms(x):
    return x.pow(2).mean(dim=1, keepdim=True).sqrt()


def match_level(x, y):
    """x scaled so that it is as loud (rms) as y."""
    return x * rms(y) / (rms(x) + 1e-8)


# The multi scale loss for recorded sounds. Two changes:
#
# 1. Loudness is not a setting of our synth, its output is always scaled to
#    the same peak. A recording with the same peak can be louder or quieter on
#    average. So the match is brought to the loudness of the target first.
# 2. The 1e-5 inside the log above is more than 120 dB below a full scale
#    tone. The log part therefore also compares what is far below hearing. In
#    a recording that is noise, and the search then tries to match the noise
#    and gets the note wrong. Here everything below floor_db counts as silence.
def multiscale_floor(x, y, floor_db=-60.0, level=True):
    if level:
        x = match_level(x, y)
    total = 0
    for n in [2048, 1024, 512, 256, 128, 64]:
        X = stft_mag(x, n, n // 4)
        Y = stft_mag(y, n, n // 4)
        floor = (n / 4) * 10 ** (floor_db / 20)      # a full scale sine has magnitude n/4 in this stft
        total = total + (X - Y).abs().mean(dim=(1, 2))
        total = total + (torch.log(X + floor) - torch.log(Y + floor)).abs().mean(dim=(1, 2))
    return total


def mel_filters(n_fft=1024, n_mels=64):
    def hz_to_mel(f):
        return 2595 * math.log10(1 + f / 700)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mels = torch.linspace(hz_to_mel(0), hz_to_mel(SR / 2), n_mels + 2)
    hz = mel_to_hz(mels)
    freqs = torch.linspace(0, SR / 2, n_fft // 2 + 1)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(n_mels):
        lo, mid, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0)
    return fb


MEL = mel_filters()


def log_mel(x):
    power = stft_mag(x, 1024, 256) ** 2          # (batch, bins, frames)
    return torch.log(MEL @ power + 1e-6)         # (batch, mels, frames)


def logmel(x, y):
    return (log_mel(x) - log_mel(y)).abs().mean(dim=(1, 2))


# DCT of the log mel spectrum, first 13 coefficients
n = torch.arange(64.0)
DCT = torch.stack([torch.cos(math.pi * k * (n + 0.5) / 64) for k in range(13)])


def mfcc(x, y):
    a = DCT @ log_mel(x)
    b = DCT @ log_mel(y)
    return (a - b).abs().mean(dim=(1, 2))


# sample by sample difference, only here as a baseline
def waveform(x, y):
    return ((x - y) ** 2).mean(dim=1)


# Log spectral distance in dB. Shier (2021) scores his matches with it. No
# search here is guided by it, so it is a check from outside: a match that is
# only good in the eyes of its own loss would stand out. Levels below floor_db
# count as silence, and the match is brought to the loudness of the target.
def log_spectral_distance(x, y, floor_db=-60.0):
    x = match_level(x, y)
    n = 1024
    X = stft_mag(x, n, n // 4)
    Y = stft_mag(y, n, n // 4)
    floor = (n / 4) * 10 ** (floor_db / 20)
    d = 20 * torch.log10((X + floor) / (Y + floor))
    return d.pow(2).mean(dim=1).sqrt().mean(dim=1)       # rms over frequency, then the mean over time


LOSSES = {'multiscale': multiscale, 'multiscale_floor': multiscale_floor, 'logmel': logmel, 'mfcc': mfcc,
          'waveform': waveform}
