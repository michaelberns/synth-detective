"""Similarity measures between audio clips.

Every measure has the same signature:

    loss(pred: Tensor(B, N), target: Tensor(N,) or (B, N)) -> Tensor(B,)

Each is zero for identical inputs, differentiable in `pred`, and can be used
both as a genetic-algorithm fitness and as a gradient-descent loss.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import SAMPLE_RATE

LOSS_NAMES = ["mss", "logmel", "mfcc", "wave_l2"]


def _bcast(pred, target):
    if pred.dim() == 1:
        pred = pred[None, :]
    if target.dim() == 1:
        target = target[None, :].expand_as(pred)
    return pred, target


# --------------------------------------------------------------- multi-scale spectral
_WINDOWS: dict = {}


def _stft_mag(x, n_fft):
    key = (n_fft, x.device, x.dtype)
    if key not in _WINDOWS:
        _WINDOWS[key] = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    s = torch.stft(x, n_fft=n_fft, hop_length=n_fft // 4, window=_WINDOWS[key], return_complex=True, center=True)
    return s.abs()


def mss_loss(pred, target, fft_sizes=(2048, 1024, 512, 256, 128, 64), alpha: float = 1.0):
    """Multi-scale spectral loss (Engel et al. 2020): L1 on linear + alpha * L1 on log magnitude."""
    pred, target = _bcast(pred, target)
    total = 0.0
    for n in fft_sizes:
        p, t = _stft_mag(pred, n), _stft_mag(target, n)
        lin = (p - t).abs().mean(dim=(-1, -2))
        log = (torch.log(p + 1e-5) - torch.log(t + 1e-5)).abs().mean(dim=(-1, -2))
        total = total + lin + alpha * log
    return total / len(fft_sizes)


# --------------------------------------------------------------- log mel / mfcc
_MEL: dict = {}


def _mel_fb(n_fft, n_mels, device, dtype=torch.float32):
    key = (n_fft, n_mels, device, dtype)
    if key not in _MEL:
        import librosa
        fb = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=n_fft, n_mels=n_mels, fmin=20.0, fmax=SAMPLE_RATE / 2)
        _MEL[key] = torch.tensor(fb, dtype=dtype, device=device)
    return _MEL[key]


def log_mel(x, n_fft=1024, n_mels=64):
    mag = _stft_mag(x, n_fft)  # (B, F, T)
    fb = _mel_fb(n_fft, n_mels, x.device, x.dtype)  # (M, F)
    mel = torch.einsum("mf,bft->bmt", fb, mag**2)
    return torch.log(mel + 1e-6)


def logmel_loss(pred, target):
    pred, target = _bcast(pred, target)
    return (log_mel(pred) - log_mel(target)).abs().mean(dim=(-1, -2))


_DCT: dict = {}


def _dct_matrix(n_mels, n_mfcc, device, dtype=torch.float32):
    key = (n_mels, n_mfcc, device, dtype)
    if key not in _DCT:
        n = torch.arange(n_mels, dtype=torch.float32)
        k = torch.arange(n_mfcc, dtype=torch.float32)
        m = torch.cos(np.pi / n_mels * (n[None, :] + 0.5) * k[:, None]) * np.sqrt(2.0 / n_mels)
        m[0] = m[0] / np.sqrt(2.0)
        _DCT[key] = m.to(device=device, dtype=dtype)
    return _DCT[key]


def mfcc(x, n_mfcc=20):
    lm = log_mel(x)  # (B, M, T)
    d = _dct_matrix(lm.shape[1], n_mfcc, x.device, x.dtype)
    return torch.einsum("km,bmt->bkt", d, lm)


def mfcc_loss(pred, target):
    pred, target = _bcast(pred, target)
    return ((mfcc(pred) - mfcc(target)) ** 2).mean(dim=(-1, -2)).sqrt()


# --------------------------------------------------------------- waveform
def wave_l2_loss(pred, target):
    pred, target = _bcast(pred, target)
    return ((pred - target) ** 2).mean(dim=-1).sqrt()


LOSSES = {"mss": mss_loss, "logmel": logmel_loss, "mfcc": mfcc_loss, "wave_l2": wave_l2_loss}


def get_loss(name: str):
    if callable(name):
        return name
    if name not in LOSSES:
        raise KeyError(f"unknown loss {name!r}, choose from {LOSS_NAMES}")
    return LOSSES[name]


def all_distances(pred, target) -> dict:
    """Evaluate every measure between one prediction and one target."""
    with torch.no_grad():
        return {n: float(fn(pred, target)[0]) for n, fn in LOSSES.items()}


class CombinedLoss:
    """Weighted sum of measures, each divided by a scale so weights are comparable."""

    def __init__(self, weights: dict, scales: dict | None = None):
        self.weights = weights
        self.scales = scales or {n: 1.0 for n in weights}

    def __call__(self, pred, target):
        total = 0.0
        for n, w in self.weights.items():
            total = total + w * LOSSES[n](pred, target) / self.scales[n]
        return total
