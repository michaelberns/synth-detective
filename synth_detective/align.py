"""Onset alignment, trimming and normalisation for real recordings."""
from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE, N_SAMPLES


def onset_align(y: np.ndarray, sr: int = SAMPLE_RATE, pre_ms: float = 5.0, n: int = N_SAMPLES,
                threshold_db: float = -40.0) -> np.ndarray:
    """Cut the clip so it starts `pre_ms` before the first onset and lasts `n` samples.

    First tries librosa's onset detector, falls back to the first sample above
    `threshold_db` relative to peak. Pads with zeros if the clip is too short.
    """
    import librosa
    y = np.asarray(y, dtype=np.float32)
    start = None
    try:
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="samples", backtrack=True)
        if len(onsets):
            start = int(onsets[0])
    except Exception:
        start = None
    if start is None:
        peak = np.max(np.abs(y)) + 1e-9
        above = np.where(20 * np.log10(np.abs(y) / peak + 1e-12) > threshold_db)[0]
        start = int(above[0]) if len(above) else 0
    start = max(0, start - int(pre_ms * sr / 1000))
    seg = y[start:start + n]
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)))
    # short fade in/out to avoid clicks at the edges
    fade = int(0.002 * sr)
    seg[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    seg[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    peak = np.max(np.abs(seg)) + 1e-9
    return seg / peak


def add_noise(y: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Add white noise at a given SNR (for robustness tests)."""
    rng = np.random.default_rng(seed)
    p_sig = np.mean(y**2)
    p_noise = p_sig / (10 ** (snr_db / 10))
    out = y + rng.normal(0, np.sqrt(p_noise), size=y.shape).astype(np.float32)
    return out / (np.max(np.abs(out)) + 1e-9)


def pitch_shift(y: np.ndarray, semitones: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    import librosa
    out = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)
    return out / (np.max(np.abs(out)) + 1e-9)
