"""Shared helpers for the Streamlit demo.

Everything that draws audio here produces fixed-size output: wav bytes of a
fixed length, PNGs of a fixed pixel size with a fixed colour scale, and
parameter tables with a fixed number of rows. That is what keeps the live
comparison page from moving while a search runs.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from synth_detective import SAMPLE_RATE, N_SAMPLES  # noqa: E402
from synth_detective.synth import Synth  # noqa: E402
from synth_detective.params import PARAM_SPEC, PARAM_NAMES, params_to_dict, midi_to_hz  # noqa: E402
from synth_detective.data import load_library, load_synthetic, synthetic_truth  # noqa: E402

# Fixed picture geometry and colour scale. Every spectrogram PNG the app shows
# uses these, so target and candidate are directly comparable and a column's
# image never changes size between frames.
SPEC_PX = (480, 240)         # width, height in pixels
WAVE_PX = (480, 240)
N_MELS = 96
HOP = 128
N_FFT = 1024
FMIN, FMAX = 40.0, 8000.0
DB_LO, DB_HI = -50.0, 30.0    # fixed dB window (mel power, ref 1.0; output is peak normalised)
CMAP = "magma"

METHOD_LABELS = {
    "ga": "Genetic algorithm",
    "gd": "Adam, random starts",
    "hybrid": "Hybrid GA ➜ Adam",
    "hybrid_pitch": "Hybrid + pitch seed",
}


# ------------------------------------------------------------------ cached resources
FM_MODE_LABELS = {
    "legacy": "Legacy (index × harmonic)",
    "carrier": "Carrier (same index per harmonic)",
}


def fm_mode_selector() -> str:
    """Sidebar selector for the oscillator's FM mode, shared by every page. Returns 'legacy' or 'carrier'."""
    # Streamlit drops keyed widget state when switching pages, so the choice is mirrored in a plain key.
    st.session_state["fm_mode"] = st.session_state.setdefault("fm_mode_choice", "legacy")
    return st.sidebar.selectbox(
        "Oscillator FM mode", list(FM_MODE_LABELS), key="fm_mode", format_func=lambda m: FM_MODE_LABELS[m],
        on_change=lambda: st.session_state.__setitem__("fm_mode_choice", st.session_state["fm_mode"]),
        help="Legacy multiplies the FM index by the harmonic number, which makes the loss surface ridged. "
             "Carrier gives every harmonic the same index; pitch is found 2-3x more often "
             "(results/fm_mode_comparison.md). The synthetic library was rendered in legacy mode.")


@st.cache_resource
def get_synth(fm_mode: str = "legacy") -> Synth:
    return Synth(fm_mode=fm_mode)


@st.cache_resource
def get_preview_synth(fm_mode: str = "legacy") -> Synth:
    """A second synth used only to render previews, so the search thread and the UI never share one."""
    return Synth(fm_mode=fm_mode)


@st.cache_data
def get_library(version: int) -> pd.DataFrame:
    return load_library()


@st.cache_data
def get_synthetic_params() -> pd.DataFrame | None:
    try:
        return load_synthetic().set_index("name")
    except FileNotFoundError:
        return None


def ground_truth(name: str) -> torch.Tensor | None:
    """Normalised true parameters for a synthetic target, or None."""
    df = get_synthetic_params()
    if df is None or name not in df.index:
        return None
    return synthetic_truth(df.loc[name])


# ------------------------------------------------------------------ audio
def to_numpy(audio) -> np.ndarray:
    a = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
    return a.reshape(-1).astype(np.float32)


def wav_bytes(audio) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, to_numpy(audio), SAMPLE_RATE, format="WAV")
    return buf.getvalue()


@st.cache_data
def silence_wav() -> bytes:
    """A silent clip for audio players that are drawn before there is anything to play."""
    return wav_bytes(np.zeros(N_SAMPLES, dtype=np.float32))


def render_audio(synth: Synth, params: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return synth(params.reshape(1, -1))[0]


# ------------------------------------------------------------------ pictures
def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_resource
def _colormap():
    import matplotlib
    return matplotlib.colormaps[CMAP]


def spectrogram_png(audio) -> bytes:
    """Log-mel spectrogram as a PNG of fixed size and fixed dB window."""
    y = to_numpy(audio)
    M = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP,
                                       n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0)
    db = 10.0 * np.log10(M + 1e-10)
    unit = np.clip((db - DB_LO) / (DB_HI - DB_LO), 0.0, 1.0)
    rgba = _colormap()(unit[::-1], bytes=True)          # low frequencies at the bottom
    img = Image.fromarray(rgba[:, :, :3]).resize(SPEC_PX, Image.BILINEAR)
    return _png(img)


def waveform_png(audio) -> bytes:
    """Waveform drawn into a fixed-size PNG with a fixed +-1 amplitude range."""
    y = to_numpy(audio)
    w, h = WAVE_PX
    img = Image.new("RGB", (w, h), (20, 20, 28))
    draw = ImageDraw.Draw(img)
    mid = h / 2
    draw.line([(0, mid), (w, mid)], fill=(60, 60, 70))
    n = len(y)
    per = max(1, n // w)
    for x in range(w):
        seg = y[x * per:(x + 1) * per]
        if seg.size == 0:
            break
        lo, hi = float(seg.min()), float(seg.max())
        draw.line([(x, mid - hi * mid * 0.95), (x, mid - lo * mid * 0.95)], fill=(250, 170, 60))
    return _png(img)


@st.cache_data
def blank_png(kind: str = "spec", text: str = "waiting") -> bytes:
    """A dark placeholder picture with the same pixel size as the real one."""
    w, h = SPEC_PX if kind == "spec" else WAVE_PX
    img = Image.new("RGB", (w, h), (20, 20, 28))
    draw = ImageDraw.Draw(img)
    tw = draw.textlength(text)
    draw.text(((w - tw) / 2, h / 2 - 6), text, fill=(120, 120, 135))
    return _png(img)


# ------------------------------------------------------------------ tables
def param_table(params: torch.Tensor | None, uncertainty: dict | None = None) -> pd.DataFrame:
    """One row per parameter. With `params=None` the value column is blank (placeholder rows)."""
    real = params_to_dict(params) if params is not None else {}
    rows = []
    for p in PARAM_SPEC:
        if params is None:
            value = ""
        elif p.name == "pitch":
            value = f"{real['pitch']:.1f} midi ({midi_to_hz(real['pitch']):.0f} Hz)"
        else:
            value = f"{real[p.name]:.3g} {p.unit}"
        row = {"parameter": p.name, "value": value}
        if uncertainty is not None:
            row["std (0-1)"] = round(float(uncertainty.get(p.name, float("nan"))), 3)
        rows.append(row)
    return pd.DataFrame(rows)


# Pixel height of a parameter table that shows every row without a scrollbar.
PARAM_TABLE_HEIGHT = 35 * (len(PARAM_NAMES) + 1) + 3
