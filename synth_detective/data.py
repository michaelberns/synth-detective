"""Targets, datasets and the searchable sample library.

Three sources of targets live under `data/`:

    data/synthetic/   notes rendered by our own synth, with ground truth params
    data/nsynth/      a subset of NSynth notes (real instruments, no ground truth)
    data/clips/       short extracts from tracks, demo only

`build_library()` scans all of them into one index (CSV + in-memory DataFrame)
with name, source, family, estimated pitch, duration, RMS and free-text tags.
`search_library()` is what the Streamlit app and the scripts use to find
samples by text, family, source or pitch range.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from . import SAMPLE_RATE, N_SAMPLES
from .params import PARAM_NAMES, random_params, params_to_dict, hz_to_midi, midi_to_hz, PARAM_INDEX

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SYNTH_DIR = DATA_DIR / "synthetic"
NSYNTH_DIR = DATA_DIR / "nsynth"
CLIPS_DIR = DATA_DIR / "clips"
LIBRARY_CSV = DATA_DIR / "library.csv"

NSYNTH_FAMILIES = ["bass", "brass", "flute", "guitar", "keyboard", "mallet", "organ", "reed", "string", "synth_lead", "vocal"]
DEFAULT_FAMILIES = ["keyboard", "brass", "string", "synth_lead"]


# ------------------------------------------------------------------ audio io
def load_audio(path, sr: int = SAMPLE_RATE, n: int = N_SAMPLES, align: bool = False) -> torch.Tensor:
    """Load any wav as mono float, resample to `sr`, trim/pad to `n`, peak normalise."""
    import librosa
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    if align:
        from .align import onset_align
        y = onset_align(y, sr)
    if len(y) >= n:
        y = y[:n]
    else:
        y = np.pad(y, (0, n - len(y)))
    peak = np.max(np.abs(y)) + 1e-9
    return torch.tensor(y / peak, dtype=torch.float32)


def save_audio(path, audio: torch.Tensor | np.ndarray, sr: int = SAMPLE_RATE):
    a = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else audio
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), a, sr)


# ------------------------------------------------------------------ synthetic targets
def make_synthetic_targets(n: int = 1000, seed: int = 1234, out_dir: Path = SYNTH_DIR, synth=None) -> pd.DataFrame:
    """Render `n` random notes and save wavs plus a params.csv with the ground truth."""
    from .synth import Synth
    synth = synth or Synth()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = random_params(n, seed=seed)
    rows = []
    for i in range(0, n, 32):
        chunk = params[i:i + 32]
        audio = synth.render_batched(chunk)
        for j in range(chunk.shape[0]):
            idx = i + j
            name = f"synth_{idx:04d}"
            save_audio(out_dir / f"{name}.wav", audio[j])
            row = {"name": name, "file": f"{name}.wav"}
            row.update({f"norm_{k}": float(chunk[j, kk]) for kk, k in enumerate(PARAM_NAMES)})
            row.update({f"real_{k}": v for k, v in params_to_dict(chunk[j]).items()})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "params.csv", index=False)
    return df


def load_synthetic(out_dir: Path = SYNTH_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(out_dir) / "params.csv")


def synthetic_truth(row) -> torch.Tensor:
    return torch.tensor([float(row[f"norm_{k}"]) for k in PARAM_NAMES], dtype=torch.float32)


# ------------------------------------------------------------------ NSynth subset
def build_nsynth_subset(nsynth_root: Path, families=DEFAULT_FAMILIES, per_family: int = 200,
                        out_dir: Path = NSYNTH_DIR, seed: int = 0, pitch_range=(36, 84)) -> pd.DataFrame:
    """Copy a balanced subset of an extracted NSynth split (folder with examples.json + audio/).

    Download e.g. http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz
    and extract, then call this with the extracted folder.
    """
    nsynth_root = Path(nsynth_root)
    meta = json.loads((nsynth_root / "examples.json").read_text())
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fam in families:
        keys = [k for k, v in meta.items() if v["instrument_family_str"] == fam
                and pitch_range[0] <= v["pitch"] <= pitch_range[1] and v["instrument_source_str"] != "synthetic"]
        rng.shuffle(keys)
        for k in keys[:per_family]:
            v = meta[k]
            y = load_audio(nsynth_root / "audio" / f"{k}.wav")
            save_audio(out_dir / f"{k}.wav", y)
            rows.append({"name": k, "file": f"{k}.wav", "family": fam, "pitch_midi": v["pitch"],
                         "velocity": v["velocity"], "source": v["instrument_source_str"],
                         "qualities": " ".join(v.get("qualities_str", []))})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "meta.csv", index=False)
    return df


# ------------------------------------------------------------------ library index + search
def _estimate_pitch(y: np.ndarray, sr: int) -> float:
    import librosa
    try:
        f0, voiced, _ = librosa.pyin(y, fmin=50, fmax=2000, sr=sr, frame_length=2048)
        if voiced is not None and np.any(voiced):
            return float(np.nanmedian(f0[voiced]))
    except Exception:
        pass
    return float("nan")


def _brightness(y: np.ndarray, sr: int) -> float:
    import librosa
    c = librosa.feature.spectral_centroid(y=y, sr=sr)
    return float(np.mean(c))


def _auto_tags(pitch_hz: float, brightness: float, duration: float, rms: float) -> list[str]:
    tags = []
    if np.isfinite(pitch_hz):
        m = hz_to_midi(pitch_hz)
        tags.append("low" if m < 48 else "mid" if m < 72 else "high")
    else:
        tags.append("noisy")
    tags.append("bright" if brightness > 2000 else "dark" if brightness < 800 else "warm")
    tags.append("short" if duration < 0.5 else "long")
    tags.append("quiet" if rms < 0.05 else "loud")
    return tags


def _pitch_name(hz: float) -> str:
    if not np.isfinite(hz):
        return ""
    import librosa
    return librosa.hz_to_note(hz)


def build_library(data_dir: Path = DATA_DIR, with_features: bool = True) -> pd.DataFrame:
    """Scan data/synthetic, data/nsynth, data/clips into one searchable index. Writes data/library.csv."""
    data_dir = Path(data_dir)
    rows = []
    synth_meta = {}
    p = data_dir / "synthetic" / "params.csv"
    if p.exists():
        d = pd.read_csv(p)
        synth_meta = {r["name"]: r for _, r in d.iterrows()}
    nsynth_meta = {}
    p = data_dir / "nsynth" / "meta.csv"
    if p.exists():
        d = pd.read_csv(p)
        nsynth_meta = {r["name"]: r for _, r in d.iterrows()}

    for source in ["synthetic", "nsynth", "clips"]:
        folder = data_dir / source
        if not folder.exists():
            continue
        for wav in sorted(folder.glob("*.wav")):
            name = wav.stem
            info, sr = sf.info(str(wav)), None
            duration = info.duration
            row = {"name": name, "source": source, "path": str(wav.relative_to(data_dir.parent)),
                   "duration": round(duration, 3), "family": "", "pitch_hz": np.nan, "pitch_midi": np.nan,
                   "note": "", "brightness_hz": np.nan, "rms": np.nan, "tags": ""}
            if with_features:
                y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
                y = y.mean(axis=1)
                rms = float(np.sqrt(np.mean(y**2)))
                hz = _estimate_pitch(y, sr)
                br = _brightness(y, sr)
                row.update({"pitch_hz": round(hz, 2) if np.isfinite(hz) else np.nan,
                            "pitch_midi": round(hz_to_midi(hz), 2) if np.isfinite(hz) else np.nan,
                            "note": _pitch_name(hz), "brightness_hz": round(br, 1), "rms": round(rms, 4)})
                tags = _auto_tags(hz, br, duration, rms)
            else:
                tags = []
            if source == "synthetic":
                row["family"] = "synthetic"
                m = synth_meta.get(name)
                if m is not None:
                    true_midi = float(m["real_pitch"])
                    row["pitch_midi"] = round(true_midi, 2)
                    row["pitch_hz"] = round(midi_to_hz(true_midi), 2)
                    row["note"] = _pitch_name(row["pitch_hz"])
                    w = float(m["real_waveform"])
                    tags.append(["sine", "triangle", "saw", "square"][int(round(w))])
                    if float(m["real_fm_amount"]) > 1.5:
                        tags.append("fm")
                    if float(m["real_resonance"]) > 4:
                        tags.append("resonant")
                    if float(m["real_attack"]) < 0.01:
                        tags.append("plucky")
                    elif float(m["real_attack"]) > 0.2:
                        tags.append("pad")
            elif source == "nsynth":
                m = nsynth_meta.get(name)
                if m is not None:
                    row["family"] = m["family"]
                    row["pitch_midi"] = float(m["pitch_midi"])
                    row["pitch_hz"] = round(midi_to_hz(row["pitch_midi"]), 2)
                    row["note"] = _pitch_name(row["pitch_hz"])
                    tags += [m["family"], str(m.get("source", ""))] + str(m.get("qualities", "")).split()
                else:
                    row["family"] = name.split("_")[0]
                    tags.append(row["family"])
            else:
                row["family"] = "clip"
                tags.append("clip")
                tags += [t for t in name.replace("-", "_").split("_") if not t.isdigit()]
            row["tags"] = " ".join(dict.fromkeys(t for t in tags if t))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(LIBRARY_CSV if data_dir == DATA_DIR else data_dir / "library.csv", index=False)
    return df


def load_library(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    p = Path(data_dir) / "library.csv"
    if not p.exists():
        return build_library(data_dir)
    df = pd.read_csv(p)
    df["tags"] = df["tags"].fillna("")
    df["note"] = df["note"].fillna("")
    df["family"] = df["family"].fillna("")
    return df


def search_library(df: pd.DataFrame, query: str = "", source: str | list | None = None,
                   family: str | list | None = None, pitch_range: tuple | None = None,
                   tags: list | None = None, max_duration: float | None = None, limit: int | None = None) -> pd.DataFrame:
    """Filter the library.

    query        free text, every word must appear in name, family, note or tags
                 (case insensitive). A word like "C4" or "a#3" also matches the note.
                 A word like "440hz" matches within one semitone of that frequency.
    source       "synthetic" | "nsynth" | "clips" or a list
    family       instrument family or list
    pitch_range  (low_midi, high_midi)
    tags         every tag must be present
    """
    out = df
    if source:
        s = [source] if isinstance(source, str) else list(source)
        out = out[out["source"].isin(s)]
    if family:
        f = [family] if isinstance(family, str) else list(family)
        out = out[out["family"].isin(f)]
    if pitch_range is not None:
        lo, hi = pitch_range
        out = out[(out["pitch_midi"] >= lo) & (out["pitch_midi"] <= hi)]
    if max_duration is not None:
        out = out[out["duration"] <= max_duration]
    if tags:
        for t in tags:
            out = out[out["tags"].str.contains(rf"\b{t}\b", case=False, regex=True)]
    if query:
        hay = (out["name"].astype(str) + " " + out["family"].astype(str) + " " + out["note"].astype(str)
               + " " + out["tags"].astype(str) + " " + out["source"].astype(str)).str.lower()
        for word in query.lower().split():
            if word.endswith("hz"):
                try:
                    hz = float(word[:-2])
                    m = hz_to_midi(hz)
                    out = out[(out["pitch_midi"] - m).abs() <= 1.0]
                    hay = hay.loc[out.index]
                    continue
                except ValueError:
                    pass
            keep = hay.str.contains(word, regex=False)
            out, hay = out[keep], hay[keep]
    if limit:
        out = out.head(limit)
    return out.reset_index(drop=True)


def get_target(df_row, align: bool = False) -> torch.Tensor:
    """Load the audio for a library row as a (N,) tensor."""
    path = Path(df_row["path"])
    if not path.is_absolute():
        path = ROOT / path
    return load_audio(path, align=align)
