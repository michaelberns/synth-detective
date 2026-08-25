"""Differentiable subtractive synthesizer with FM, implemented in PyTorch.

Signal path
-----------
    band-limited additive oscillator (waveform crossfade, phase-modulated by an
    FM modulator)  ->  resonant low-pass filter (applied as a frequency-domain
    magnitude response)  ->  ADSR amplitude envelope  ->  peak normalisation

Design choices that keep the gradients usable
--------------------------------------------
* Each waveform is a sum of band-limited sinusoids with the harmonic amplitudes
  of sine / triangle / saw / square. The waveform parameter crossfades between
  neighbouring harmonic-amplitude tables, so there is no discrete switch and no
  discontinuity in the time domain (Yang et al. 2023 problem avoided).
* Harmonics above Nyquist are faded out with a smooth sigmoid, so the pitch
  gradient does not jump when a harmonic crosses Nyquist.
* The filter is a 2nd order resonant low-pass magnitude response multiplied
  onto the FFT of the oscillator. This is static over the note, exact in
  frequency, fully differentiable and fast for batched rendering.
* All parameters enter as a normalised (B, N_PARAMS) tensor in [0,1].
"""
from __future__ import annotations

import math

import torch

from . import SAMPLE_RATE, N_SAMPLES
from .params import denormalize, PARAM_INDEX, midi_to_hz

GATE_TIME = 0.75  # seconds the key is held before release


def _harmonic_tables(n_harm: int) -> torch.Tensor:
    """Harmonic amplitude tables, shape (4, n_harm): sine, triangle, saw, square."""
    k = torch.arange(1, n_harm + 1, dtype=torch.float32)
    sine = torch.zeros(n_harm)
    sine[0] = 1.0
    odd = (k % 2 == 1).float()
    # triangle: odd harmonics, 1/k^2, alternating sign
    tri = odd * (1.0 / k**2) * torch.where(((k - 1) // 2) % 2 == 0, 1.0, -1.0)
    saw = 1.0 / k
    square = odd * (1.0 / k)
    tables = torch.stack([sine, tri, saw, square])
    # normalise each table to unit RMS so the crossfade does not change loudness much
    tables = tables / tables.pow(2).sum(dim=1, keepdim=True).sqrt()
    return tables


class Synth(torch.nn.Module):
    """Batched, differentiable synth. Call with normalised params (B, N_PARAMS)."""

    FM_MODES = ("legacy", "carrier")

    def __init__(self, sample_rate: int = SAMPLE_RATE, n_samples: int = N_SAMPLES, n_harmonics: int = 48,
                 fm_mode: str = "legacy"):
        """fm_mode selects how the FM modulator reaches the harmonics.

        "legacy"  : harmonic k is sin(k * (2*pi*f0*t + I*sin(2*pi*f0*r*t))), so the
                    effective modulation index of harmonic k is k*I (up to 48*I).
                    High harmonics turn into dense inharmonic sideband clouds.
        "carrier" : harmonic k is sin(k*2*pi*f0*t + I*sin(2*pi*f0*r*t)), i.e. a bank
                    of parallel FM operators at the harmonic frequencies, all with
                    the same modulation index I. Every harmonic keeps the same
                    sideband spacing and the same Bessel envelope, so the spectrum
                    stays a comb around f0 and parameters stay identifiable.
        """
        super().__init__()
        if fm_mode not in self.FM_MODES:
            raise ValueError(f"fm_mode must be one of {self.FM_MODES}, got {fm_mode!r}")
        self.fm_mode = fm_mode
        self.sr = sample_rate
        self.n = n_samples
        self.n_harm = n_harmonics
        t = torch.arange(n_samples, dtype=torch.float32) / sample_rate
        self.register_buffer("t", t)
        self.register_buffer("k", torch.arange(1, n_harmonics + 1, dtype=torch.float32))
        self.register_buffer("tables", _harmonic_tables(n_harmonics))
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
        self.register_buffer("freqs", freqs)

    # ------------------------------------------------------------------ pieces
    def oscillator(self, f0, wave, fm_ratio, fm_amount):
        """f0 (B,) Hz, wave (B,) in [0,3], fm_ratio (B,), fm_amount (B,). Returns (B, N)."""
        B = f0.shape[0]
        t = self.t  # (N,)
        # phase of the carrier and the FM modulator term
        mod = torch.sin(2 * math.pi * (f0 * fm_ratio)[:, None] * t[None, :])  # (B,N)
        carrier = 2 * math.pi * f0[:, None] * t[None, :]  # (B,N)
        fm = fm_amount[:, None] * mod  # (B,N)
        # waveform crossfade over the 4 harmonic tables
        wave = wave.clamp(0, 3)
        idx = torch.floor(wave).clamp(max=2)  # 0,1,2
        frac = wave - idx
        lo = self.tables[idx.long()]  # (B,K)
        hi = self.tables[(idx + 1).long()]
        amps = lo * (1 - frac)[:, None] + hi * frac[:, None]  # (B,K)
        # smooth band-limiting: fade harmonics whose frequency approaches Nyquist
        hf = f0[:, None] * self.k[None, :]  # (B,K)
        nyq = 0.5 * self.sr
        bl = torch.sigmoid((nyq * 0.95 - hf) / (nyq * 0.02))
        amps = amps * bl
        k = self.k[None, :, None]
        if self.fm_mode == "legacy":
            # harmonic k: sin(k * (carrier + fm)) -> modulation index k * fm_amount
            ph = k * (carrier + fm)[:, None, :]
        else:
            # harmonic k: sin(k * carrier + fm) -> modulation index fm_amount for every harmonic
            ph = k * carrier[:, None, :] + fm[:, None, :]
        out = torch.einsum("bk,bkn->bn", amps, torch.sin(ph))
        return out

    def filter_response(self, cutoff, q):
        """Magnitude response of a 2nd-order resonant low-pass. cutoff, q (B,). Returns (B, F)."""
        w = self.freqs[None, :] / cutoff[:, None]  # normalised frequency
        # |H| = 1 / sqrt((1 - w^2)^2 + (w/Q)^2)
        mag = 1.0 / torch.sqrt((1 - w**2) ** 2 + (w / q[:, None]) ** 2 + 1e-8)
        return mag

    def envelope(self, attack, decay, sustain, release):
        """ADSR envelope with gate at GATE_TIME. Each arg (B,). Returns (B, N)."""
        t = self.t[None, :]
        a, d, s, r = attack[:, None], decay[:, None], sustain[:, None], release[:, None]
        att = (t / a).clamp(max=1.0)
        dec = 1.0 - (1.0 - s) * ((t - a) / d).clamp(0.0, 1.0)
        held = att * torch.where(t < a, torch.ones_like(dec), dec)
        # release: exponential decay from the level at gate time
        gate = GATE_TIME
        tg = torch.tensor(gate, device=t.device)
        level_at_gate = (tg / a).clamp(max=1.0) * torch.where(tg < a, torch.ones_like(dec), 1.0 - (1.0 - s) * ((tg - a) / d).clamp(0.0, 1.0))
        rel = level_at_gate * torch.exp(-(t - gate).clamp(min=0.0) / r)
        env = torch.where(t < gate, held, rel)
        return env

    # ------------------------------------------------------------------ render
    def forward(self, params: torch.Tensor, normalize_peak: bool = True) -> torch.Tensor:
        """params: normalised (B, N_PARAMS) or (N_PARAMS,). Returns audio (B, N)."""
        if params.dim() == 1:
            params = params[None, :]
        real = denormalize(params)
        P = PARAM_INDEX
        f0 = midi_to_hz(real[:, P["pitch"]])
        osc = self.oscillator(f0, real[:, P["waveform"]], real[:, P["fm_ratio"]], real[:, P["fm_amount"]])
        spec = torch.fft.rfft(osc, dim=-1)
        spec = spec * self.filter_response(real[:, P["cutoff"]], real[:, P["resonance"]])
        filtered = torch.fft.irfft(spec, n=self.n, dim=-1)
        env = self.envelope(real[:, P["attack"]], real[:, P["decay"]], real[:, P["sustain"]], real[:, P["release"]])
        audio = filtered * env
        if normalize_peak:
            peak = audio.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
            audio = audio / peak
        return audio

    @torch.no_grad()
    def render_batched(self, params: torch.Tensor, chunk: int = 32) -> torch.Tensor:
        """Render a large population in chunks to limit memory."""
        outs = [self.forward(params[i:i + chunk]) for i in range(0, params.shape[0], chunk)]
        return torch.cat(outs, dim=0)
