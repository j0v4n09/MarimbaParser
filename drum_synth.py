"""
Physically-motivated drumline hits for training the onset classifier.

No free labelled marching-snare / bass / tenor set is available (Iowa MIS
has cymbals and hand percussion, not a battery).  These generators match
the spectral signatures `extract_onset_features` actually sees:

  bass  — sub-60 Hz membrane + a short beater click, almost no air
  snare — noisy high-passed burst + a 180–250 Hz shell
  quads — pitched mid drums (150–420 Hz) with a few harmonics
  marimba — either a real sample or a decaying harmonic bar
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from utils import SR


def _env(n: int, decay: float) -> np.ndarray:
    return np.exp(-np.arange(n) / max(1.0, decay)).astype(np.float32)


def _lp(x: np.ndarray, fc: float, sr: int = SR) -> np.ndarray:
    a = np.exp(-2 * np.pi * fc / sr)
    return lfilter([1 - a], [1, -a], x).astype(np.float32)


def _hp(x: np.ndarray, fc: float, sr: int = SR) -> np.ndarray:
    a = np.exp(-2 * np.pi * fc / sr)
    return lfilter([(1 + a) / 2, -(1 + a) / 2], [1, -a], x).astype(np.float32)


def _click(rng, sr: int, ms: float = 4.0) -> np.ndarray:
    n = max(8, int(ms * 1e-3 * sr))
    return (rng.standard_normal(n).astype(np.float32)
            * np.linspace(1.0, 0.0, n, dtype=np.float32))


def _norm(x: np.ndarray) -> np.ndarray:
    return (x / (np.max(np.abs(x)) + 1e-9)).astype(np.float32)


def synth_bass(rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    f0 = float(rng.uniform(38, 78))
    dur = float(rng.uniform(0.18, 0.45))
    n = int(dur * sr)
    t = np.arange(n) / sr
    # slightly chirping fundamental (membrane)
    inst = f0 * (1.0 + 0.08 * np.exp(-t * 40))
    body = np.sin(2 * np.pi * np.cumsum(inst) / sr) * _env(n, 0.08 * sr)
    body += 0.25 * np.sin(2 * np.pi * 2 * np.cumsum(inst) / sr) * _env(n, 0.04 * sr)
    body = _lp(body, float(rng.uniform(90, 160)), sr)
    click = _lp(_click(rng, sr, rng.uniform(2.5, 6.0)), 800, sr)
    y = np.zeros(n, dtype=np.float32)
    y[: len(click)] += 0.35 * click
    y += 0.95 * body
    return _norm(y)


def synth_snare(rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    dur = float(rng.uniform(0.10, 0.28))
    n = int(dur * sr)
    noise = rng.standard_normal(n).astype(np.float32)
    snares = _hp(noise, float(rng.uniform(1800, 3500)), sr) * _env(n, 0.035 * sr)
    body_f = float(rng.uniform(170, 260))
    t = np.arange(n) / sr
    shell = np.sin(2 * np.pi * body_f * t) * _env(n, 0.025 * sr)
    shell = _lp(shell, 600, sr)
    click = _hp(_click(rng, sr, rng.uniform(1.5, 4.0)), 1500, sr)
    y = 0.85 * snares + 0.35 * shell
    y[: len(click)] += 0.55 * click
    # a little mid grit
    y += 0.15 * _lp(noise, 2500, sr) * _env(n, 0.02 * sr)
    return _norm(y)


def synth_quads(rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    # marching tenors: four drums roughly F3–G4
    f0 = float(rng.choice([175, 196, 220, 247, 262, 294, 330, 349, 392]))
    f0 *= float(rng.uniform(0.97, 1.03))
    dur = float(rng.uniform(0.14, 0.32))
    n = int(dur * sr)
    t = np.arange(n) / sr
    body = np.zeros(n, dtype=np.float32)
    for k, g, d in ((1, 1.0, 0.06), (2, 0.45, 0.035), (3, 0.18, 0.02)):
        body += g * np.sin(2 * np.pi * f0 * k * t) * _env(n, d * sr)
    body = _lp(body, float(rng.uniform(1800, 3500)), sr)
    click = _hp(_click(rng, sr, rng.uniform(2.0, 5.0)), 800, sr)
    y = 0.9 * body
    y[: len(click)] += 0.4 * click
    return _norm(y)


def synth_marimba_bar(rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    midi = int(rng.integers(41, 97))
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    dur = float(rng.uniform(0.35, 1.4))
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = np.zeros(n, dtype=np.float32)
    for k, g in ((1, 1.0), (2, 0.12), (3, 0.35), (4, 0.05), (5, 0.08)):
        y += g * np.sin(2 * np.pi * f0 * k * t) * np.exp(-t * (2.2 + 0.6 * k))
    return _norm(y.astype(np.float32))


SYNTH = {
    "bass": synth_bass,
    "snare": synth_snare,
    "quads": synth_quads,
    "marimba": synth_marimba_bar,
}


def colour(y: np.ndarray, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Room / mic colour so the model does not lock onto one synth voice."""
    if rng.random() < 0.5:
        y = _lp(y, float(rng.uniform(4000, 14000)), sr)
    if rng.random() < 0.35:
        y = _hp(y, float(rng.uniform(30, 180)), sr)
    peak = np.max(np.abs(y)) + 1e-9
    y = y / peak * float(rng.uniform(0.35, 0.98))
    snr = float(rng.uniform(20, 50))
    noise = rng.standard_normal(len(y)).astype(np.float32)
    noise *= (np.sqrt(np.mean(y ** 2)) + 1e-9) / 10 ** (snr / 20)
    return (y + noise).astype(np.float32)
