"""
DSP instrument classifier for marimba + drumline voices.

Classifies short audio windows around onsets into:
  marimba | snare | bass | quads | unknown

Uses NumPy FFT features (no librosa STFT/HPSS) so per-onset calls stay fast.
Heuristic rules for now — swap `classify_features` for a trained model later.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from utils import SR, INSTRUMENTS, HOP_LENGTH

_DRUM_MODEL_PATH = Path(__file__).resolve().parent / "data" / "processed" / "drum_model.npz"
_DRUM_MODEL = None

FEATURE_KEYS = (
    "centroid", "flatness", "bandwidth", "rolloff", "zcr",
    "harm_ratio", "perc_ratio", "attack_ms",
    "e_sub", "e_low", "e_mid", "e_high", "e_air",
)


def feature_vector(f: dict) -> np.ndarray:
    return np.array([float(f[k]) for k in FEATURE_KEYS], dtype=np.float32)


def load_drum_model(path: Path = _DRUM_MODEL_PATH):
    """Softmax weights trained by train_drums.py.  None if the file is missing."""
    global _DRUM_MODEL
    if _DRUM_MODEL is not None:
        return _DRUM_MODEL if _DRUM_MODEL is not False else None
    if not path.exists():
        _DRUM_MODEL = False
        return None
    z = np.load(path, allow_pickle=True)
    _DRUM_MODEL = {
        "mean": z["mean"].astype(np.float32),
        "std": z["std"].astype(np.float32),
        "W": z["W"].astype(np.float32),
        "b": z["b"].astype(np.float32),
        "labels": [str(x) for x in z["labels"]],
    }
    return _DRUM_MODEL


def classify_ml(f: dict, allow_marimba: bool = True) -> tuple[str, float] | None:
    m = load_drum_model()
    if m is None:
        return None
    x = (feature_vector(f) - m["mean"]) / m["std"]
    logits = x @ m["W"] + m["b"]
    logits = logits - float(np.max(logits))
    p = np.exp(logits)
    p = p / (float(p.sum()) + 1e-12)
    order = np.argsort(p)[::-1]
    for i in order:
        lab = m["labels"][int(i)]
        if lab == "marimba" and not allow_marimba:
            continue
        return lab, float(p[int(i)])
    return None


PRE_MS = 0.010
POST_MS = 0.080
N_FFT = 2048


def _band_energy(mag, freqs, lo, hi):
    mask = (freqs >= lo) & (freqs < hi)
    total = float(mag.sum()) + 1e-12
    return float(mag[mask].sum() / total)


def extract_onset_features(audio: np.ndarray, sr: int, onset: float) -> dict:
    """Spectral / temporal features for one hit centered at `onset` seconds."""
    start = max(0, int((onset - PRE_MS) * sr))
    end = min(len(audio), int((onset + POST_MS) * sr))
    segment = np.asarray(audio[start:end], dtype=float)

    if len(segment) < int(0.015 * sr):
        return _empty_features()

    # single-frame windowed magnitude spectrum
    n = min(len(segment), N_FFT)
    frame = segment[:n] * np.hanning(n)
    if n < N_FFT:
        frame = np.pad(frame, (0, N_FFT - n))
    spec = np.fft.rfft(frame)
    mag = np.abs(spec) + 1e-12
    power = mag ** 2
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / sr)

    # spectral centroid / bandwidth / rolloff / flatness
    centroid = float(np.sum(freqs * power) / np.sum(power))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * power) / np.sum(power)))
    cumsum = np.cumsum(power)
    rolloff_idx = int(np.searchsorted(cumsum, 0.85 * cumsum[-1]))
    rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])
    flatness = float(
        np.exp(np.mean(np.log(mag))) / (np.mean(mag) + 1e-12)
    )

    # zero-crossing rate
    zc = np.where(np.diff(np.signbit(segment)))[0]
    zcr = float(len(zc) / max(len(segment) - 1, 1))

    # harmonicity proxy: energy in spectral peaks vs total
    peak_thresh = power.mean() + power.std()
    peak_energy = float(power[power >= peak_thresh].sum())
    harm_ratio = peak_energy / (float(power.sum()) + 1e-12)
    perc_ratio = 1.0 - harm_ratio

    env = np.abs(segment)
    peak_idx = int(np.argmax(env))
    attack_ms = (peak_idx / sr) * 1000.0

    return {
        'centroid': centroid,
        'flatness': flatness,
        'bandwidth': bandwidth,
        'rolloff': rolloff,
        'zcr': zcr,
        'harm_ratio': harm_ratio,
        'perc_ratio': perc_ratio,
        'attack_ms': attack_ms,
        'e_sub': _band_energy(power, freqs, 20, 120),
        'e_low': _band_energy(power, freqs, 120, 300),
        'e_mid': _band_energy(power, freqs, 300, 2000),
        'e_high': _band_energy(power, freqs, 2000, 8000),
        'e_air': _band_energy(power, freqs, 8000, sr / 2),
    }


def _empty_features() -> dict:
    keys = [
        'centroid', 'flatness', 'bandwidth', 'rolloff', 'zcr',
        'harm_ratio', 'perc_ratio', 'attack_ms',
        'e_sub', 'e_low', 'e_mid', 'e_high', 'e_air',
    ]
    return {k: 0.0 for k in keys}


def classify_features(f: dict, pitched: bool = False,
                      allow_marimba: bool = True) -> tuple[str, float]:
    """Map features → (instrument, confidence).  Prefers the trained
    softmax when `drum_model.npz` is present; falls back to heuristics."""
    if pitched and allow_marimba:
        return "marimba", 0.9
    ml = classify_ml(f, allow_marimba=allow_marimba)
    if ml is not None:
        return ml

    scores = {name: 0.0 for name in INSTRUMENTS if name != 'unknown'}

    # bass: needs real sub energy (<120 Hz), not just a low mid tone
    scores['bass'] += 4.0 * f['e_sub']
    scores['bass'] += 1.0 * f['e_low']
    scores['bass'] -= 2.0 * f['e_high']
    scores['bass'] -= 1.5 * f['e_air']
    scores['bass'] -= 1.5 * f['e_mid']
    if f['e_sub'] > 0.25 and f['centroid'] < 250:
        scores['bass'] += 2.0
    elif f['centroid'] < 150:
        scores['bass'] += 0.5

    # snare: broadband / noisy, strong highs, sharp attack
    scores['snare'] += 2.5 * f['e_high']
    scores['snare'] += 1.5 * f['e_mid']
    scores['snare'] += 2.0 * min(f['flatness'], 0.5) * 4
    scores['snare'] += 1.5 * f['perc_ratio']
    scores['snare'] -= 2.0 * f['harm_ratio']
    scores['snare'] -= 1.5 * f['e_sub']
    if f['centroid'] > 2500:
        scores['snare'] += 1.5
    if f['attack_ms'] < 15:
        scores['snare'] += 0.8
    if f['zcr'] > 0.08:
        scores['snare'] += 0.8

    # quads: pitched mid drums (spock→bari roughly 150–400 Hz fundamentals)
    scores['quads'] += 2.5 * f['e_mid']
    scores['quads'] += 2.0 * f['e_low']
    scores['quads'] += 1.5 * f['harm_ratio']
    scores['quads'] -= 1.5 * min(f['flatness'], 0.5) * 4
    scores['quads'] -= 2.5 * f['e_sub']   # not a bass drum
    scores['quads'] -= 0.8 * f['e_air']
    if 150 <= f['centroid'] <= 3500:
        scores['quads'] += 1.8
    if f['e_sub'] < 0.1 and f['e_low'] + f['e_mid'] > 0.5:
        scores['quads'] += 1.5

    # marimba: harmonic, pitched
    scores['marimba'] += 3.0 * f['harm_ratio']
    scores['marimba'] -= 2.0 * f['perc_ratio']
    scores['marimba'] -= 2.5 * min(f['flatness'], 0.5) * 4
    scores['marimba'] += 1.0 * f['e_mid']
    scores['marimba'] -= 1.0 * f['e_sub']
    if pitched:
        scores['marimba'] += 3.0
    if 500 <= f['centroid'] <= 4000 and f['flatness'] < 0.2:
        scores['marimba'] += 1.5

    best = max(scores, key=scores.get)
    best_score = scores[best]
    runner_up = sorted(scores.values(), reverse=True)[1]
    confidence = float(np.clip((best_score - runner_up) / (abs(best_score) + 1e-6), 0.0, 1.0))
    confidence = 0.35 + 0.65 * confidence

    if best_score < 0.5:
        return 'unknown', 0.2

    return best, confidence


def classify_onset(
    audio: np.ndarray,
    sr: int,
    onset: float,
    pitched: bool = False,
    allow_marimba: bool = True,
) -> tuple[str, float, dict]:
    feats = extract_onset_features(audio, sr, onset)
    label, conf = classify_features(feats, pitched=pitched, allow_marimba=allow_marimba)
    return label, conf, feats


def classify_events(
    events: list,
    audio: np.ndarray,
    sr: int = SR,
    allow_marimba: bool = True,
) -> list[dict]:
    """
    Annotate pitch events `(start, end, midi)` or onset-only times
    with instrument labels.
    """
    annotated = []
    for ev in events:
        if isinstance(ev, (int, float)):
            start, end, midi = float(ev), float(ev), None
        elif len(ev) == 2:
            start, end = float(ev[0]), float(ev[1])
            midi = None
        else:
            start, end, midi = float(ev[0]), float(ev[1]), ev[2]

        pitched = midi is not None
        if pitched and allow_marimba:
            # the pitch model found a clean note here; drums do not produce
            # stable CQT pitch classifications, so this IS the marimba
            label, conf = 'marimba', 0.9
        else:
            label, conf, _ = classify_onset(
                audio, sr, start, pitched=False, allow_marimba=allow_marimba,
            )
        annotated.append({
            'start': start,
            'end': end,
            'midi': midi,
            'instrument': label,
            'confidence': conf,
        })
    return annotated


def detect_percussion_onsets(
    audio: np.ndarray,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """
    Onset times for drums / attacks via NumPy spectral flux.
    """
    # spectral flux on successive magnitude spectra
    win = 1024
    hop = hop_length
    if len(audio) < win:
        return np.array([])

    window = np.hanning(win)
    n_frames = 1 + (len(audio) - win) // hop
    flux = np.zeros(n_frames)
    prev = None
    for i in range(n_frames):
        frame = audio[i * hop:i * hop + win] * window
        mag = np.abs(np.fft.rfft(frame))
        if prev is not None:
            diff = mag - prev
            flux[i] = float(np.sum(diff[diff > 0]))
        prev = mag

    if flux.max() <= 0:
        return np.array([])

    flux = flux / (flux.max() + 1e-12)
    # peak pick
    threshold = max(0.15, float(np.median(flux) + 1.5 * np.std(flux)))
    peaks = []
    min_sep = max(1, int(0.03 * sr / hop))  # 30ms
    last = -min_sep
    for i in range(1, len(flux) - 1):
        if flux[i] >= threshold and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
            if i - last >= min_sep:
                peaks.append(i)
                last = i

    return np.array([p * hop / sr for p in peaks], dtype=float)
