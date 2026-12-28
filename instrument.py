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
    if not allow_marimba:
        label = classify_drum_features(f)
        return label, 0.7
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


def detect_mallet_onsets(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Attack times for marimba.

    The drum flux detector misses soft mallet strokes, and those holes get
    written as quarters and eighths. Librosa's onset peak picker tracks the
    16th-note strokes on a ringing marimba take closely enough to name.
    """
    import librosa

    if audio is None or len(audio) < 2048:
        return np.array([], dtype=float)
    onsets = librosa.onset.onset_detect(
        y=np.asarray(audio, dtype=float),
        sr=sr,
        hop_length=256,
        units="time",
        backtrack=False,
    )
    return _merge_double_triggers(np.asarray(audio, dtype=float), sr, onsets)


def _merge_double_triggers(audio: np.ndarray, sr: int, onsets, gap: float = 0.050) -> np.ndarray:
    """
    One mallet stroke sometimes lights the onset picker twice, about 30-50 ms
    apart. Keep the louder of those two hits. A real 32nd is wider than this
    at ordinary tempos, and Broccoli and BlooScales have no gaps this short.
    """
    times = [float(t) for t in np.asarray(onsets, dtype=float)]
    if len(times) < 2:
        return np.asarray(times, dtype=float)

    def attack_rms(t):
        i0 = max(0, int(t * sr))
        i1 = min(len(audio), i0 + int(0.030 * sr))
        if i1 <= i0:
            return 0.0
        segment = audio[i0:i1]
        return float(np.sqrt(np.mean(segment * segment)))

    kept = [times[0]]
    for t in times[1:]:
        if t - kept[-1] < gap:
            if attack_rms(t) > attack_rms(kept[-1]):
                kept[-1] = t
            continue
        kept.append(t)
    return np.asarray(kept, dtype=float)


def detect_drum_onsets(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Attack times for a drumline take.

    The flux gate misses soft snare strokes and then writes the holes as
    longer notes. Librosa's onset picker follows those sixteenths, and a
    40 ms merge keeps one hit when the picker fires twice on the same stroke.
    Bass 32nds often sit under a louder tenor or snare, so a second pass on
    the bass band adds those buried attacks.
    """
    import librosa

    if audio is None or len(audio) < 2048:
        return np.array([], dtype=float)
    y = np.asarray(audio, dtype=float)
    onsets = librosa.onset.onset_detect(
        y=y,
        sr=sr,
        hop_length=256,
        units="time",
        backtrack=False,
        delta=0.07,
        wait=1,
    )
    onsets = _merge_double_triggers(y, sr, onsets, gap=0.040)
    bass_hits = detect_bass_peaks(y, sr)
    merged = [float(t) for t in onsets]
    for t in bass_hits:
        if not merged or min(abs(t - u) for u in merged) > 0.038:
            merged.append(float(t))
    merged = np.asarray(sorted(merged), dtype=float)
    # A click in the first few frames is usually the file start, not a stroke.
    if len(merged) >= 2 and merged[0] < 0.06 and merged[1] - merged[0] > 0.20:
        merged = merged[1:]
    return merged


def drop_click_track(audio: np.ndarray, sr: int, onsets, tempo: float) -> np.ndarray:
    """
    Remove a metronome that keeps pulsing through rests.

    A click sits on the beat, stays quieter than the played strokes, and
    repeats one of two short spectra. Played notes on the same beat are louder
    or spectrally different, so they stay.
    """
    times = np.asarray(onsets, dtype=float)
    if tempo is None or tempo <= 0 or len(times) < 16:
        return times
    y = np.asarray(audio, dtype=float)
    period = 60.0 / float(tempo)
    best_phase, best_score = 0.0, -1.0
    for phase in np.linspace(0.0, period, 48, endpoint=False):
        frac = ((times - phase) / period) % 1.0
        dist = np.minimum(frac, 1.0 - frac)
        score = float(np.mean(dist < 0.07))
        if score > best_score:
            best_score, best_phase = score, float(phase)

    def peak_at(t):
        i0 = max(0, int(t * sr) - 100)
        i1 = min(len(y), int(t * sr) + int(0.035 * sr))
        if i1 <= i0:
            return 0.0
        return float(np.max(np.abs(y[i0:i1])))

    peaks = np.array([peak_at(t) for t in times])
    frac = ((times - best_phase) / period) % 1.0
    on_grid = np.minimum(frac, 1.0 - frac) < 0.07
    if int(on_grid.sum()) < 16:
        return times
    grid_peaks = peaks[on_grid]
    quiet_cut = float(np.percentile(grid_peaks, 60))
    quiet = grid_peaks[grid_peaks <= quiet_cut]
    if len(quiet) < 12:
        return times
    click_hi = float(np.percentile(quiet, 90))
    loud = peaks[peaks >= np.percentile(peaks, 70)]
    if len(loud) == 0 or click_hi > 0.72 * float(np.median(loud)):
        return times
    quiet_times = times[on_grid & (peaks <= click_hi * 1.12)]
    if len(quiet_times) < 12:
        return times
    gaps = np.diff(quiet_times)
    regular = float(np.mean(np.abs(gaps - period) < 0.045)) if len(gaps) else 0.0
    if regular < 0.55:
        return times

    kept = []
    for t, peak, grid in zip(times, peaks, on_grid):
        if grid and peak <= click_hi * 1.12:
            f = extract_onset_features(y, sr, float(t))
            clickish = (
                (f["centroid"] < 1010 and f["zcr"] < 0.058)
                or (f["centroid"] > 1480 and f["zcr"] > 0.062)
            )
            if clickish:
                continue
        kept.append(float(t))
    return np.asarray(kept, dtype=float)


def _onset_peak(audio: np.ndarray, sr: int, t: float) -> float:
    y = np.asarray(audio, dtype=float)
    i0 = max(0, int(t * sr) - 100)
    i1 = min(len(y), int(t * sr) + int(0.035 * sr))
    if i1 <= i0:
        return 0.0
    return float(np.max(np.abs(y[i0:i1])))


def _late_ring(audio: np.ndarray, sr: int, t: float) -> float:
    """Energy just after the attack. A metronome click dies; a drum shot rings."""
    y = np.asarray(audio, dtype=float)
    i0 = int((t + 0.020) * sr)
    i1 = min(len(y), int((t + 0.060) * sr))
    if i1 <= i0:
        return 0.0
    return float(np.sqrt(np.mean(y[i0:i1] ** 2)))


def drop_leftover_clicks(audio: np.ndarray, sr: int, onsets, raw_onsets, tempo: float) -> np.ndarray:
    """
    Drop a leftover metronome click that sat just above the quiet cut.

    These land on the click grid, match the click spectrum, and die immediately.
    A real stroke on the same beat still rings, so it stays.
    """
    times = np.asarray(onsets, dtype=float)
    raw = np.asarray(raw_onsets, dtype=float)
    if tempo is None or tempo <= 0 or len(times) < 8 or len(raw) < 16:
        return times
    cleaned = drop_click_track(audio, sr, raw, tempo)
    if len(cleaned) >= len(raw):
        return times

    period = 60.0 / float(tempo)
    best_phase, best_score = 0.0, -1.0
    for phase in np.linspace(0.0, period, 48, endpoint=False):
        frac = ((raw - phase) / period) % 1.0
        dist = np.minimum(frac, 1.0 - frac)
        score = float(np.mean(dist < 0.07))
        if score > best_score:
            best_score, best_phase = score, float(phase)

    kept = []
    for i, t in enumerate(times):
        prev_gap = t - times[i - 1] if i else 9.0
        next_gap = times[i + 1] - t if i + 1 < len(times) else 9.0
        isolated = prev_gap > 0.25 and next_gap > 0.25
        frac = ((t - best_phase) / period) % 1.0
        on_grid = min(frac, 1.0 - frac) < 0.07
        if isolated and on_grid and _onset_peak(audio, sr, float(t)) <= 0.080:
            f = extract_onset_features(audio, sr, float(t))
            clickish = (
                (f["centroid"] < 1010 and f["zcr"] < 0.058)
                or (f["centroid"] > 1480 and f["zcr"] > 0.062)
            )
            if clickish and _late_ring(audio, sr, float(t)) <= 0.0115:
                continue
        kept.append(float(t))
    return np.asarray(kept, dtype=float)


def is_snare_shot(audio: np.ndarray, sr: int, onset: float) -> bool:
    """
    A rim or stick shot is a bright snare attack that still rings.

    Normal strokes sit lower and carry less high-band energy. A metronome
    click can be bright too, but it does not ring and its peak stays small.
    """
    f = extract_onset_features(audio, sr, float(onset))
    peak = _onset_peak(audio, sr, float(onset))
    bright = (
        (f["centroid"] >= 1750 and f["e_high"] >= 0.18)
        or (f["centroid"] >= 1600 and f["e_high"] >= 0.20)
    )
    return bool(bright and f["flatness"] >= 0.010 and peak >= 0.070 and _late_ring(audio, sr, float(onset)) >= 0.018)


def drop_noise_onsets(audio: np.ndarray, sr: int, onsets) -> np.ndarray:
    """
    Drop a low peak cluster that sits well below the played strokes.

    A quiet phone recording can light the onset picker on bleed and leftover
    clicks. Those peaks form their own group under the real hits. A louder
    battery take has no such group, so its soft strokes stay.
    """
    times = np.asarray(onsets, dtype=float)
    if len(times) < 16:
        return times
    y = np.asarray(audio, dtype=float)

    def peak_at(t):
        i0 = max(0, int(t * sr) - 100)
        i1 = min(len(y), int(t * sr) + int(0.035 * sr))
        if i1 <= i0:
            return 0.0
        return float(np.max(np.abs(y[i0:i1])))

    peaks = np.array([peak_at(t) for t in times])
    median = float(np.median(peaks))
    if median <= 0:
        return times
    if float(np.percentile(peaks, 10)) >= 0.28 * median:
        return times
    cut = 0.30 * median
    low = peaks < cut
    if int(low.sum()) < 8 or int((~low).sum()) < 8:
        return times
    if float(np.percentile(peaks[low], 90)) > 0.45 * float(np.percentile(peaks[~low], 25)):
        return times
    return times[~low]


def _attack_rise(audio: np.ndarray, sr: int, t: float) -> tuple[float, float]:
    y = np.asarray(audio, dtype=float)
    i_pre0 = max(0, int((t - 0.030) * sr))
    i_pre1 = max(0, int((t - 0.006) * sr))
    i0 = max(0, int(t * sr))
    i1 = min(len(y), int((t + 0.018) * sr))
    if i1 <= i0 or i_pre1 <= i_pre0:
        return 0.0, 0.0
    pre = float(np.sqrt(np.mean(y[i_pre0:i_pre1] ** 2))) + 1e-9
    atk = float(np.max(np.abs(y[i0:i1])))
    return atk, atk / pre


def _clickish_onset(audio: np.ndarray, sr: int, t: float) -> bool:
    f = extract_onset_features(audio, sr, float(t))
    return (
        (f["centroid"] < 1010 and f["zcr"] < 0.058)
        or (f["centroid"] > 1480 and f["zcr"] > 0.062)
    )


def recover_gap_strokes(audio: np.ndarray, sr: int, onsets, tempo: float) -> np.ndarray:
    """
    Put back soft strokes that the noise filter dropped inside a tuplet gap.

    A quiet inner note of a quintuplet can sit well below the loud strokes
    around it. If a gap is the length of a 5:2, a one-beat 5, or a 9-let,
    and the missing slots each have a real attack, those attacks are restored.
    A metronome click on the beat stays out.
    """
    times = np.asarray(onsets, dtype=float)
    if tempo is None or tempo <= 0 or len(times) < 2:
        return times
    y = np.asarray(audio, dtype=float)
    beat = 60.0 / float(tempo)
    phase = float(times[0])

    def on_beat(t):
        frac = ((t - phase) / beat) % 1.0
        return min(frac, 1.0 - frac) < 0.08

    def slot_attack(expect, left, right, window):
        i0 = int((expect - window) * sr)
        i1 = int((expect + window) * sr)
        if i0 < 0 or i1 >= len(y) or i1 <= i0:
            return None
        seg = np.abs(y[i0:i1])
        t = (i0 + int(np.argmax(seg))) / float(sr)
        atk, rise = _attack_rise(y, sr, t)
        if atk < 0.008 or rise < 3.0:
            return None
        if _clickish_onset(y, sr, t) and on_beat(t):
            return None
        if abs(t - left) < 0.035 or abs(t - right) < 0.035:
            return None
        if np.min(np.abs(times - t)) < 0.035:
            return None
        return float(t)

    # n notes across `span` beats. A full gap ends on the next downbeat.
    # A partial gap ends on the last note of the tuplet.
    figures = (
        (5, 2, 3, 0.028),
        (5, 1, 3, 0.022),
        (9, 1, 6, 0.016),
        (9, 2, 6, 0.018),
    )
    added = []
    for left, right in zip(times, times[1:]):
        gap_beats = (right - left) / beat
        for n_notes, span, need, window in figures:
            full = float(span)
            partial = span * (n_notes - 1) / n_notes
            if abs(gap_beats - full) <= 0.12 * full:
                slots = range(1, n_notes)
            elif abs(gap_beats - partial) <= 0.12 * partial:
                slots = range(1, n_notes - 1)
            else:
                continue
            step = span * beat / n_notes
            found = []
            for k in slots:
                hit = slot_attack(left + k * step, left, right, window)
                if hit is not None:
                    found.append(hit)
            if len(found) >= need:
                added.extend(found)
                break
    if not added:
        return times
    return np.unique(np.concatenate([times, np.asarray(added, dtype=float)]))


def _butter_band(sr: int, lo: float, hi: float | None, btype: str):
    from scipy.signal import butter
    nyquist = sr / 2.0
    if btype == "low":
        return butter(4, min(hi, nyquist - 100.0) / nyquist, btype="low", output="sos")
    if btype == "high":
        return butter(4, lo / nyquist, btype="high", output="sos")
    return butter(
        4,
        [lo / nyquist, min(hi, nyquist - 100.0) / nyquist],
        btype="band",
        output="sos",
    )


def drum_bands(audio: np.ndarray, sr: int = SR) -> dict:
    """Low, mid, and high bands used to hear bass, tenors, and snare together."""
    from scipy.signal import sosfiltfilt

    y = np.asarray(audio, dtype=float)
    if len(y) < 32:
        return {"low": y, "bass": y, "mid": y, "high": y}
    return {
        "low": sosfiltfilt(_butter_band(sr, 0.0, 180.0, "low"), y),
        # Fast bass notes speak higher than a ringing fundamental, so the
        # bass band reaches into the low tenor range and the voice rules
        # keep a lone tenor from being named bass.
        "bass": sosfiltfilt(_butter_band(sr, 0.0, 300.0, "low"), y),
        "mid": sosfiltfilt(_butter_band(sr, 200.0, 900.0, "band"), y),
        "high": sosfiltfilt(_butter_band(sr, 1800.0, None, "high"), y),
    }


def detect_bass_peaks(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    """Bass-band attacks, including 32nds that the full mix picker folds together."""
    from scipy.signal import find_peaks

    y = np.asarray(audio, dtype=float)
    if len(y) < 2048:
        return np.array([], dtype=float)
    band = drum_bands(y, sr)["bass"]
    hop = 64
    frame = 512
    if len(band) < frame:
        return np.array([], dtype=float)
    n_frames = 1 + (len(band) - frame) // hop
    rms = np.empty(n_frames, dtype=float)
    for i in range(n_frames):
        seg = band[i * hop:i * hop + frame]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-18))
    peaks, _ = find_peaks(rms, prominence=0.018, distance=max(1, int(0.042 * sr / hop)))
    hits = []
    lookback = max(1, int(0.025 * sr / hop))
    for idx in peaks:
        level = float(rms[idx])
        if level < 0.050:
            continue
        prev = float(rms[max(0, idx - lookback)])
        if level < 1.12 * prev and level < 0.080:
            continue
        hits.append((idx * hop) / float(sr))
    return np.asarray(hits, dtype=float)


def _window(audio: np.ndarray, sr: int, t: float, start: float, end: float) -> np.ndarray:
    i0 = max(0, int((t + start) * sr))
    i1 = min(len(audio), int((t + end) * sr))
    if i1 <= i0:
        return np.zeros(0, dtype=float)
    return np.asarray(audio[i0:i1], dtype=float)


def _rms(segment: np.ndarray) -> float:
    if segment is None or len(segment) == 0:
        return 0.0
    return float(np.sqrt(np.mean(segment * segment) + 1e-18))


def _zcr(segment: np.ndarray) -> float:
    if segment is None or len(segment) < 8:
        return 0.0
    return float(np.mean(np.abs(np.diff(np.signbit(segment)))))


def classify_drum_features(f: dict) -> str:
    """
    Name one battery voice from the attack spectrum.

    Real marching hits are darker than the old synthetic snares: a snare
    sits near 1 kHz with a noisy top, a bass drum sits under about 300 Hz,
    and tenors fill the middle.
    """
    low = float(f["e_sub"] + f["e_low"])
    if f["centroid"] < 340 and f["zcr"] < 0.030 and low > 0.50:
        return "bass"
    if (
        (f["zcr"] >= 0.050 and f["centroid"] >= 900 and f["e_high"] >= 0.035)
        or (f["zcr"] >= 0.055 and f["e_high"] >= 0.050)
    ):
        return "snare"
    return "quads"


def voices_at_drum_onset(
    audio: np.ndarray,
    sr: int,
    onset: float,
    bands: dict | None = None,
) -> list[str]:
    """
    Voices that struck together at one onset.

    A mixed battery hit is often bass-heavy, so the full-band spectrum names
    only the bass. Snare needs a real high-band attack, not just a noisy
    leftover from the tenor or bass. Tenors need a mid body that is not only
    bass spill.
    """
    y = np.asarray(audio, dtype=float)
    bands = bands or drum_bands(y, sr)
    onset = float(onset)
    bass_band = bands.get("bass", bands["low"])

    high_rms = _rms(_window(bands["high"], sr, onset, 0.0, 0.040))
    high_zcr = _zcr(_window(bands["high"], sr, onset, 0.0, 0.040))
    high_rise = high_rms / (_rms(_window(bands["high"], sr, onset, -0.040, -0.006)) + 1e-9)
    mid_rms = _rms(_window(bands["mid"], sr, onset, 0.0, 0.040))
    mid_zcr = _zcr(_window(bands["mid"], sr, onset, 0.0, 0.040))
    mid_rise = mid_rms / (_rms(_window(bands["mid"], sr, onset, -0.040, -0.006)) + 1e-9)
    bass_rms = _rms(_window(bass_band, sr, onset, 0.0, 0.050))
    bass_rise = bass_rms / (_rms(_window(bass_band, sr, onset, -0.045, -0.006)) + 1e-9)
    band_total = high_rms + mid_rms + bass_rms + 1e-9
    high_share = high_rms / band_total
    bass_share = bass_rms / band_total
    f = extract_onset_features(y, sr, onset)
    spectral = classify_drum_features(f)

    # Absolute high-band loudness misses a quieter snare take. Spectrum and
    # band share still separate a snare from a tenor or a bass drum.
    snare = (
        (high_rms >= 0.0145 and high_rise >= 1.05 and (high_zcr >= 0.142 or high_rms >= 0.040))
        or spectral == "snare"
        or (bass_share < 0.10 and f["centroid"] >= 820 and f["zcr"] >= 0.040)
        or (high_zcr >= 0.170 and high_share >= 0.18 and bass_share < 0.18 and high_rise >= 1.05)
        # A rim or a dry snare can sit in the mid band with almost no drum
        # body. Tenors that read this bright still carry more low energy.
        or (
            f["zcr"] >= 0.055
            and f["centroid"] >= 820
            and f["e_high"] >= 0.025
            and (f["e_sub"] + f["e_low"]) < 0.05
            and bass_share < 0.12
        )
    )
    bass = bass_rms >= 0.050 and (bass_rise >= 1.08 or bass_rms >= 0.070)
    if not bass:
        bass = bass_rms >= 0.040 and bass_rise >= 1.30 and high_rms < 0.012 and mid_rms < bass_rms * 1.15
    if spectral == "bass" and bass_share >= 0.28:
        bass = True

    if bass:
        # Bass spill fills the mid band. A tenor unison is louder in the
        # middle than that spill, even when a snare is also on the hit.
        tenor = mid_rms >= 0.058 and mid_rise >= 1.12 and mid_zcr >= 0.016
    else:
        tenor = mid_rms >= 0.028 and bass_rms < 0.046 and mid_rise >= 1.05
    # A lone snare has a bright top and a modest mid body.
    if snare and not bass and (high_zcr >= 0.160 or (high_rms >= 0.022 and mid_rms < 0.055)):
        tenor = False
    if snare and not bass and bass_share < 0.10 and f["centroid"] >= 820:
        tenor = False
    if snare and not bass and (f["e_sub"] + f["e_low"]) < 0.05:
        tenor = False

    voices = []
    if bass:
        voices.append("bass")
    if snare:
        voices.append("snare")
    if tenor:
        voices.append("quads")
    if not voices:
        if bass_rms >= mid_rms and bass_rms >= 0.030:
            voices = ["bass"]
        elif snare or spectral == "snare" or high_rms >= mid_rms:
            voices = ["snare"]
        elif spectral == "bass":
            voices = ["bass"]
        else:
            voices = ["quads"]
    return voices


def strong_drum_evidence(audio: np.ndarray, sr: int, onset: float, bands: dict | None = None) -> bool:
    """True when a pitched onset is still clearly a bass drum or a snare."""
    bands = bands or drum_bands(audio, sr)
    voices = voices_at_drum_onset(audio, sr, onset, bands)
    f = extract_onset_features(audio, sr, float(onset))
    if "bass" in voices and f["centroid"] < 360 and f["zcr"] < 0.035:
        return True
    if "snare" in voices and f["zcr"] >= 0.055 and f["e_high"] >= 0.040:
        return True
    return False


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
