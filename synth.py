"""
Synthetic marimba passages rendered from the sample bank.

A passage is a few bars of music at a random tempo: sixteenth runs,
eighths, triplets, chords, repeated notes, rolls and rests, with per-note
dynamics and ±10 ms timing jitter.  Notes are overlap-added in the
waveform domain (so ringing bars genuinely overlap, like in a recording),
then the mix gets gain, noise, a little reverb and an EQ tilt.

Labels are *onset windows*: class k is active for frames inside
[onset, onset + LABEL_WIN] of every strike of pitch k.  The window stays
short so a sixteenth-note attack is not still labeled as the previous bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve, lfilter

from samples import MIDI_HI, MIDI_LO, SR, Sample

HOP = 512
N_CLASSES = MIDI_HI - MIDI_LO + 1
LABEL_WIN = 0.07        # seconds after the attack a note counts as "struck"


@dataclass
class Note:
    onset: float      # seconds
    midi: int
    gain: float


# ---------------------------------------------------------------- rhythm

def _rhythm_pattern(rng: np.random.Generator, beats: int) -> list[tuple[float, str]]:
    """Return (beat_position, kind) pairs for `beats` beats.
    kind ∈ {'note', 'chord', 'roll'}."""
    styles = ["16ths", "8ths", "triplets", "quarters", "mixed", "syncopated"]
    p = [0.32, 0.18, 0.14, 0.08, 0.2, 0.08]
    events: list[tuple[float, str]] = []
    b = 0.0
    while b < beats:
        style = rng.choice(styles, p=p)
        span = int(rng.integers(1, 5))               # bars-worth of beats in this style
        for beat in range(span):
            base = b + beat
            if base >= beats:
                break
            if style == "16ths":
                subs = [0, .25, .5, .75]
            elif style == "8ths":
                subs = [0, .5]
            elif style == "triplets":
                subs = [0, 1 / 3, 2 / 3]
            elif style == "quarters":
                subs = [0]
            elif style == "syncopated":
                subs = [s for s in [0, .25, .5, .75] if rng.random() < 0.6]
            else:  # mixed
                opts = [[0, .5], [0, .25, .5, .75], [0, 1 / 3, 2 / 3],
                        [0, .5, .75], [0, .25, .5]]
                subs = opts[int(rng.choice(len(opts), p=[.25, .35, .15, .15, .1]))]
            for s in subs:
                r = rng.random()
                if r < 0.07:
                    continue                       # rest
                kind = "chord" if rng.random() < 0.12 else "note"
                if style == "quarters" and rng.random() < 0.3:
                    kind = "roll"
                events.append((base + s, kind))
        b += span
    return events


# ---------------------------------------------------------------- melody

def _choose_pitches(rng: np.random.Generator, events, available: list[int]) -> list[list[int]]:
    """Random-walk melody with mostly small steps, occasional leaps,
    repeated notes, and chords built from the current note."""
    avail = np.array(sorted(available))
    centre = int(rng.choice(avail))
    width = int(rng.integers(12, 25))
    lo, hi = max(avail[0], centre - width // 2), min(avail[-1], centre + width // 2)
    rangep = avail[(avail >= lo) & (avail <= hi)]
    if len(rangep) < 4:
        rangep = avail
    cur = int(rng.choice(rangep))
    out: list[list[int]] = []
    for _, kind in events:
        r = rng.random()
        if r < 0.2:
            step = 0                               # repeated note
        elif r < 0.75:
            step = int(rng.choice([-2, -1, 1, 2]))
        elif r < 0.92:
            step = int(rng.choice([-5, -4, -3, 3, 4, 5]))
        else:
            step = int(rng.integers(-12, 13))
        cand = cur + step
        if cand not in rangep:
            cand = int(rangep[np.argmin(np.abs(rangep - cand))])
        cur = cand
        if kind == "chord":
            n_extra = int(rng.choice([1, 2, 3], p=[.6, .3, .1]))
            notes = {cur}
            tries = 0
            while len(notes) < 1 + n_extra and tries < 10:
                iv = int(rng.choice([3, 4, 5, 7, 8, 9, 12, -3, -4, -5, -7, -12]))
                c = cur + iv
                if c in avail:
                    notes.add(int(c))
                tries += 1
            out.append(sorted(notes))
        else:
            out.append([cur])
    return out


# ---------------------------------------------------------------- render

def _resample_semitones(w: np.ndarray, semis: float) -> np.ndarray:
    """Speed-change resampling: shifts pitch by `semis` semitones (and shortens
    or lengthens the decay accordingly — fine for ±2 st on a marimba)."""
    if semis == 0:
        return w
    ratio = 2 ** (semis / 12)
    n = int(len(w) / ratio)
    idx = np.linspace(0, len(w) - 1, n)
    return np.interp(idx, np.arange(len(w)), w).astype(np.float32)


NEIGHBOUR_P = 0.5          # chance a note borrows a neighbouring pitch's recording
NEIGHBOUR_RANGE = 2        # ... from up to this many semitones away


def _pick_sample(rng, bank_by_midi: dict[int, list[Sample]], midi: int) -> np.ndarray:
    """A waveform for `midi`.

    Timbre augmentation: with probability NEIGHBOUR_P the note is rendered
    from a recording of a nearby pitch, resampled to the target.  With only
    ~15 recordings per bar the model otherwise memorises each take; borrowing
    neighbours multiplies the distinct voices per pitch by ~5×.
    """
    have = np.array(sorted(bank_by_midi))
    src = midi
    if midi not in bank_by_midi or rng.random() < NEIGHBOUR_P:
        cands = have[(np.abs(have - midi) <= NEIGHBOUR_RANGE) & (have != midi)]
        if len(cands):
            src = int(cands[int(rng.integers(len(cands)))])
        elif midi not in bank_by_midi:
            src = int(have[np.argmin(np.abs(have - midi))])
    lst = bank_by_midi[src]
    w = lst[int(rng.integers(len(lst)))].wave
    return _resample_semitones(w, midi - src)


def _note_colour(w: np.ndarray, rng, sr: int = SR) -> np.ndarray:
    """Per-note random one-pole tilt (mallet hardness / mic distance)."""
    if rng.random() < 0.5:
        return w
    if rng.random() < 0.5:
        fc = float(rng.uniform(2500, 10000))
        a = np.exp(-2 * np.pi * fc / sr)
        y = lfilter([1 - a], [1, -a], w)
    else:
        # mild presence boost: w + k * highpassed(w)
        fc = float(rng.uniform(1500, 5000))
        a = np.exp(-2 * np.pi * fc / sr)
        hp = lfilter([(1 + a) / 2, -(1 + a) / 2], [1, -a], w)
        y = w + float(rng.uniform(0.2, 0.8)) * hp
    y = np.asarray(y, dtype=np.float32)
    return y / (np.max(np.abs(y)) + 1e-9)


def _add(buf: np.ndarray, w: np.ndarray, at: int, gain: float) -> None:
    if at >= len(buf):
        return
    n = min(len(w), len(buf) - at)
    buf[at:at + n] += gain * w[:n]


def _reverb(x: np.ndarray, rng, sr: int) -> np.ndarray:
    t60 = float(rng.uniform(0.15, 0.6))
    n = int(t60 * sr)
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 0.0
    wet = float(rng.uniform(0.05, 0.25))
    y = fftconvolve(x, ir)[: len(x)].astype(np.float32)
    y = y / (np.max(np.abs(y)) + 1e-9) * np.max(np.abs(x))
    return ((1 - wet) * x + wet * y).astype(np.float32)


def _eq_tilt(x: np.ndarray, rng, sr: int) -> np.ndarray:
    # one-pole shelf-ish tilt: random lowpass or highpass colouring
    if rng.random() < 0.5:
        fc = float(rng.uniform(4000, 12000))
        a = np.exp(-2 * np.pi * fc / sr)
        return lfilter([1 - a], [1, -a], x).astype(np.float32)
    fc = float(rng.uniform(40, 150))
    a = np.exp(-2 * np.pi * fc / sr)
    return lfilter([(1 + a) / 2, -(1 + a) / 2], [1, -a], x).astype(np.float32)


def _noise_bursts(buf: np.ndarray, rng, sr: int) -> None:
    """Unpitched percussive hits (drum-like) as hard negatives."""
    for _ in range(int(rng.integers(2, 8))):
        at = int(rng.uniform(0, len(buf) - sr * 0.2))
        n = int(rng.uniform(0.03, 0.15) * sr)
        burst = rng.standard_normal(n).astype(np.float32) * np.exp(-np.arange(n) / (0.2 * n))
        fc = float(rng.uniform(100, 3000))
        a = np.exp(-2 * np.pi * fc / sr)
        burst = lfilter([1 - a], [1, -a], burst).astype(np.float32)
        burst /= np.max(np.abs(burst)) + 1e-9
        _add(buf, burst, at, float(rng.uniform(0.2, 0.7)))


def render_passage(
    bank_by_midi: dict[int, list[Sample]],
    rng: np.random.Generator,
    duration: float = 8.0,
    sr: int = SR,
) -> tuple[np.ndarray, list[Note]]:
    tempo = float(rng.uniform(60, 200))
    beat = 60.0 / tempo
    n_beats = int(np.ceil(duration / beat)) + 1
    events = _rhythm_pattern(rng, n_beats)
    pitches = _choose_pitches(rng, events, sorted(bank_by_midi))

    pad = 2.0
    buf = np.zeros(int((duration + pad) * sr), dtype=np.float32)
    notes: list[Note] = []
    # passage-level dynamic (crescendo etc.) + per-note random
    dyn_a, dyn_b = rng.uniform(-9, 0, size=2)

    for (bpos, kind), chord in zip(events, pitches):
        t = bpos * beat + rng.uniform(0.02, 0.12)          # lead-in
        if t > duration - 0.05:
            break
        strikes = [t]
        if kind == "roll":
            rate = float(rng.uniform(10, 18))                # strikes / s
            n = int(rng.uniform(0.3, 0.9) * beat * rate)
            strikes = [t + i / rate for i in range(max(2, n))]
        for ts in strikes:
            ts_h = ts + rng.normal(0, 0.006)                  # humanize ±~10 ms
            ts_h = max(0.0, ts_h)
            frac = ts_h / duration
            dyn_db = dyn_a + (dyn_b - dyn_a) * frac + rng.uniform(-6, 0)
            for m in chord:
                g = 10 ** (dyn_db / 20) * float(rng.uniform(0.7, 1.0))
                w = _note_colour(_pick_sample(rng, bank_by_midi, m), rng, sr)
                # chord notes are rarely perfectly together
                tm = ts_h + (rng.normal(0, 0.004) if len(chord) > 1 else 0.0)
                _add(buf, w, int(max(0.0, tm) * sr), g)
                notes.append(Note(onset=float(max(0.0, tm)), midi=int(m), gain=g))

    if rng.random() < 0.15:
        _noise_bursts(buf, rng, sr)

    # post chain
    x = buf
    if rng.random() < 0.6:
        x = _reverb(x, rng, sr)
    if rng.random() < 0.5:
        x = _eq_tilt(x, rng, sr)
    peak = np.max(np.abs(x)) + 1e-9
    x = x / peak * float(rng.uniform(0.3, 0.95))
    snr_db = float(rng.uniform(25, 55))
    noise = rng.standard_normal(len(x)).astype(np.float32)
    noise *= np.sqrt(np.mean(x ** 2)) / 10 ** (snr_db / 20)
    x = (x + noise).astype(np.float32)

    cut = int(duration * sr)
    return x[:cut], [n for n in notes if n.onset < duration]


def frame_labels(notes: list[Note], n_frames: int, sr: int = SR, hop: int = HOP,
                 win: float = LABEL_WIN) -> np.ndarray:
    """(n_frames, N_CLASSES) onset-window targets."""
    Y = np.zeros((n_frames, N_CLASSES), dtype=np.float32)
    fdt = hop / sr
    for n in notes:
        k = n.midi - MIDI_LO
        if not (0 <= k < N_CLASSES):
            continue
        a = int(np.floor(n.onset / fdt))
        b = int(np.ceil((n.onset + win) / fdt))
        Y[max(0, a):min(n_frames, b), k] = 1.0
    return Y


def onset_list(notes: list[Note], merge: float = 0.02) -> list[tuple[float, list[int]]]:
    """Ground-truth strikes grouped into chords (for note-level eval)."""
    out: list[tuple[float, list[int]]] = []
    for n in sorted(notes, key=lambda n: n.onset):
        if out and n.onset - out[-1][0] <= merge:
            out[-1][1].append(n.midi)
        else:
            out.append((n.onset, [n.midi]))
    return out
