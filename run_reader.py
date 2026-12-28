"""
Pitch reader for fast single-note runs that learns the instrument as it goes.

A marimba bar is loud at its fundamental and again two octaves up, and on a
low bar through a phone mic the partials can bury the fundamental entirely.
How loud each partial is depends on the marimba, the mallets and the room, so
one fixed rule reads some recordings an octave or two high.

This reader starts from an average overtone shape measured on single-bar
recordings (data/overtone_shape.npy), reads the run, re-measures the shape from
the notes it just read, and repeats. The best path through the run is found
with dynamic programming, with a small cost for very wide leaps and for
striking the same bar twice in a row.
"""
import os
import numpy as np

LO, HI = 41, 96
N_NOTES = HI - LO + 1
BINS = np.arange(LO, 121)
FIRST, LAST = -1, 42          # semitones around the note covered by a shape
N_FFT = 16384
SHAPE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "overtone_shape.npy")


def _semitone_bins(sr):
    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
    centers = 440.0 * 2 ** ((BINS - 69) / 12)
    return [np.where((freqs >= c * 2 ** (-.45 / 12)) & (freqs <= c * 2 ** (.45 / 12)))[0] for c in centers]


def _spectrum(audio, sr, start, end, index):
    part = audio[max(int(start * sr), 0):int(end * sr)]
    if len(part) < 256:
        return np.zeros(len(BINS))
    mag = np.abs(np.fft.rfft(part * np.hanning(len(part)), N_FFT)) / len(part)
    return np.array([mag[i].max() if len(i) else 0.0 for i in index])


def attack_features(audio, sr, onsets):
    """What each stroke added on top of the bars still ringing, unit length."""
    index = _semitone_bins(sr)
    rows = []
    for i, t in enumerate(onsets):
        gap = onsets[i + 1] - t if i + 1 < len(onsets) else 1.0
        after = _spectrum(audio, sr, t + .004, t + max(.05, min(.07, gap - .003)), index)
        before = _spectrum(audio, sr, t - .080, t - .004, index) if t > .02 else 0.0
        row = np.sqrt(np.maximum(after - .6 * before, 0))
        rows.append(row / (np.linalg.norm(row) + 1e-9))
    return np.array(rows)


def _smooth(shapes, weight, width=10.0):
    notes = np.arange(N_NOTES)
    kernel = np.exp(-.5 * ((notes[:, None] - notes[None]) / width) ** 2)
    total = kernel @ weight
    return (kernel @ (shapes * weight[:, None])) / (total[:, None] + 1e-9), total


def _read(features, shapes, prior, leap_cost=.1):
    fit = np.zeros((len(features), N_NOTES))
    for n in range(N_NOTES):
        full = np.zeros(len(BINS))
        for d in range(FIRST, LAST + 1):
            if 0 <= n + d < len(BINS):
                full[n + d] = shapes[n, d - FIRST]
        fit[:, n] = features @ (full / (np.linalg.norm(full) + 1e-9))
        if shapes[n, -FIRST] > .25:   # this bar should show its fundamental
            fit[:, n] -= np.maximum(0, .15 - features[:, n])
    fit = fit + prior
    notes = np.arange(N_NOTES)
    leap = np.abs(notes[:, None] - notes[None])
    cost = leap_cost * (np.maximum(0, leap - 9) / 12 + .6 * (leap == 0))
    value, back = fit[0].copy(), []
    for row in fit[1:]:
        step = value[:, None] - cost
        back.append(step.argmax(0))
        value = step.max(0) + row
    path = [int(value.argmax())]
    for b in back[::-1]:
        path.append(int(b[path[-1]]))
    return np.array(path[::-1]), fit


def read_run(audio, sr, onsets, rounds=10):
    """Return one MIDI note per onset, plus how well each one fit (0 to 1)."""
    onsets = [float(t) for t in onsets]
    if not onsets:
        return [], []
    features = attack_features(audio, sr, onsets)
    start = np.load(SHAPE_PATH)
    shapes, prior = start, np.zeros(N_NOTES)
    pitch_class = (np.arange(N_NOTES) + LO) % 12
    for i in range(rounds):
        path, fit = _read(features, shapes, prior)
        total = np.zeros_like(start)
        count = np.bincount(path, minlength=N_NOTES).astype(float)
        for row, n in zip(features, path):
            for d in range(FIRST, LAST + 1):
                if 0 <= n + d < len(BINS):
                    total[n, d - FIRST] += row[n + d]
        if i >= 2:   # lean slightly toward notes this piece keeps using
            by_class = np.bincount(pitch_class, weights=count, minlength=12)
            use = (.5 * (count + 1) / (count.sum() + N_NOTES)
                   + .5 * (by_class[pitch_class] + 1) / (count.sum() + 12) / (N_NOTES / 12))
            prior = .03 * np.log(use / use.max()).clip(-4, 0)
        heard, weight = _smooth(total / np.maximum(count, 1)[:, None], count)
        trust = (weight / (weight + 4))[:, None]
        shapes = trust * heard + (1 - trust) * start
    return [int(n) + LO for n in path], [float(f) for f in fit[np.arange(len(path)), path]]
