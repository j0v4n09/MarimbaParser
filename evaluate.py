"""
Compare pitch models on a real recording without ground truth.

For every spectral-flux onset we take the strongest CQT bin 10–60 ms after
the attack as a model-free reference pitch, then report how often each
model's note at that onset agrees with it (exactly, or up to an octave),
plus the rhythm summary from the full app pipeline.

    .venv/bin/python evaluate.py audio/Broccoli.m4a best_model_v2.keras:0.93 best_model_v3.keras:0.9
"""

from __future__ import annotations

import collections
import contextlib
import io
import sys

import librosa
import numpy as np

from instrument import detect_percussion_onsets
from pitch_engines import detect_pitch_events
from predict import midi_to_name, notes_at_onsets, predict_probs
from preprocessing import cqt
from rhythm import analyze_rhythm
from utils import SR

HOP = 512


def cqt_reference(y: np.ndarray, sr: int, onsets: np.ndarray) -> dict[float, int]:
    """Pitch that rose at the attack, not the loudest bar still ringing."""
    from pitch_engines import attack_score, _cqt_magnitude
    C = _cqt_magnitude(y, sr)
    ref = {}
    for t in onsets:
        score, _rise = attack_score(C, float(t), sr)
        ref[float(t)] = int(np.argmax(score)) + 41
    return ref


def main(path: str, specs: list[str]) -> None:
    import tensorflow as tf

    y, sr = librosa.load(path, sr=SR)
    onsets = detect_percussion_onsets(y, sr)
    ref = cqt_reference(y, sr, onsets)
    hist = collections.Counter(midi_to_name(m) for m in ref.values())
    print(f"{path}: {len(y) / sr:.1f}s, {len(onsets)} flux onsets")
    print("CQT-peak pitch histogram:", hist.most_common(10))

    for spec in specs:
        name, _, th = spec.partition(":")
        th = float(th or 0.9)
        model = tf.keras.models.load_model(name)
        with contextlib.redirect_stdout(io.StringIO()):
            probs = predict_probs(path, model, align="center")
        by_on: dict[float, list[int]] = collections.defaultdict(list)
        for e in notes_at_onsets(probs, onsets, threshold=th):
            by_on[e["start"]].append(e["midi"])
        covered = len(by_on)
        exact = sum(1 for t, ms in by_on.items() if ref[t] in ms)
        octave = sum(1 for t, ms in by_on.items() if any((m - ref[t]) % 12 == 0 for m in ms))
        multi = sum(1 for ms in by_on.values() if len(ms) > 1)

        with contextlib.redirect_stdout(io.StringIO()):
            ev = detect_pitch_events("custom", path, model=model, audio=y, sr=sr, threshold=th)
            res = analyze_rhythm(audio=y, sr=sr, pitch_events=ev, instrument_mode="auto")
        q = res["quantized"] or []
        vals = collections.Counter(e["div_type"] for e in q)
        notes = collections.Counter(e["note"] for e in q if e["midi"] is not None)

        print(f"\n{name} @ {th}")
        print(f"  onsets with a note      {covered}/{len(onsets)}  (>1 note at {multi})")
        print(f"  agrees with CQT peak    exact {exact / max(1, covered):.0%}   "
              f"octave-equivalent {octave / max(1, covered):.0%}")
        print(f"  pipeline: {len(q)} hits, tempo {res['tempo']:.1f}, "
              f"16ths {vals.get('sixteenth', 0) / max(1, len(q)):.0%}")
        print(f"  top notes: {notes.most_common(8)}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2:])
