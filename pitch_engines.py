"""
Pitch backends used by the transcription pipeline.

  custom       — our CNN-GRU model, onset-conditioned readout
  basic_pitch  — Spotify Basic Pitch (ONNX), joint onset + pitch
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from utils import SR

ENGINES = ("custom", "basic_pitch")

_BP_MODEL = None


def _basic_pitch_model_path() -> Path:
    """Prefer the ONNX weights — the TF SavedModel is incompatible with TF 2.21."""
    import basic_pitch
    root = Path(basic_pitch.__file__).resolve().parent
    onnx = root / "saved_models" / "icassp_2022" / "nmp.onnx"
    if onnx.exists():
        return onnx
    from basic_pitch import ICASSP_2022_MODEL_PATH
    return Path(str(ICASSP_2022_MODEL_PATH))


def predict_basic_pitch(wav_path: str, threshold: float = 0.5) -> list[dict]:
    """
    Run Spotify Basic Pitch and return pitch events
    `{start, end, midi}` compatible with the rhythm pipeline.

    `threshold` (0–1) is mapped onto Basic Pitch's onset/frame thresholds.
    """
    from basic_pitch.inference import predict

    # Basic Pitch defaults: onset=0.5, frame=0.3. Scale both with the UI knob.
    onset_th = float(np.clip(threshold, 0.2, 0.9))
    frame_th = float(np.clip(threshold * 0.6, 0.1, 0.7))

    _, _, note_events = predict(
        wav_path,
        model_or_model_path=_basic_pitch_model_path(),
        onset_threshold=onset_th,
        frame_threshold=frame_th,
        minimum_note_length=30.0,  # ms — keep short marimba attacks
    )

    events = []
    for start, end, midi, _amp, *_rest in note_events:
        events.append({
            'start': float(start),
            'end': float(max(end, start + 0.02)),
            'midi': int(midi),
        })
    events.sort(key=lambda e: e['start'])
    return events


def predict_custom(
    wav_path: str,
    model,
    audio: np.ndarray,
    sr: int = SR,
    threshold: float = 0.93,
) -> list[dict]:
    """Onset-first readout through our trained CNN-GRU model."""
    from predict import (
        predict_probs, sequence_from_probs, notes_at_onsets,
        fallback_events, consolidate_notes, merge_short_gaps,
    )
    from instrument import detect_percussion_onsets

    perc_onsets = detect_percussion_onsets(audio, sr)
    probs = predict_probs(wav_path, model, n_frames=15)
    pitch_events = notes_at_onsets(probs, perc_onsets, threshold=threshold)

    seq = sequence_from_probs(probs, threshold)
    old = consolidate_notes(seq, min_duration=0.03)
    old = merge_short_gaps(old, max_gap=0.05)
    pitch_events += [
        e if isinstance(e, dict)
        else {'start': float(e[0]), 'end': float(e[1]), 'midi': e[2]}
        for e in fallback_events(old, perc_onsets)
    ]
    pitch_events.sort(key=lambda e: e['start'])
    return clean_pitch_events(pitch_events)


def clean_pitch_events(events, chord_window=0.04):
    """
    Drop the pitch mistakes that survive a high threshold on real marimba takes:

    - a weaker copy an octave (or two) below a note struck at the same time
    - an isolated low note far under the surrounding register, with no
      neighbour near its own pitch

    Real octave writing is kept when the lower note is at least as strong
    as the upper one.
    """
    if not events:
        return events

    pitched = []
    other = []
    for ev in events:
        e = dict(ev) if isinstance(ev, dict) else {
            'start': float(ev[0]), 'end': float(ev[1]),
            'midi': ev[2] if len(ev) > 2 else None,
        }
        if e.get('midi') is None:
            other.append(e)
        else:
            pitched.append(e)
    if not pitched:
        return events

    pitched.sort(key=lambda e: e['start'])
    clusters = []
    cur = [pitched[0]]
    for e in pitched[1:]:
        if e['start'] - cur[0]['start'] <= chord_window:
            cur.append(e)
        else:
            clusters.append(cur)
            cur = [e]
    clusters.append(cur)

    kept = []
    for cluster in clusters:
        best = {}
        for e in cluster:
            midi = int(e['midi'])
            prev = best.get(midi)
            if prev is None or e.get('peak', 0) >= prev.get('peak', 0):
                best[midi] = e
        drop = set()
        for midi, low in best.items():
            for interval in (12, 24):
                high = best.get(midi + interval)
                if high is None:
                    continue
                low_peak = low.get('peak')
                high_peak = high.get('peak')
                if low_peak is None or high_peak is None:
                    # no confidence: a low ghost under the written register
                    if midi < 52:
                        drop.add(midi)
                elif low_peak < high_peak:
                    drop.add(midi)
            # semitone smear: keep the stronger of two adjacent keys
            neighbor = best.get(midi + 1)
            if neighbor is not None:
                if low.get('peak', 0) < neighbor.get('peak', 0):
                    drop.add(midi)
                elif neighbor.get('peak', 0) < low.get('peak', 0):
                    drop.add(midi + 1)
        kept.extend(e for midi, e in best.items() if midi not in drop)

    kept.sort(key=lambda e: e['start'])
    filtered = []
    for i, e in enumerate(kept):
        midi = int(e['midi'])
        window = kept[max(0, i - 6):i] + kept[i + 1:i + 7]
        if midi < 52 and window:
            median = float(np.median([n['midi'] for n in window]))
            # Nearby low ghosts otherwise protect each other from an
            # isolation check, so judge only against the local register.
            if median - midi >= 16:
                continue
        filtered.append(e)

    out = other + filtered
    out.sort(key=lambda e: e['start'])
    return out


def detect_pitch_events(
    engine: str,
    wav_path: str,
    *,
    model=None,
    audio: np.ndarray | None = None,
    sr: int = SR,
    threshold: float = 0.93,
) -> list[dict]:
    """Dispatch to the chosen pitch backend."""
    engine = (engine or "custom").lower().strip()
    if engine not in ENGINES:
        raise ValueError(f"unknown pitch engine {engine!r}; choose from {ENGINES}")

    if engine == "basic_pitch":
        # Basic Pitch's confidence scale is different; map 0.93 → ~0.5
        bp_th = 0.3 + 0.5 * ((threshold - 0.5) / 0.5) if threshold > 0.5 else threshold
        bp_th = float(np.clip(bp_th, 0.25, 0.8))
        return clean_pitch_events(predict_basic_pitch(wav_path, threshold=bp_th))

    if model is None or audio is None:
        raise ValueError("custom engine requires model and audio")
    return predict_custom(wav_path, model, audio, sr=sr, threshold=threshold)
