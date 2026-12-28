"""
Rhythm detection pipeline.

Combines:
  1. Onset collection (pitch events and/or percussion onsets)
  2. Instrument classification (marimba / snare / bass / quads)
  3. Tempo + beat tracking
  4. Tuplet / ratio quantization (9-lets, 4:3, 5:3, …)

Usage:
    from rhythm import analyze_rhythm
    result = analyze_rhythm('audio/clip.m4a', pitch_events=events)
"""

from __future__ import annotations

import librosa
import numpy as np

from utils import SR
from instrument import (
    classify_events,
    detect_percussion_onsets,
)
from quantize import (
    quantize_events_with_tuplets,
    print_quantized,
)


def snap_to_flux_onsets(pitch_events, perc_onsets, back_window=None,
                        fwd_window=0.03):
    """
    Align pitch-event starts to spectral-flux onsets.

    The pitch model's onset times LAG the physical attack (frame smoothing +
    threshold crossing happen after it) by a variable 20-90 ms, while flux
    onsets are sharp. So snapping is asymmetric: look backward generously,
    forward barely at all. Two timing bases in one onset list otherwise read
    as ghost subdivisions.
    """
    if len(perc_onsets) == 0:
        return pitch_events
    perc = np.sort(np.asarray(perc_onsets, dtype=float))
    if back_window is None:
        # stay under the typical real note spacing so we never grab the
        # previous note's attack
        med_ioi = float(np.median(np.diff(perc))) if len(perc) > 1 else 0.12
        back_window = min(0.09, 0.8 * med_ioi)

    snapped = []
    for ev in pitch_events:
        if isinstance(ev, dict):
            e = dict(ev)
        else:
            e = {'start': float(ev[0]), 'end': float(ev[1]),
                 'midi': ev[2] if len(ev) > 2 else None}
        i = np.searchsorted(perc, e['start'])
        best = None
        for j in (i - 1, i):
            if not (0 <= j < len(perc)):
                continue
            delta = e['start'] - perc[j]   # >0 → flux onset is earlier
            if -fwd_window <= delta <= back_window:
                if best is None or abs(delta) < abs(e['start'] - best):
                    best = float(perc[j])
        if best is not None:
            e['start'] = best
            e['end'] = max(e['end'], best + 0.02)
        snapped.append(e)
    return snapped


def split_restrikes(pitch_events, perc_onsets, min_gap=0.07):
    """
    Fast repeated same-pitch strokes show up in the pitch model as ONE long
    activation, but the percussion onset detector catches each attack.
    Split pitch events at interior percussion onsets → repeated notes.

    Returns (split_events, leftover_perc_onsets).
    """
    events = []
    for ev in pitch_events:
        if isinstance(ev, dict):
            events.append(dict(ev))
        else:
            start, end = float(ev[0]), float(ev[1])
            midi = ev[2] if len(ev) > 2 else None
            events.append({'start': start, 'end': end, 'midi': midi})
    events.sort(key=lambda e: e['start'])

    leftover = []
    for t in perc_onsets:
        t = float(t)
        # near an existing attack → same stroke, nothing to do
        if any(abs(t - e['start']) < min_gap for e in events):
            continue
        # inside a ringing note → restrike: split the note at t
        hosts = [
            e for e in events
            if e['start'] + min_gap <= t < e['end'] - 0.01
        ]
        if hosts:
            for e in hosts:
                tail = dict(e)
                tail['start'] = t
                e['end'] = t
                events.append(tail)
            events.sort(key=lambda e: e['start'])
        else:
            leftover.append(t)

    return events, leftover


def dedupe_and_cluster(events, chord_window=0.04, same_pitch_window=0.07):
    """
    Clean the assembled onset stream before quantization:

    - same pitch re-appearing within `same_pitch_window` is detector jitter,
      not a playable restrike → keep one event
    - different pitches within `chord_window` are a chord smeared by mallet
      timing → align them to one onset time, so the quantizer isn't forced
      onto a 32nd grid just to give each its own slot
    """
    if not events:
        return events
    events = sorted((dict(e) for e in events), key=lambda e: e['start'])

    cleaned = []
    for e in events:
        dup = next(
            (c for c in reversed(cleaned)
             if c.get('midi') == e.get('midi')
             and e['start'] - c['start'] < same_pitch_window),
            None,
        )
        if dup is not None:
            dup['end'] = max(dup['end'], e['end'])
            continue
        cleaned.append(e)

    # greedy chord clustering: anchor on the first onset of each cluster
    clustered = []
    cluster = []
    for e in cleaned:
        if cluster and e['start'] - cluster[0]['start'] >= chord_window:
            clustered.append(cluster)
            cluster = []
        cluster.append(e)
    if cluster:
        clustered.append(cluster)

    out = []
    for cluster in clustered:
        anchor = cluster[0]['start']
        for e in cluster:
            e['end'] = max(e['end'], anchor + (e['end'] - e['start']))
            e['start'] = anchor
            out.append(e)
    return out


def drop_subdivision_ghosts(events, perc_onsets, near=0.035):
    """
    Drop a pitch event that missed every flux onset when it lands inside
    a step the onset detector already marked. Keep it when it fills a
    hole of about one prevailing step, so a missed soft attack survives.
    """
    if not events or len(perc_onsets) < 4:
        return events
    perc = np.sort(np.asarray(perc_onsets, dtype=float))
    gaps = np.diff(perc)
    med = float(np.median(gaps)) if len(gaps) else 0.12
    min_gap = 0.62 * med
    kept = []
    for e in events:
        t = float(e['start'])
        dist = float(np.min(np.abs(perc - t)))
        if dist <= near:
            kept.append(e)
            continue
        if kept and t - float(kept[-1]['start']) < min_gap:
            continue
        kept.append(e)
    return kept


def merge_onsets(pitch_events, perc_onsets, min_gap=0.03):
    """
    Union pitch-model onsets with percussion onsets.
    Pitch events win when two hits fall within `min_gap` (keep MIDI).
    """
    merged = []

    pitch_list = []
    if pitch_events:
        for ev in pitch_events:
            if isinstance(ev, dict):
                pitch_list.append(ev)
            else:
                start, end = float(ev[0]), float(ev[1])
                midi = ev[2] if len(ev) > 2 else None
                pitch_list.append({'start': start, 'end': end, 'midi': midi})

    used_perc = set()
    for p in pitch_list:
        merged.append(dict(p))

    for i, t in enumerate(perc_onsets):
        t = float(t)
        if any(abs(t - m['start']) < min_gap for m in merged):
            used_perc.add(i)
            continue
        merged.append({'start': t, 'end': t, 'midi': None})
        used_perc.add(i)

    merged.sort(key=lambda e: e['start'])
    return merged


def analyze_rhythm(
    wav_path: str = None,
    pitch_events=None,
    tempo=None,
    use_percussion_onsets: bool = True,
    instrument_mode: str = 'auto',
    audio=None,
    sr: int = SR,
):
    """
    Run the full rhythm pipeline on an audio file (or preloaded array).

    instrument_mode:
      'marimba'  — pitch only, bias classifier to marimba
      'drumline' — percussion onsets only (snare / bass / quads)
      'auto'     — merge pitch events + percussion onsets
    """
    if audio is None:
        if not wav_path:
            raise ValueError("Provide wav_path or audio")
        audio, sr = librosa.load(wav_path, sr=SR)

    perc_onsets = (
        detect_percussion_onsets(audio, sr)
        if use_percussion_onsets
        else np.array([])
    )

    if instrument_mode == 'drumline' or not pitch_events:
        raw = [{'start': float(t), 'end': float(t), 'midi': None} for t in perc_onsets]
        if pitch_events:
            raw = merge_onsets(pitch_events, perc_onsets)
    else:
        # one timing base: align pitch-event starts to sharp flux onsets,
        # then treat onsets inside ringing notes as restrikes of that pitch
        aligned = snap_to_flux_onsets(pitch_events, perc_onsets)
        raw, leftover = split_restrikes(aligned, perc_onsets)
        if instrument_mode == 'auto':
            # remaining onsets are genuine unpitched hits
            raw = merge_onsets(raw, leftover)
        # marimba mode: drop leftovers (stick clicks / noise, no pitch info)
    raw = dedupe_and_cluster(raw)
    raw = drop_subdivision_ghosts(raw, perc_onsets)

    if not raw:
        print("No onsets detected")
        return {
            'events': [],
            'quantized': None,
            'tempo': tempo or 120.0,
            'beat_times': np.array([]),
            'instruments': {},
        }

    # instrument labels
    force_marimba = instrument_mode == 'marimba'
    annotated = []
    for ev in classify_events(
        [(e['start'], e['end'], e.get('midi')) for e in raw],
        audio,
        sr,
        allow_marimba=instrument_mode != 'drumline',
    ):
        if force_marimba and ev.get('midi') is not None:
            ev['instrument'] = 'marimba'
            ev['confidence'] = max(ev.get('confidence', 0.5), 0.7)
        annotated.append(ev)

    # joint tempo + phase estimation, then tuplet-aware quantization;
    # the grid is fitted against sharp flux onsets when available — they
    # carry much cleaner timing than pitch-model event starts
    quantized, detected_tempo, beat_times = quantize_events_with_tuplets(
        annotated, audio, sr, tempo=tempo,
        grid_onsets=perc_onsets if len(perc_onsets) else None,
    )

    # instrument summary
    counts = {}
    for e in annotated:
        counts[e['instrument']] = counts.get(e['instrument'], 0) + 1

    return {
        'events': annotated,
        'quantized': quantized,
        'tempo': detected_tempo,
        'beat_times': beat_times,
        'instruments': counts,
    }


def print_rhythm_report(result):
    """Pretty-print instrument mix + quantized grid."""
    print("\nInstrument mix:")
    for name, n in sorted(result['instruments'].items(), key=lambda x: -x[1]):
        print(f"  {name:<10} {n}")

    if result['quantized']:
        print_quantized(result['quantized'], result['tempo'])
    else:
        print(f"\nTempo: {result['tempo']:.1f} BPM (no quantized grid)")
