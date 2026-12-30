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
    detect_drum_onsets,
    detect_mallet_onsets,
    detect_percussion_onsets,
    drop_click_track,
    drop_leftover_clicks,
    drop_noise_onsets,
    recover_gap_strokes,
    drum_bands,
    is_snare_shot,
    strong_drum_evidence,
    voices_at_drum_onset,
)
from quantize import (
    estimate_grid,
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
             and c.get('instrument') == e.get('instrument')
             and e['start'] - c['start'] < (
                 0.030 if e.get('midi') is None else same_pitch_window
             )),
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
        if kept and 0 < t - float(kept[-1]['start']) < min_gap:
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


def snap_even_sixteenths(quantized, tempo, beat_times):
    """
    Put an even sixteenth take back on the sixteenth grid without dropping
    notes that landed a little off the slot. Only a second hit within 30 ms
    is treated as the same stroke.
    """
    if tempo is None or tempo <= 0 or beat_times is None or len(beat_times) == 0:
        return quantized
    step = 60.0 / float(tempo) / 4.0
    phase = float(beat_times[0])
    ordered = sorted(quantized, key=lambda e: (float(e['raw_start']), e.get('midi') or 0))
    occupied = {}
    snapped = []
    for event in ordered:
        item = dict(event)
        raw = float(item['raw_start'])
        slot = int(round((raw - phase) / step))
        # A loose sixteenth can round onto the previous slot. Move it forward
        # when that slot already holds a different stroke.
        if slot in occupied and abs(raw - occupied[slot]) > 0.03:
            for candidate in (slot + 1, slot - 1, slot + 2):
                if candidate not in occupied or abs(raw - occupied[candidate]) <= 0.03:
                    slot = candidate
                    break
        occupied.setdefault(slot, raw)
        item['snapped'] = phase + slot * step
        item['div_type'] = 'sixteenth'
        item['n_divs'] = 4
        item['span_beats'] = 1
        item['is_tuplet'] = False
        item['ratio'] = None
        item['note_value'] = 'sixteenth'
        beat_index = int(np.floor((item['snapped'] - phase) / (step * 4) + 1e-6))
        item['beat'] = beat_index + 1
        item['slot'] = int(round((item['snapped'] - (phase + beat_index * step * 4)) / step))
        snapped.append(item)
    snapped.sort(key=lambda e: (e['snapped'], e.get('raw_start', 0), e.get('midi') or 0))

    kept = []
    for item in snapped:
        twin = next(
            (
                prev for prev in reversed(kept)
                if prev.get('midi') == item.get('midi')
                and abs(float(item['raw_start']) - float(prev['raw_start'])) <= 0.03
            ),
            None,
        )
        if twin is not None:
            continue
        kept.append(item)
    return kept


def follow_even_run(quantized, tempo):
    """
    Count a steady sixteenth run stroke by stroke instead of against one fixed
    grid. A player drifts by a few BPM, and on a fixed grid that drift turns
    into rests that were never played.

    Returns (quantized, tempo), unchanged unless the take is one steady run.
    """
    unchanged = (quantized, tempo)
    if not quantized or not tempo or tempo <= 0:
        return unchanged
    times = []
    for t in sorted(float(e['raw_start']) for e in quantized):
        if not times or t - times[-1] > 0.03:
            times.append(t)
    if len(times) < 16:
        return unchanged
    gaps = np.diff(times)
    typical = float(np.median(gaps))
    if not 0.8 <= typical / (15.0 / float(tempo)) <= 1.25:
        return unchanged   # the strokes are not sixteenths at this tempo
    overall = float(np.mean(gaps[np.abs(gaps - typical) <= 0.35 * typical]))
    steps, pace = [0], overall
    for i, gap in enumerate(gaps):
        near = gaps[max(0, i - 6):i + 7]
        near = near[np.abs(near - typical) <= 0.35 * typical]
        if len(near) >= 4:
            pace = float(np.mean(near))   # onset times are coarse, a median jumps
        # a long rest is measured against the whole take, where a small error
        # in the local pace cannot add up to an extra sixteenth
        unit = pace if gap < 2.5 * pace else overall
        steps.append(steps[-1] + max(1, int(round(gap / unit))))
    ones = np.diff(steps) == 1
    if np.mean(ones) < 0.88 or np.mean(np.abs(gaps[ones] / typical - 1) <= 0.3) < 0.88:
        return unchanged

    # every slot is equally busy in a run, so the grid's phase is a guess;
    # start the run on the beat
    played = 15.0 * steps[-1] / (times[-1] - times[0])
    step = 15.0 / played
    out = []
    for event in quantized:
        item = dict(event)
        k = steps[int(np.argmin(np.abs(np.asarray(times) - float(item['raw_start']))))]
        item.update(
            snapped=times[0] + k * step, beat=k // 4 + 1, slot=k % 4, n_divs=4,
            span_beats=1, div_type='sixteenth', note_value='sixteenth',
            ratio=None, is_tuplet=False,
        )
        out.append(item)
    out.sort(key=lambda e: (e['snapped'], e.get('midi') or 0))
    return out, played


def snap_minority_to_sixteenths(quantized, tempo, beat_times):
    """
    When nearly every stroke already sits on a 16th grid, a couple of late
    or doubled hits should not rewrite those beats as 32nds or sextuplets.
    """
    if tempo is None or tempo <= 0 or beat_times is None or len(beat_times) == 0:
        return quantized
    step = 60.0 / float(tempo) / 4.0
    phase = float(beat_times[0])
    buckets = {}
    for event in quantized:
        item = dict(event)
        slot = int(round((float(item['raw_start']) - phase) / step))
        buckets.setdefault(slot, []).append(item)

    snapped = []
    for slot, group in buckets.items():
        grid = phase + slot * step
        group.sort(key=lambda e: abs(float(e['raw_start']) - grid))
        kept = []
        for item in group:
            same = next((k for k in kept if k.get('midi') == item.get('midi')), None)
            if same is not None:
                continue
            # Two different pitches this close are one chord. A later pitch
            # on the same 16th is the hit that missed the slot.
            if kept and abs(float(item['raw_start']) - float(kept[0]['raw_start'])) > 0.03:
                continue
            item['snapped'] = grid
            item['div_type'] = 'sixteenth'
            item['n_divs'] = 4
            item['span_beats'] = 1
            item['is_tuplet'] = False
            item['ratio'] = None
            item['note_value'] = 'sixteenth'
            beat_index = int(np.floor((grid - phase) / (step * 4) + 1e-6))
            item['beat'] = beat_index + 1
            item['slot'] = int(round((grid - (phase + beat_index * step * 4)) / step))
            kept.append(item)
        snapped.extend(kept)
    snapped.sort(key=lambda e: (e['snapped'], e.get('midi') or 0))
    return snapped


def snap_drumline_grid(quantized, tempo):
    """
    Put a drumline take on a sixteenth grid anchored at the first stroke.

    A beat stays on sixteenths unless one voice really has two attacks inside
    that beat closer than a sixteenth. Mixed voices a few dozen milliseconds
    apart should not rewrite the bar as 32nds.
    """
    if not quantized or tempo is None or tempo <= 0:
        return quantized
    beat_dur = 60.0 / float(tempo)
    sixteenth = beat_dur / 4.0
    thirtysecond = beat_dur / 8.0
    phase = min(float(e['raw_start']) for e in quantized)

    by_voice = {}
    for event in quantized:
        by_voice.setdefault(event.get('instrument') or 'snare', []).append(float(event['raw_start']))
    thirty_beats = set()
    for times in by_voice.values():
        times = sorted(times)
        for a, b in zip(times, times[1:]):
            if 0.030 < b - a <= 0.72 * sixteenth:
                thirty_beats.add(int(np.floor((a - phase) / beat_dur + 1e-6)))
                thirty_beats.add(int(np.floor((b - phase) / beat_dur + 1e-6)))

    # The sixteenth snap keeps mixed battery voices from turning a bar into
    # 32nds. A beat the quantizer already heard as a tuplet stays on that
    # tuplet grid, otherwise a quintuplet or triplet lands on a sixteenth.
    tuplet_divs = {}
    for event in quantized:
        n_divs = int(event.get('n_divs') or 0)
        if event.get('is_tuplet') and n_divs in (3, 5, 6, 7, 9, 12) and int(event.get('span_beats') or 1) == 1:
            raw = float(event['raw_start'])
            beat_index = int(np.floor((raw - phase) / beat_dur + 1e-6))
            tuplet_divs[beat_index] = max(tuplet_divs.get(beat_index, 0), n_divs)

    # A ratio such as 5:2 is five notes in two beats. Snapping that span to
    # sixteenths turns it back into ordinary notes. 4:3 is the same spacing
    # as dotted eighths, so that ratio stays on the straight grid.
    straight_steps = (2.0, 1.5, 1.0, 0.75, 0.5, 1.0 / 3.0, 0.25, 1.0 / 6.0, 0.125)
    ratio_groups = {}
    for event in quantized:
        span = int(event.get('span_beats') or 1)
        n_divs = int(event.get('n_divs') or 0)
        if not event.get('is_tuplet') or span <= 1 or n_divs <= 1:
            continue
        step_beats = span / float(n_divs)
        if any(abs(step_beats - straight) <= 0.02 for straight in straight_steps):
            continue
        key = (int(event.get('beat') or 0), n_divs, span)
        ratio_groups.setdefault(key, []).append(event)

    ratio_snap = {}
    for (_beat, n_divs, span), group in ratio_groups.items():
        step = span * beat_dur / float(n_divs)
        slot0 = [e for e in group if int(e.get('slot') or 0) == 0]
        if slot0:
            anchor_raw = float(slot0[0]['raw_start'])
        else:
            first = min(group, key=lambda e: float(e['raw_start']))
            anchor_raw = float(first['raw_start']) - int(first.get('slot') or 0) * step
        anchor_beat = int(round((anchor_raw - phase) / beat_dur))
        anchor_time = phase + anchor_beat * beat_dur
        for event in group:
            slot = int(event.get('slot') or 0)
            ratio_snap[id(event)] = {
                'snapped': anchor_time + slot * step,
                'beat': anchor_beat + 1,
                'slot': slot,
                'n_divs': n_divs,
                'span_beats': span,
                'div_type': event.get('div_type') or f'{n_divs}:{span}',
            }

    snapped = []
    for event in quantized:
        kept_ratio = ratio_snap.get(id(event))
        if kept_ratio:
            item = dict(event)
            item['snapped'] = kept_ratio['snapped']
            item['beat'] = kept_ratio['beat']
            item['slot'] = kept_ratio['slot']
            item['n_divs'] = kept_ratio['n_divs']
            item['span_beats'] = kept_ratio['span_beats']
            item['div_type'] = kept_ratio['div_type']
            item['note_value'] = kept_ratio['div_type']
            item['is_tuplet'] = True
            item['ratio'] = kept_ratio['div_type']
            snapped.append(item)
            continue
        item = dict(event)
        raw = float(item['raw_start'])
        beat_index = int(np.floor((raw - phase) / beat_dur + 1e-6))
        use_32 = beat_index in thirty_beats
        tuplet_n = None if use_32 else tuplet_divs.get(beat_index)
        if tuplet_n:
            step = beat_dur / float(tuplet_n)
            n_divs = tuplet_n
        else:
            step = thirtysecond if use_32 else sixteenth
            n_divs = 8 if use_32 else 4
        slot_from_phase = int(round((raw - phase) / step))
        snapped_time = phase + slot_from_phase * step
        beat_index = int(np.floor((snapped_time - phase) / beat_dur + 1e-6))
        slot = int(round((snapped_time - (phase + beat_index * beat_dur)) / step))
        if slot >= n_divs:
            beat_index += 1
            slot = 0
        item['snapped'] = snapped_time
        item['beat'] = beat_index + 1
        item['slot'] = slot
        item['n_divs'] = n_divs
        item['span_beats'] = 1
        if tuplet_n and beat_index not in thirty_beats:
            item['div_type'] = {
                3: 'triplet 8th',
                5: 'quintuplet',
                6: 'triplet 16th',
                7: 'septuplet',
                9: '9-let',
                12: 'triplet 16th',
            }.get(n_divs, f'{n_divs}-let')
            item['note_value'] = item['div_type']
            item['is_tuplet'] = True
            item['ratio'] = None
        else:
            item['div_type'] = '32nd' if use_32 else 'sixteenth'
            item['note_value'] = '32nd' if use_32 else 'sixteenth'
            item['is_tuplet'] = False
            item['ratio'] = None
        snapped.append(item)
    snapped.sort(key=lambda e: (e['snapped'], e.get('raw_start', 0), e.get('instrument') or ''))
    return snapped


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

    if not use_percussion_onsets:
        perc_onsets = np.array([])
    elif instrument_mode == 'drumline':
        perc_onsets = detect_drum_onsets(audio, sr)
    else:
        # Marimba strokes, including the soft ones the drum flux gate drops.
        perc_onsets = detect_mallet_onsets(audio, sr)
        if instrument_mode == 'auto':
            drum_onsets = detect_drum_onsets(audio, sr)
            if len(drum_onsets):
                bands = drum_bands(audio, sr)
                strong = sum(
                    1 for t in drum_onsets
                    if strong_drum_evidence(audio, sr, float(t), bands)
                )
                if strong / len(drum_onsets) >= 0.35:
                    instrument_mode = 'drumline'
                    perc_onsets = drum_onsets
                    pitch_events = None
    if instrument_mode == 'drumline' and len(perc_onsets):
        click_tempo = tempo
        if click_tempo is None:
            click_tempo, _ = estimate_grid(
                perc_onsets, duration=len(audio) / float(sr),
            )
        raw_drum_onsets = perc_onsets
        perc_onsets = drop_click_track(audio, sr, perc_onsets, click_tempo)
        perc_onsets = drop_noise_onsets(audio, sr, perc_onsets)
        perc_onsets = drop_leftover_clicks(audio, sr, perc_onsets, raw_drum_onsets, click_tempo)
        perc_onsets = recover_gap_strokes(audio, sr, perc_onsets, click_tempo)
    if pitch_events:
        pitch_times = []
        for ev in pitch_events:
            pitch_times.append(float(ev['start'] if isinstance(ev, dict) else ev[0]))
        if pitch_times:
            perc_onsets = np.unique(np.concatenate([
                np.asarray(perc_onsets, dtype=float),
                np.asarray(pitch_times, dtype=float),
            ]))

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

    if instrument_mode in ('drumline', 'auto'):
        bands = drum_bands(audio, sr)
        drum_take = instrument_mode == 'drumline'
        if instrument_mode == 'auto' and annotated:
            strong = sum(
                1 for ev in annotated
                if strong_drum_evidence(audio, sr, float(ev['start']), bands)
            )
            # A marimba take can throw a few drum-like attacks. A battery
            # recording lights this test on most strokes, even when the pitch
            # model invents notes for the drum heads.
            drum_take = strong / len(annotated) >= 0.35
        if drum_take:
            voiced = []
            for ev in annotated:
                for voice in voices_at_drum_onset(audio, sr, float(ev['start']), bands):
                    item = dict(ev)
                    item['instrument'] = voice
                    item['midi'] = None
                    item['confidence'] = max(float(ev.get('confidence') or 0.5), 0.7)
                    if voice == 'snare' and is_snare_shot(audio, sr, float(ev['start'])):
                        item['articulation'] = 'shot'
                    voiced.append(item)
            annotated = voiced

    # joint tempo + phase estimation, then tuplet-aware quantization;
    # the grid is fitted against sharp flux onsets when available — they
    # carry much cleaner timing than pitch-model event starts
    quantized, detected_tempo, beat_times = quantize_events_with_tuplets(
        annotated, audio, sr, tempo=tempo,
        grid_onsets=perc_onsets if len(perc_onsets) else None,
    )
    sixteenth_share = 0.0
    if quantized:
        sixteenth_share = sum(e.get('div_type') == 'sixteenth' for e in quantized) / len(quantized)
    even_sixteenths = False
    if detected_tempo and perc_onsets is not None and len(perc_onsets) >= 8:
        gaps = np.diff(np.sort(np.asarray(perc_onsets, dtype=float)))
        step = 60.0 / float(detected_tempo) / 4.0
        if len(gaps) and step > 0:
            # Median alone is not enough: a mixed eighth-and-sixteenth take
            # can still have a median near the sixteenth step. Require most
            # gaps to sit on that step before rewriting the grid.
            near = float(np.mean(np.abs(gaps - step) <= 0.18 * step))
            short = float(np.mean(gaps < 0.70 * step))
            even_sixteenths = near >= 0.80 and short < 0.08
    if instrument_mode == 'drumline' and quantized:
        quantized = snap_drumline_grid(quantized, detected_tempo)
    elif (
        instrument_mode != 'drumline'
        and quantized
        and sixteenth_share >= 0.88
    ):
        quantized = snap_minority_to_sixteenths(quantized, detected_tempo, beat_times)
    elif instrument_mode != 'drumline' and quantized and even_sixteenths:
        quantized = snap_even_sixteenths(quantized, detected_tempo, beat_times)
    if instrument_mode != 'drumline' and quantized:
        quantized, played_tempo = follow_even_run(quantized, detected_tempo)
        if tempo is None:
            detected_tempo = played_tempo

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
