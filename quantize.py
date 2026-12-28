"""
Tempo detection + tuplet-aware quantization.

Supports:
  - Straight grids (8ths, 16ths, 32nds)
  - Equal N-lets in one beat (triplets, 5-, 7-, 9-lets, …)
  - Ratio tuplets spanning M beats (4:3, 5:3, 5:2, 7:4, …)
"""

from __future__ import annotations

import math

import numpy as np
import librosa

from utils import midi_to_name, SR, HOP_LENGTH


# (n_slots, span_beats, label, is_tuplet)
# n_slots equal divisions across `span_beats` quarter-note beats
GRID_CANDIDATES = [
    # single-beat straight
    (1,  1, 'quarter',       False),
    (2,  1, 'eighth',        False),
    (4,  1, 'sixteenth',     False),
    (8,  1, '32nd',          False),
    # single-beat tuplets / N-lets
    (3,  1, 'triplet 8th',   True),
    (5,  1, 'quintuplet',    True),
    (6,  1, 'sextuplet',     True),
    (7,  1, 'septuplet',     True),
    (9,  1, '9-let',         True),
    (12, 1, 'triplet 16th',  True),
    # multi-beat ratio tuplets  n:m  → n notes in time of m beats
    (4,  3, '4:3',           True),
    (5,  3, '5:3',           True),
    (5,  2, '5:2',           True),
    (5,  4, '5:4',           True),
    (7,  2, '7:2',           True),
    (7,  4, '7:4',           True),
    (8,  3, '8:3',           True),
    (9,  2, '9:2',           True),
    (9,  4, '9:4',           True),
]

# complexity prior — prefer simpler explanations when fit is similar
COMPLEXITY_PENALTY = {
    False: 1.00,   # straight
    True:  1.25,   # any tuplet (stronger — don't steal straight 16ths)
}

# beat subdivisions that count as "straight" rhythm (not ratio tuplets)
STRAIGHT_DIVS_PER_BEAT = (1, 2, 3, 4, 6, 8)


# subdivisions considered when scoring tempo/phase fit
# (divisions per beat, complexity penalty in seconds)
_FIT_SUBDIVISIONS = (
    (1, 0.0000),
    (2, 0.0004),
    (4, 0.0008),
    (3, 0.0020),
    (6, 0.0026),
    (8, 0.0026),
    (5, 0.0030),
    (7, 0.0034),
    (9, 0.0038),
)


def _tempo_candidates(onsets):
    """Candidate BPMs from inter-onset intervals + a coarse sweep."""
    cands = set(np.arange(60.0, 201.0, 2.0))
    onsets = np.sort(np.asarray(onsets, dtype=float))
    intervals = np.diff(onsets)
    intervals = intervals[(intervals > 0.06) & (intervals < 3.0)]
    for interval in intervals:
        for mult in (0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
            bpm = 60.0 / (interval * mult)
            if 40 <= bpm <= 240:
                cands.add(round(bpm * 2) / 2)  # 0.5 BPM resolution
    return sorted(cands)


def _pen_scale(beat_dur):
    """
    Scale subdivision penalties by beat rate (reference: 120 BPM).

    At fast tempos the composite grid gets dense in absolute time, so a
    constant penalty lets exotic subdivisions overfit noise; make them
    proportionally pricier as the beat shrinks.
    """
    return 0.5 / beat_dur


def _best_residuals(onsets, tempo, phase):
    """Signed residual (sec) to each onset's best subdivision slot."""
    beat_dur = 60.0 / tempo
    scale = _pen_scale(beat_dur)
    pos = (np.asarray(onsets, dtype=float) - phase) / beat_dur
    best_err = np.full(pos.shape, np.inf)
    best_resid = np.zeros(pos.shape)
    for n, pen in _FIT_SUBDIVISIONS:
        r = (pos * n - np.round(pos * n)) / n * beat_dur
        d = np.abs(r) + pen * scale
        better = d < best_err
        best_err[better] = d[better]
        best_resid[better] = r[better]
    return best_resid


def _median_ioi(onsets):
    intervals = np.diff(np.sort(np.asarray(onsets, dtype=float)))
    intervals = intervals[(intervals > 0.06) & (intervals < 3.0)]
    return float(np.median(intervals)) if len(intervals) else None


def _score_tempo_phase(onsets, tempo, n_phases=48, med_ioi=None):
    """
    Best (score, phase) for one tempo.

    Coarse phase scan (simple subdivisions ONLY — exotic tuplet grids fit
    any phase and corrupt the scan), then refinement via median residual so
    all tempos are compared at their optimal phase, then a final score
    using the full subdivision set.
    """
    beat_dur = 60.0 / tempo
    onsets = np.asarray(onsets, dtype=float)
    phases = np.linspace(0.0, beat_dur, n_phases, endpoint=False)

    # phase scan pens are deliberately steep: they make the scan prefer the
    # phase where onsets sit on beats/8ths rather than any 16th-shifted copy
    scan_pens = ((1, 0.000), (2, 0.002), (3, 0.004), (4, 0.006))
    f = ((onsets[None, :] - phases[:, None]) / beat_dur) % 1.0
    err = np.full(f.shape, np.inf)
    for n, pen in scan_pens:
        d = np.abs(f * n - np.round(f * n)) / n * beat_dur + pen
        err = np.minimum(err, d)
    phase = float(phases[int(np.argmin(err.mean(axis=1)))])

    # refine phase to its local optimum
    for _ in range(2):
        resid = _best_residuals(onsets, tempo, phase)
        shift = float(np.median(resid))
        if abs(shift) < 1e-5:
            break
        phase += shift

    # Straight-16th passages fit a grid shifted by any 16th slot equally
    # well, so the scan+refinement can anchor the downbeat one slot early.
    # Only the full subdivision vocabulary (tuplets on true beats) breaks
    # that tie: score slot-shifted copies of the refined phase and keep the
    # best. Canonical order + strict `<` so ties resolve to the refined one.
    def _full_score(ph):
        scale = _pen_scale(beat_dur)
        frac = ((onsets - ph) / beat_dur) % 1.0
        err = np.full(frac.shape, np.inf)
        best_frac = np.zeros(frac.shape)
        best_n = np.zeros(frac.shape, dtype=int)
        for n, pen in _FIT_SUBDIVISIONS:
            d = np.abs(frac * n - np.round(frac * n)) / n * beat_dur + pen * scale
            better = d < err
            err[better] = d[better]
            best_frac[better] = (np.round(frac[better] * n) / n) % 1.0
            best_n[better] = n

        # smooth prior toward typical tempos; resolves octave ambiguity
        # (quarters at 120 vs halves at 240 fit onsets identically)
        s = float(err.mean()) + abs(math.log2(tempo / 115.0)) * 0.002

        # the dominant note spacing should relate to the beat by a power of
        # two; penalizes 'dotted' readings (quarters as dotted-8ths at 1.5x)
        if med_ioi:
            r = math.log2(beat_dur / med_ioi)
            s += 0.002 * abs(r - round(r))

        # rhythm-vocabulary penalty: real music is mostly straight
        # subdivisions; a wrong tempo needs exotic (5/7/9) slots for a large
        # fraction of onsets (e.g. 16ths read as quintuplets at 4/5 tempo)
        exotic = float(np.isin(best_n, (5, 7, 9)).mean())
        s += 0.004 * exotic

        distinct = len(set(np.round(best_frac, 4)))
        s += 0.003 * distinct / len(onsets)
        return s

    score, best_phase = np.inf, phase
    for shift in (0.0, 0.5, 0.25, 0.75, 1/3, 2/3, 0.125, 0.375, 0.625, 0.875):
        ph = phase + shift * beat_dur
        s = _full_score(ph)
        if s < score:
            score, best_phase = s, ph

    return score, best_phase % beat_dur


def _refine_grid(onsets, tempo, phase, iterations=3):
    """
    Robust least-squares refinement: assign each onset to its nearest
    subdivision slot, trim outliers, then regress onset time on slot
    position to update tempo + phase.
    """
    onsets = np.asarray(onsets, dtype=float)
    for _ in range(iterations):
        beat_dur = 60.0 / tempo
        scale = _pen_scale(beat_dur)
        pos = (onsets - phase) / beat_dur
        slot_vals = np.empty_like(pos)
        best_err = np.full_like(pos, np.inf)
        for n, pen in _FIT_SUBDIVISIONS:
            snapped = np.round(pos * n) / n
            d = np.abs(pos - snapped) * beat_dur + pen * scale
            better = d < best_err
            best_err[better] = d[better]
            slot_vals[better] = snapped[better]

        if len(onsets) >= 3 and np.ptp(slot_vals) > 1e-6:
            resid = onsets - (phase + slot_vals * beat_dur)
            med = np.median(resid)
            mad = np.median(np.abs(resid - med)) + 1e-9
            keep = np.abs(resid - med) <= 4.0 * mad
            if keep.sum() < 3 or np.ptp(slot_vals[keep]) < 1e-6:
                keep = np.ones_like(keep, dtype=bool)

            A = np.vstack([slot_vals[keep], np.ones(keep.sum())]).T
            sol, *_ = np.linalg.lstsq(A, onsets[keep], rcond=None)
            new_beat_dur, new_phase = float(sol[0]), float(sol[1])
            new_tempo = 60.0 / new_beat_dur if new_beat_dur > 1e-3 else tempo
            # only accept sane refinements
            if 0.8 * tempo <= new_tempo <= 1.25 * tempo:
                tempo, phase = new_tempo, new_phase
    return tempo, phase


def _align_phase_to_mode(onsets, tempo, phase):
    """
    If onsets cluster at a consistent NON-zero position within the beat
    (e.g. everything sits around slot 1/4), the grid is mis-anchored: shift
    the phase so the cluster lands on the downbeat.

    Uses a circular mean, which cancels out for genuine subdivision
    patterns ({0, 1/2}, {0, 1/4, 1/2, 3/4}, triplets, …).
    """
    beat_dur = 60.0 / tempo
    frac = ((np.asarray(onsets, dtype=float) - phase) / beat_dur) % 1.0
    z = np.exp(2j * np.pi * frac).mean()
    concentration = float(np.abs(z))
    offset = float(np.angle(z)) / (2 * np.pi)  # in beats, -0.5..0.5

    if concentration > 0.5 and abs(offset) > 0.06:
        phase += offset * beat_dur
        tempo, phase = _refine_grid(onsets, tempo, phase, iterations=1)
    return tempo, phase


def estimate_grid(onsets, duration=None, tempo=None):
    """
    Joint tempo + phase estimation from onset times.

    Returns (tempo, beat_times). If `tempo` is given, only phase is fitted.
    """
    onsets = sorted(float(t) for t in onsets)
    if not onsets:
        t = tempo or 120.0
        return t, np.arange(0.0, (duration or 8.0) + 60.0 / t, 60.0 / t)

    if len(onsets) < 3:
        t = tempo or 120.0
        phase = onsets[0] % (60.0 / t)
    elif tempo is not None:
        t = float(tempo)
        _, phase = _score_tempo_phase(onsets, t)
        t, phase = _refine_grid(onsets, t, phase, iterations=1)
        t = float(tempo)  # honor the forced tempo, keep fitted phase
    else:
        med_ioi = _median_ioi(onsets)
        scored = sorted(
            (_score_tempo_phase(onsets, cand, med_ioi=med_ioi)[0], cand)
            for cand in _tempo_candidates(onsets)
        )
        # refine the top candidates and compare AFTER refinement: the scan
        # runs on a coarse tempo grid, and the true tempo may sit between
        # candidates while a wrong reading of a nearby candidate wins raw
        best = (np.inf, 120.0, 0.0)
        seen = set()
        for _, cand in scored[:8]:
            s0, p0 = _score_tempo_phase(onsets, cand, med_ioi=med_ioi)
            rt, rp = _refine_grid(onsets, cand, p0)
            key = round(rt, 1)
            if key in seen:
                continue
            seen.add(key)
            rs, rp = _score_tempo_phase(onsets, rt, med_ioi=med_ioi)
            if rs < best[0]:
                best = (rs, rt, rp)
        _, t, phase = best
        t, phase = _align_phase_to_mode(onsets, t, phase)

    beat_dur = 60.0 / t
    if duration is None:
        duration = onsets[-1] + 2 * beat_dur

    # extend grid to cover everything from just before the first onset
    start = phase - beat_dur * np.ceil(max(0.0, phase - onsets[0] + 1e-9) / beat_dur)
    while start > onsets[0] + 1e-9:
        start -= beat_dur
    beat_times = np.arange(start, duration + beat_dur, beat_dur)
    return float(t), beat_times.astype(float)


def detect_tempo(events, audio=None, sr=SR, use_librosa=False):
    """Estimate tempo (BPM) from event onsets."""
    if events is None or len(events) < 2:
        return 120.0
    onsets = [_onset_of(e) for e in events]
    tempo, _ = estimate_grid(onsets)
    return float(tempo)


def detect_beat_times(audio, sr, tempo, events=None, use_librosa=False):
    """Beat grid at `tempo`, phase-aligned to the events when available."""
    duration = None
    if audio is not None and len(audio) > 0:
        duration = len(audio) / float(sr)

    onsets = [_onset_of(e) for e in events] if events else []
    _, beat_times = estimate_grid(onsets, duration=duration, tempo=tempo)
    return beat_times


def _onset_of(e):
    if isinstance(e, dict):
        return float(e.get('start', e.get('raw_start', e.get('raw_time', 0.0))))
    if isinstance(e, (int, float)):
        return float(e)
    return float(e[0])


def _onsets_in_span(onsets, grid_start, span_dur, edge=0.0):
    """
    Onsets in [grid_start - edge, grid_end - edge).

    The edge tolerance rolls onsets that arrive a few ms early for the next
    downbeat into the NEXT beat, instead of clamping them to the last slot
    of the current grid (which wrecked coarse grids and favored 32nds).
    """
    grid_end = grid_start + span_dur
    return [t for t in onsets if grid_start - edge - 1e-9 <= t < grid_end - edge - 1e-9]


def _assign_to_grid(in_span, grid_start, span_dur, n_slots):
    slot_dur = span_dur / n_slots
    total = 0.0
    assignments = []
    slots_hit = set()
    for t in in_span:
        pos = (t - grid_start) / slot_dur
        slot = int(round(pos))
        if slot < 0:
            slot = 0
        if slot >= n_slots:
            slot = n_slots - 1
        snapped = grid_start + slot * slot_dur
        total += abs(t - snapped)
        assignments.append((t, snapped, slot))
        slots_hit.add(slot)
    return total, assignments, slots_hit


def _mean_ioi(times):
    if len(times) < 2:
        return None
    intervals = np.diff(sorted(times))
    intervals = intervals[intervals > 1e-4]
    if len(intervals) == 0:
        return None
    return float(np.mean(intervals))


def _matches_straight_subdivision(mean_ioi, beat_dur, tol=0.10):
    """True if IOI looks like 8ths/16ths/32nds/triplets/etc of the beat."""
    if mean_ioi is None or beat_dur <= 0:
        return False
    for n in STRAIGHT_DIVS_PER_BEAT:
        expected = beat_dur / n
        if abs(mean_ioi - expected) / expected <= tol:
            return True
    return False


def _isochrony_fit(in_span, span_dur, n_slots):
    """How well IOIs match an even n-slot packing. 0..1, higher = better."""
    if len(in_span) < 3:
        return 0.0
    intervals = np.diff(sorted(in_span))
    if len(intervals) == 0:
        return 0.0
    expected = span_dur / n_slots
    mean_i = float(np.mean(intervals))
    if mean_i < 1e-6 or expected < 1e-6:
        return 0.0
    cv = float(np.std(intervals) / mean_i)
    match = abs(mean_i - expected) / expected
    if cv < 0.08 and match < 0.08 and len(in_span) >= max(3, n_slots - 1):
        return 1.0
    if cv < 0.12 and match < 0.12:
        return 0.5
    return 0.0


def _score_grid(onsets, grid_start, span_dur, n_slots, is_tuplet, span_beats=1,
                beat_dur=None, edge=0.0):
    """
    Lower is better. Returns (score, assignments) or None.

    Multi-beat ratios are heavily penalized when the onsets already look like
    ordinary beat subdivisions (straight 16ths, 8ths, …).
    """
    in_span = _onsets_in_span(onsets, grid_start, span_dur, edge=edge)
    if not in_span:
        return None

    total, assignments, slots_hit = _assign_to_grid(
        in_span, grid_start, span_dur, n_slots
    )
    avg = total / len(in_span)
    score = avg * COMPLEXITY_PENALTY[is_tuplet]

    # straight 32nds are rare; require them to clearly beat 16ths
    if not is_tuplet and n_slots == 8:
        score += 0.001

    # redundant grid: if every occupied slot shares a common factor with
    # n_slots, a coarser grid explains these onsets (e.g. 16ths labeled as
    # 32nds on even slots, or sextuplet that is really a triplet)
    common = n_slots
    for s in slots_hit:
        common = math.gcd(common, s)
        if common == 1:
            break
    if n_slots > 1 and common > 1:
        score += 0.004

    # sparse occupancy of a dense grid → unlikely
    fill = len(slots_hit) / n_slots
    if fill < 0.35 and len(in_span) < max(3, (n_slots + 1) // 2):
        score += 0.015

    # graded density penalty: a mostly-empty fine grid should not beat a
    # coarser grid on a couple ms of humanization noise
    score += 0.0004 * n_slots * (1.0 - fill)

    if beat_dur is None:
        beat_dur = span_dur / max(span_beats, 1)

    if span_beats > 1:
        # need enough notes to justify a ratio gesture
        if len(in_span) < max(3, n_slots - 1):
            score += 0.05

        mean_ioi = _mean_ioi(in_span)
        # CRITICAL: even 16ths/8ths look "isochronous" — do not promote them
        # to 9:2 / 5:3 / etc just because IOIs are steady.
        if _matches_straight_subdivision(mean_ioi, beat_dur):
            score += 0.08  # decisive penalty vs near-zero straight-grid scores
        else:
            fit = _isochrony_fit(in_span, span_dur, n_slots)
            if fit >= 1.0 and avg < 0.012:
                score -= 0.008  # small reward only for true ratio packing
            elif fit < 0.5:
                score += 0.02

    elif is_tuplet:
        # single-beat N-let: require decent fill so 2 loose hits ≠ 9-let
        if fill < 0.45:
            score += 0.02
        mean_ioi = _mean_ioi(in_span)
        # if IOIs are exactly straight 16ths/8ths, don't call it a quint/9-let
        if n_slots not in STRAIGHT_DIVS_PER_BEAT and _matches_straight_subdivision(
            mean_ioi, beat_dur
        ):
            score += 0.06

    return score, assignments


def quantize_with_ratios(onsets, beat_times, tempo, vocab=None):
    """
    Left-to-right greedy search over GRID_CANDIDATES.

    At each beat, try every (n:m) grid starting there; pick the lowest-cost
    span, assign those onsets, advance by `span_beats`.

    `vocab`: optional {div_label: share of onsets} from a previous pass.
    Real music reuses a small rhythmic vocabulary, so grids the piece
    already uses heavily get a small discount and rare exotic grids a small
    surcharge — enough to flip ambiguous beats, not a genuinely played
    tuplet.
    """
    onsets = sorted(float(t) for t in onsets)
    beat_times = np.asarray(beat_times, dtype=float)
    beat_dur_nom = 60.0 / tempo
    edge = min(0.035, 0.08 * beat_dur_nom)
    result = []
    used = np.zeros(len(onsets), dtype=bool)

    def remaining_onsets():
        return [t for t, u in zip(onsets, used) if not u]

    def mark_used(times):
        for t in times:
            for i, o in enumerate(onsets):
                if not used[i] and abs(o - t) < 1e-6:
                    used[i] = True
                    break

    def span_duration(beat_idx, span_beats):
        end_idx = beat_idx + span_beats
        beat_start = float(beat_times[beat_idx])
        if end_idx < len(beat_times):
            return float(beat_times[end_idx] - beat_start)
        return span_beats * beat_dur_nom

    beat_idx = 0
    n_beats = len(beat_times)
    while beat_idx < n_beats:
        remaining = remaining_onsets()
        if not remaining:
            break

        beat_start = float(beat_times[beat_idx])
        best = None  # (score, span_beats, n_slots, label, is_tuplet, assignments)

        for n_slots, span_beats, label, is_tuplet in GRID_CANDIDATES:
            span_dur = span_duration(beat_idx, span_beats)
            scored = _score_grid(
                remaining, beat_start, span_dur, n_slots, is_tuplet,
                span_beats=span_beats,
                beat_dur=beat_dur_nom,
                edge=edge,
            )
            if scored is None:
                continue
            score, assignments = scored

            if vocab is not None:
                share = vocab.get(label, 0.0)
                score -= 0.008 * share
                if is_tuplet and share < 0.05:
                    score += 0.006

            first_beat_end = (
                float(beat_times[beat_idx + 1])
                if beat_idx + 1 < n_beats
                else beat_start + beat_dur_nom
            )
            covers_local = any(
                beat_start - edge <= t < first_beat_end - edge
                for t, _, _ in assignments
            )
            if not covers_local:
                continue

            # For multi-beat ratios: must beat the best single-beat explanation
            # of the SAME onsets (prevents 16ths → 9:2).
            if span_beats > 1:
                baseline = _baseline_single_beat_cost(
                    remaining, beat_times, beat_idx, span_beats, beat_dur_nom,
                    edge=edge,
                )
                if baseline is not None and score >= baseline - 1e-6:
                    continue

            if best is None or score < best[0]:
                best = (score, span_beats, n_slots, label, is_tuplet, assignments)

        if best is None:
            beat_idx += 1
            continue

        score, span_beats, n_slots, label, is_tuplet, assignments = best
        mark_used([t for t, _, _ in assignments])
        snap_err = float(np.mean([abs(t - s) for t, s, _ in assignments]))
        for t, snapped, slot in assignments:
            result.append({
                'raw_time':   t,
                'snapped':    snapped,
                'beat':       beat_idx + 1,
                'slot':       slot,
                'n_divs':     n_slots,
                'span_beats': span_beats,
                'div_type':   label,
                'ratio':      f'{n_slots}:{span_beats}' if is_tuplet and span_beats > 1 else None,
                'is_tuplet':  is_tuplet,
                'error_ms':   snap_err * 1000.0,
            })

        beat_idx += max(1, span_beats)

    result.sort(key=lambda e: e['snapped'])
    return result


def _baseline_single_beat_cost(onsets, beat_times, beat_idx, span_beats, beat_dur,
                               edge=0.0):
    """
    Best per-beat grid cost summed over `span_beats`, for the onsets in that
    window. Used as a floor that multi-beat ratios must beat.
    """
    n_beats = len(beat_times)
    total_score = 0.0
    any_hit = False
    single_beat = [
        c for c in GRID_CANDIDATES if c[1] == 1
    ]
    for b in range(span_beats):
        bi = beat_idx + b
        if bi >= n_beats:
            start = float(beat_times[min(beat_idx, n_beats - 1)]) + b * beat_dur
            dur = beat_dur
        elif bi + 1 < n_beats:
            start = float(beat_times[bi])
            dur = float(beat_times[bi + 1] - start)
        else:
            start = float(beat_times[bi])
            dur = beat_dur

        local = _onsets_in_span(onsets, start, dur, edge=edge)
        if not local:
            continue
        any_hit = True
        best_local = None
        for n_slots, _, _, is_tuplet in single_beat:
            scored = _score_grid(
                local, start, dur, n_slots, is_tuplet,
                span_beats=1, beat_dur=beat_dur, edge=edge,
            )
            if scored is None:
                continue
            if best_local is None or scored[0] < best_local:
                best_local = scored[0]
        if best_local is None:
            return None
        total_score += best_local

    return total_score if any_hit else None


# keep old name as alias for callers
quantize_beat_local = quantize_with_ratios


def beats_to_note_value(beats, is_tuplet, n_divs, span_beats=1, div_type=None):
    if is_tuplet:
        if div_type and ':' in str(div_type):
            return div_type  # already a ratio label like 4:3
        mapping = {
            3: 'triplet 8th',
            5: 'quintuplet',
            6: 'sextuplet',
            7: 'septuplet',
            9: '9-let',
            12: 'triplet 16th',
        }
        if n_divs in mapping:
            return mapping[n_divs]
        if span_beats > 1:
            return f'{n_divs}:{span_beats}'
        return f'{n_divs}-let'

    note_map = {
        4.0: 'whole',
        3.0: 'dotted half',
        2.0: 'half',
        1.5: 'dotted quarter',
        1.0: 'quarter',
        0.75: 'dotted eighth',
        0.5: 'eighth',
        0.25: 'sixteenth',
        0.125: '32nd',
    }
    closest = min(note_map.keys(), key=lambda v: abs(v - beats))
    return note_map[closest]


def quantize_events_with_tuplets(events, audio, sr, tempo=None, grid_onsets=None):
    """
    Full quantization pass.

    `events` may be `(start, end, midi)` tuples or dicts with start/end/midi/
    instrument fields.

    `grid_onsets`: optional onset times to fit tempo/phase against instead of
    the event onsets (e.g. sharp spectral-flux onsets, which carry cleaner
    timing than pitch-model events).
    """
    onsets = [_onset_of(e) for e in events]
    duration = len(audio) / float(sr) if audio is not None and len(audio) else None

    fit_onsets = onsets if grid_onsets is None or len(grid_onsets) < 8 else list(grid_onsets)
    fitted_tempo, beat_times = estimate_grid(fit_onsets, duration=duration, tempo=tempo)
    if tempo is None:
        tempo = fitted_tempo
        print(f"Detected tempo: {tempo:.1f} BPM")

    if len(beat_times) < 2:
        print("Warning: could not detect beat times")
        return None, tempo, beat_times

    # two passes: measure the piece's rhythmic vocabulary, then requantize
    # with a consistency prior so isolated ambiguous beats follow the
    # subdivisions the rest of the piece uses
    first_pass = quantize_with_ratios(onsets, beat_times, tempo)
    vocab = {}
    if first_pass:
        for q in first_pass:
            vocab[q['div_type']] = vocab.get(q['div_type'], 0) + 1
        vocab = {k: v / len(first_pass) for k, v in vocab.items()}
    quantized_onsets = quantize_with_ratios(onsets, beat_times, tempo, vocab=vocab)

    result = []
    # one-to-one mapping: chords produce several events with the SAME onset;
    # each quantized hit must consume a distinct event or chord notes get
    # duplicated / dropped
    unclaimed = list(events)
    for q in quantized_onsets:
        if not unclaimed:
            break
        closest = min(unclaimed, key=lambda e: abs(_onset_of(e) - q['raw_time']))
        unclaimed.remove(closest)
        if isinstance(closest, dict):
            start = float(closest['start'])
            end = float(closest.get('end', start))
            midi = closest.get('midi')
            instrument = closest.get('instrument')
            conf = closest.get('confidence')
        else:
            start = float(closest[0])
            end = float(closest[1]) if len(closest) > 1 else start
            midi = closest[2] if len(closest) > 2 else None
            instrument = None
            conf = None

        duration_sec = max(0.0, end - start)
        beat_dur = 60.0 / tempo
        duration_beats = duration_sec / beat_dur
        note_value = beats_to_note_value(
            duration_beats,
            q['is_tuplet'],
            q['n_divs'],
            span_beats=q['span_beats'],
            div_type=q['div_type'],
        )

        entry = {
            'raw_start':   start,
            'snapped':     q['snapped'],
            'end':         end,
            'midi':        midi,
            'note':        midi_to_name(midi) if midi is not None else '—',
            'instrument':  instrument,
            'inst_conf':   conf,
            'articulation': closest.get('articulation') if isinstance(closest, dict) else None,
            'beat':        q['beat'],
            'slot':        q['slot'],
            'n_divs':      q['n_divs'],
            'span_beats':  q['span_beats'],
            'div_type':    q['div_type'],
            'ratio':       q['ratio'],
            'is_tuplet':   q['is_tuplet'],
            'note_value':  note_value,
            'error_ms':    q['error_ms'],
        }
        result.append(entry)

    result.sort(key=lambda e: e['snapped'])
    return result, tempo, beat_times


def print_quantized(result, tempo):
    print(f"\nTempo: {tempo:.1f} BPM")
    print(f"{'─' * 88}")
    print(
        f"  {'BEAT':>4}  {'SLOT':>4}  {'INST':<8}  {'NOTE':<6}  "
        f"{'VALUE':<14}  {'GRID':<12}  {'ERR(ms)':>7}"
    )
    print(f"{'─' * 88}")

    prev_beat = None
    for e in result:
        if prev_beat is not None and e['beat'] != prev_beat:
            print()
        tup_marker = ' *' if e['is_tuplet'] else ''
        inst = e.get('instrument') or '—'
        print(
            f"  {e['beat']:>4}  {e['slot']:>4}  {inst:<8}  {e['note']:<6}  "
            f"{e['note_value']:<14}  {e['div_type']:<12}{tup_marker}  "
            f"{e['error_ms']:>7.1f}"
        )
        prev_beat = e['beat']

    print(f"{'─' * 88}")
    print("  * = tuplet / ratio grid")
