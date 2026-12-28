"""
Pitch readout for the transcription pipeline.

Each marimba attack is named by the bar whose energy rose on that stroke.
The CNN-GRU model fills an attack only when that rise is too weak to name
and the same bar also rose in the spectrum.
"""

from __future__ import annotations

import numpy as np

from utils import SR

ENGINES = ("custom",)


def _cqt_magnitude(audio: np.ndarray, sr: int) -> np.ndarray:
    import contextlib
    import io
    from preprocessing import cqt
    with contextlib.redirect_stdout(io.StringIO()):
        return np.abs(cqt(audio, sr))


def _band(C: np.ndarray, t: float, start: float, end: float, sr: int = SR, hop: int = 512):
    frame = hop / sr
    i0 = max(0, int((t + start) / frame))
    i1 = min(C.shape[1], int((t + end) / frame) + 1)
    if i1 <= i0:
        i1 = min(C.shape[1], i0 + 1)
    if i0 >= C.shape[1]:
        # an attack at the very end of the take has no frames after it
        return np.zeros(C.shape[0], dtype=C.dtype)
    return C[:, i0:i1].max(axis=1)


def attack_score(C: np.ndarray, t: float, sr: int = SR):
    """Score each pitch by how much its bar, and the bar's 2-octave partial, rose."""
    post = _band(C, t, 0.016, 0.090, sr)
    pre = _band(C, t, -0.060, -0.012, sr) if t > 0.07 else np.zeros(C.shape[0])
    rise = np.maximum(post - pre, 0.0)
    score = rise + 0.10 * post
    for k in range(len(rise) - 24):
        score[k] += 0.55 * rise[k + 24] + 0.04 * post[k + 24]
    # A loud partial two octaves up is the same marimba bar, not a second note.
    for k in range(24, len(score)):
        if post[k - 24] > 0.22 and score[k - 24] >= 0.55 * score[k]:
            score[k] *= 0.15
    return score, float(rise.max())


def recover_missed_onsets(C: np.ndarray, onsets, sr: int = SR) -> np.ndarray:
    """Insert attacks the flux detector skipped when the gap holds a clear rise."""
    times = [float(t) for t in onsets]
    if len(times) < 4:
        return np.asarray(times, dtype=float)
    median = float(np.median(np.diff(times)))
    extra = []
    for start, end in zip(times, times[1:]):
        gap = end - start
        # Only fill a single skipped step. A wider gap is a rest, and an
        # off-grid insert pulls the quantizer onto 32nds.
        if gap < 1.7 * median or gap > 2.6 * median:
            continue
        mid = (start + end) / 2
        _score, rise = attack_score(C, mid, sr)
        if rise >= 0.45:
            extra.append(mid)
    merged = sorted(times + extra)
    cleaned = []
    for t in merged:
        if not cleaned or t - cleaned[-1] > 0.05:
            cleaned.append(t)
    return np.asarray(cleaned, dtype=float)


def _low_band_dominates(C: np.ndarray, t: float, sr: int = SR) -> bool:
    """True when the attack is mostly low rumble rather than a marimba bar."""
    post = _band(C, t, 0.010, 0.070, sr)
    # MIDI 50 is about D3. A real low bar still has a partial an octave up.
    low = float(post[: max(0, 50 - 41)].sum())
    high = float(post[max(0, 57 - 41):].sum())
    return low > 1.6 * high and low > 0.8


def _fundamental_track(audio: np.ndarray, sr: int, t: float) -> dict:
    """Fundamental strength and rise for each marimba bar around one attack."""
    def spectrum(start, end):
        i0 = max(0, int((t + start) * sr))
        i1 = min(len(audio), int((t + end) * sr))
        if i1 - i0 < 64:
            return None
        segment = audio[i0:i1] * np.hanning(i1 - i0)
        return np.abs(np.fft.rfft(segment, n=8192)), np.fft.rfftfreq(8192, 1.0 / sr)

    post = spectrum(-0.005, 0.080)
    pre = spectrum(-0.090, -0.018) if t > 0.10 else None
    if post is None:
        return {}
    spec, freqs = post
    track = {}
    for midi in range(41, 97):
        f0 = 440.0 * 2 ** ((midi - 69) / 12.0)
        k = int(np.argmin(np.abs(freqs - f0)))
        loud = float(spec[max(0, k - 1):k + 2].max())
        if pre is None:
            before = 0.0
        else:
            pre_spec, pre_freqs = pre
            kk = int(np.argmin(np.abs(pre_freqs - f0)))
            before = float(pre_spec[max(0, kk - 1):kk + 2].max())
        track[midi] = (loud, loud - before)
    return track


def _struck_bars(track: dict) -> list:
    """Bars whose own fundamental rose, ignoring two-octave partials."""
    folded = {}
    for midi, (loud, rise) in track.items():
        if loud < 1.15 or rise < 0.70:
            continue
        use = midi
        lower = midi - 24
        # The bright peak two octaves up is the partial of the struck bar
        # when that lower bar's own fundamental rose on this stroke.
        if (
            lower in track
            and track[lower][1] > 0.45
            and track[lower][1] >= 0.55 * max(rise, 1e-6)
            and track[lower][0] > 0.22 * loud
        ):
            use = lower
            loud, rise = track[lower]
        prev = folded.get(use)
        if prev is None or rise > prev[0]:
            folded[use] = (rise, loud, use)
    bars = sorted(folded.values(), reverse=True)
    return bars


def _eighth_stroke(times, index) -> bool:
    """True when this attack sits in an eighth-note run, not a sixteenth run."""
    t = times[index]
    prev_gap = t - times[index - 1] if index else None
    next_gap = times[index + 1] - t if index + 1 < len(times) else None
    if prev_gap is not None and prev_gap < 0.150:
        return False
    if next_gap is not None and next_gap < 0.150:
        return False

    def eighth_gap(gap):
        return gap is not None and 0.155 <= gap <= 0.30

    return eighth_gap(prev_gap) or eighth_gap(next_gap)


def pitches_at_attacks(C: np.ndarray, onsets, sr: int = SR, audio: np.ndarray | None = None) -> list[dict]:
    """Read the note that was struck, not the bar that is still ringing."""
    events = []
    recent = []
    previous = None
    previous_kept = []
    recent_pedals = []
    held = {}
    held_until = -1.0
    times = [float(t) for t in onsets]
    eighth_pedal = None
    gaps = np.diff(times) if len(times) > 1 else np.array([])
    # A straight sixteenth exercise should keep the single-note reading.
    sixteenth_piece = len(gaps) >= 8 and float(np.mean(gaps < 0.135)) >= 0.88
    for index, raw_t in enumerate(times):
        t = float(raw_t)
        prior_kept = list(previous_kept)
        score, rise = attack_score(C, t, sr)
        # Soft high bars can rise less than 0.20 and were being dropped,
        # which punched holes in the 16th-note line. A stick click with no
        # bar behind it stays below this floor.
        if score.max() < 0.055 or rise < 0.04:
            continue
        ranked = score.copy()
        if _low_band_dominates(C, t, sr):
            ranked[: max(0, 57 - 41)] = 0.0
            if ranked.max() < 0.055:
                continue
        winner = int(np.argmax(ranked))
        # A noisy hit can light up the low bins while the bar that was
        # actually struck only barely rises. Stay in the recent register
        # instead of writing that rumble as the note.
        if len(recent) >= 4:
            median = float(np.median(recent))
            if median >= 67 and (winner + 41) <= median - 12:
                lo = max(0, int(round(median)) - 12 - 41)
                hi = min(len(ranked), int(round(median)) + 8 - 41)
                local = int(np.argmax(ranked[lo:hi])) + lo
                if ranked[local] >= 0.05:
                    winner = local
        midi = winner + 41
        # A sharp that barely beats the natural beside it is usually leakage
        # from that natural, not a separately tuned bar.
        if midi % 12 in (1, 3, 6, 8, 10):
            best_nat = None
            for nb in (winner - 1, winner + 1):
                if 0 <= nb < len(ranked) and (nb + 41) % 12 not in (1, 3, 6, 8, 10):
                    if ranked[nb] >= 0.94 * ranked[winner]:
                        if best_nat is None or ranked[nb] > ranked[best_nat]:
                            best_nat = nb
            if best_nat is not None:
                winner = best_nat
                midi = winner + 41
        # The last bar keeps ringing after the stroke. A weak repeat of that
        # same pitch, well after the prevailing step, is the decay.
        if (
            previous is not None
            and midi == previous[1]
            and t - previous[0] > 0.28
            and float(score[winner]) < 0.25
        ):
            continue
        kept = [winner]
        post = _band(C, t, 0.016, 0.090, sr)
        pre = _band(C, t, -0.060, -0.012, sr) if t > 0.07 else np.zeros(C.shape[0])
        rise_bins = np.maximum(post - pre, 0.0)
        winner_rise = float(rise_bins[winner])
        # A second mallet is kept when that bar rose on this stroke. A fresh
        # double-stop can be a little quieter than the louder bar, and an
        # octave pair is two bars rather than one bar's partial.
        for k in np.argsort(ranked)[::-1]:
            k = int(k)
            if k == winner or ranked[k] > ranked[winner]:
                continue
            if any(abs(k - other) in (1, 24) for other in kept):
                continue
            fresh = (
                ranked[k] >= 0.80 * ranked[winner]
                and pre[k] <= 0.28
                and winner_rise >= 0.20
                and rise_bins[k] >= 0.62 * winner_rise
            )
            if abs(k - winner) == 12:
                # An octave pair is two struck bars. The upper partial of a
                # single bar barely rises, so a quieter octave can still be real.
                fresh = (
                    ranked[k] >= 0.68 * ranked[winner]
                    and pre[k] <= 0.28
                    and winner_rise >= 0.20
                    and rise_bins[k] >= 0.70 * winner_rise
                )
            if not fresh:
                continue
            kept.append(k)
            break
        # A repeated pedal often barely rises, because the bar is still loud.
        # Keep it when a pitch from the last few strokes rises again. One
        # missed restrike should not drop the pedal for the rest of the phrase.
        if len(kept) < 2 and winner_rise >= 0.40:
            candidates = []
            for midi_prev in list(previous_kept) + list(recent_pedals):
                if midi_prev not in candidates:
                    candidates.append(midi_prev)
            for midi_prev in candidates:
                k = int(midi_prev) - 41
                if k == winner or k < 0 or k >= len(ranked):
                    continue
                if any(abs(k - other) in (1, 24) for other in kept):
                    continue
                if (
                    rise_bins[k] >= 0.20
                    and post[k] >= 1.08 * max(float(pre[k]), 1e-6)
                    and post[k] >= 0.70
                    and post[k] >= 0.45 * float(post[winner])
                ):
                    kept.append(k)
                    break
        # Once a double-stop is established, the other bar can stay loud
        # through the next strokes even when its restrike is too soft to
        # rise. Keep that bar while it is still sounding, and drop it as
        # soon as it decays.
        if len(kept) < 2 and t <= held_until:
            for midi_held, last_post in list(held.items()):
                k = int(midi_held) - 41
                if k == winner or k < 0 or k >= len(post):
                    continue
                if any(abs(k - other) in (1, 24) for other in kept):
                    continue
                if (
                    post[k] >= 0.80
                    and post[k] >= 0.55 * last_post
                    and post[k] >= 0.40 * float(post[winner])
                ):
                    kept.append(k)
                    break
        # Only a pitch that already belonged to a double-stop can be carried
        # forward. A single-note line should not grow chords from nearby notes.
        previous_kept = [int(k + 41) for k in kept]
        if len(kept) > 1:
            pedals = [int(k + 41) for k in kept if k != winner]
            recent_pedals = (pedals + recent_pedals)[:4]
            held = {int(k + 41): float(post[k]) for k in kept}
            held_until = t + 0.42
        else:
            held = {}
            held_until = -1.0
        # Eighth-note writing here is a double stop. The second bar is often
        # still ringing, so its CQT rise is too small for the gate above.
        # The fundamental of that bar is the safer witness. Sixteenth runs
        # stay single notes, and a missing fundamental is treated as a partial.
        if audio is not None and not sixteenth_piece:
            track = _fundamental_track(audio, sr, t)
            eighth = _eighth_stroke(times, index)
            winner_midi = int(kept[0] + 41)
            loud, rise = track.get(winner_midi, (0.0, 0.0))
            lower = winner_midi - 24
            if (
                not eighth
                and lower in track
                and loud < 0.9
                and track[lower][1] > 0.8
                and loud < 0.7 * track[lower][0]
            ):
                kept = [lower - 41]
                winner_midi = lower
                loud, rise = track[lower]
            if not eighth and winner_midi >= 90 and loud < 0.8 and recent:
                anchor = recent[-1]
                nearby = []
                for midi_bar, (bar_loud, _bar_rise) in track.items():
                    if abs(midi_bar - anchor) <= 7 and bar_loud >= 1.4:
                        nearby.append((bar_loud, midi_bar))
                rising = [item for item in nearby if track[item[1]][1] > 0.25]
                if rising:
                    rising.sort(key=lambda item: track[item[1]][1], reverse=True)
                    winner_midi = rising[0][1]
                    kept = [winner_midi - 41]
                    loud, rise = track[winner_midi]
                elif nearby:
                    nearby.sort(reverse=True)
                    winner_midi = nearby[0][1]
                    kept = [winner_midi - 41]
                    loud, rise = track[winner_midi]
            if not eighth and winner_midi >= 96:
                lower = winner_midi - 24
                if lower in track and track[lower][0] >= 0.6:
                    winner_midi = lower
                    kept = [lower - 41]
                    loud, rise = track[lower]
                elif recent:
                    winner_midi = int(round(float(np.median(recent))))
                    kept = [winner_midi - 41]
                    loud, rise = track.get(winner_midi, (0.0, 0.0))
            if not eighth and winner_midi >= 88 and recent:
                median = float(np.median(recent))
                local = []
                for midi_bar, (bar_loud, bar_rise) in track.items():
                    if abs(midi_bar - median) <= 8 and bar_rise > max(1.4, rise + 0.8):
                        local.append((bar_rise, midi_bar))
                if local:
                    local.sort(reverse=True)
                    winner_midi = local[0][1]
                    kept = [winner_midi - 41]
                    loud, rise = track[winner_midi]
            if not eighth and recent and loud < 1.05:
                anchor = recent[-1]
                local = []
                for midi_bar, (bar_loud, bar_rise) in track.items():
                    if abs(midi_bar - anchor) <= 7 and bar_rise > 1.5 and bar_rise > rise + 1.0:
                        local.append((bar_rise, midi_bar))
                if local:
                    local.sort(reverse=True)
                    winner_midi = local[0][1]
                    kept = [winner_midi - 41]
                    loud, rise = track[winner_midi]
            if not eighth and (loud < 0.55 or winner_midi >= 93):
                bars = _struck_bars(track)
                if bars and bars[0][1] > 1.6 and bars[0][2] != winner_midi:
                    replacement = bars[0][2]
                    if recent:
                        median = float(np.median(recent))
                        if abs(replacement - median) > 16 or abs(replacement - median) > abs(winner_midi - median) + 2:
                            replacement = None
                    if replacement is not None:
                        kept = [replacement - 41]
                        winner_midi = replacement
            if eighth and len(kept) > 1:
                winner_midi = int(kept[0] + 41)
                kept = [kept[0]] + [
                    k for k in kept[1:]
                    if abs(int(k + 41) - winner_midi) != 1
                ]
            if eighth and len(kept) < 2:
                partner = None
                winner_rise = max(track.get(winner_midi, (0.0, 0.0))[1], 0.0)
                for bar_rise, bar_loud, midi_bar in _struck_bars(track):
                    if midi_bar == winner_midi or abs(midi_bar - winner_midi) in (1, 24):
                        continue
                    if bar_rise < 1.2 or bar_rise < 0.06 * winner_rise:
                        continue
                    # A partial two octaves up belongs to the lower bar.
                    lower = midi_bar - 24
                    if midi_bar >= 84 and lower in track and track[lower][0] >= 1.2:
                        midi_bar = lower
                    if midi_bar == winner_midi or abs(midi_bar - winner_midi) in (1, 24):
                        continue
                    partner = midi_bar
                    break
                if partner is None and eighth_pedal is not None:
                    pedal_loud, _pedal_rise = track.get(eighth_pedal, (0.0, 0.0))
                    if (
                        eighth_pedal != winner_midi
                        and abs(eighth_pedal - winner_midi) != 24
                        and pedal_loud >= 1.2
                    ):
                        partner = eighth_pedal
                if partner is None and recent:
                    # The other bar can be a semitone away and still be the
                    # ringing partner, as long as its fundamental is loud.
                    previous_notes = prior_kept or []
                    for midi_prev in previous_notes:
                        if midi_prev == winner_midi:
                            continue
                        pedal_loud, _pedal_rise = track.get(midi_prev, (0.0, 0.0))
                        if pedal_loud >= 2.0:
                            partner = midi_prev
                            break
                if partner is not None:
                    kept.append(partner - 41)
            elif not eighth and len(kept) > 1:
                winner_bin = kept[0]
                kept = [winner_bin] + [
                    k for k in kept[1:]
                    if track.get(int(k + 41), (0.0, 0.0))[1] >= 1.20
                    and track.get(int(k + 41), (0.0, 0.0))[0] >= 2.00
                ]
            if eighth and len(kept) > 1:
                others = [int(k + 41) for k in kept if int(k + 41) != winner_midi]
                eighth_pedal = others[0] if others else eighth_pedal
            elif not eighth:
                eighth_pedal = None
            if kept[0] + 41 != midi:
                midi = int(kept[0] + 41)
                winner = int(kept[0])
            previous_kept = [int(k + 41) for k in kept]
            if len(kept) > 1:
                pedals = [int(k + 41) for k in kept if int(k + 41) != midi]
                recent_pedals = (pedals + recent_pedals)[:4]
                held = {int(k + 41): float(post[k]) for k in kept}
                held_until = t + 0.42
        for k in sorted(kept):
            events.append({
                'start': t,
                'end': t + 0.12,
                'midi': int(k + 41),
                'peak': float(score[k]),
            })
        recent.append(midi)
        recent = recent[-8:]
        previous = (t, midi)
    return events


def _attack_spectrum(audio: np.ndarray, sr: int, t: float):
    i0 = max(0, int((t - 0.004) * sr))
    i1 = min(len(audio), int((t + 0.072) * sr))
    if i1 - i0 < 64:
        return None, None
    segment = audio[i0:i1] * np.hanning(i1 - i0)
    n_fft = 16384
    spectrum = np.abs(np.fft.rfft(segment, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return spectrum, freqs


def _peak_near(spectrum, freqs, midi: int):
    """Strongest spectral peak within 45 cents of a written bar."""
    if spectrum is None:
        return 0.0, 0.0
    f0 = 440.0 * 2 ** ((midi - 69) / 12.0)
    mask = (freqs >= f0 * 2 ** (-45 / 1200)) & (freqs <= f0 * 2 ** (45 / 1200))
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return 0.0, f0
    k = int(idx[int(np.argmax(spectrum[idx]))])
    return float(spectrum[k]), float(freqs[k])


def _cents_apart(freq_a: float, freq_b: float) -> float:
    if freq_a <= 0 or freq_b <= 0:
        return 0.0
    return abs(1200.0 * float(np.log2(freq_a / freq_b)))


def _fold_partial(midi: int, track: dict) -> int:
    """A peak two octaves up is the partial when the lower bar also rose."""
    lower = midi - 24
    if lower in track and track[lower][1] > 0.8 and track[lower][0] > 1.2:
        return lower
    return midi


def _retarget_pitch_events(events, audio, sr, onsets):
    """
    Correct a single note when another bar rose more and owns a separate
    spectral peak. Also drop a quiet extra note on a stroke that is not
    an eighth-note double stop. Eighth partners stay, including on BlooScales.
    """
    if audio is None or not events:
        return events
    times = [float(t) for t in onsets]
    grouped = {}
    for event in events:
        grouped.setdefault(round(float(event['start']), 3), []).append(dict(event))

    corrected = []
    starts = sorted(grouped)
    for start in starts:
        group = grouped[start]
        onset_index = min(range(len(times)), key=lambda i: abs(times[i] - start)) if times else 0
        eighth = bool(times) and _eighth_stroke(times, onset_index)
        track = _fundamental_track(audio, sr, float(group[0]['start']))
        spectrum, freqs = _attack_spectrum(audio, sr, float(group[0]['start']))
        notes = []
        for event in group:
            midi = int(event['midi'])
            if midi not in notes:
                notes.append(midi)

        if not eighth and len(notes) > 1:
            winner = max(notes, key=lambda m: track.get(m, (0.0, 0.0))[1])
            winner_rise = track.get(winner, (0.0, 0.0))[1]
            kept_notes = [winner]
            winner_peak, winner_freq = _peak_near(spectrum, freqs, winner)
            for midi in notes:
                if midi == winner:
                    continue
                rise = track.get(midi, (0.0, 0.0))[1]
                peak, freq = _peak_near(spectrum, freqs, midi)
                # A partner can rise less than the louder bar and still be
                # a real second note, as long as it has its own spectral peak.
                if (
                    peak >= 0.45 * max(winner_peak, 1e-6)
                    and _cents_apart(freq, winner_freq) > 30
                    and (rise >= 1.2 or peak >= 0.70 * max(winner_peak, 1e-6))
                ):
                    kept_notes.append(midi)
            notes = kept_notes

        if len(notes) == 1:
            midi = notes[0]
            written_rise = track.get(midi, (0.0, 0.0))[1]
            written_peak, written_freq = _peak_near(spectrum, freqs, midi)
            best = None
            for candidate, (loud, rise) in track.items():
                use = _fold_partial(int(candidate), track)
                if use == midi:
                    continue
                use_rise = track.get(use, (0.0, 0.0))[1]
                if use_rise < written_rise + 6 or use_rise < 8:
                    continue
                peak, freq = _peak_near(spectrum, freqs, use)
                expected = 440.0 * 2 ** ((use - 69) / 12.0)
                written_expected = 440.0 * 2 ** ((midi - 69) / 12.0)
                # Neighboring bars can pull a peak off center. Keep the
                # candidate only when its peak is closer to that bar than
                # to the note already written, and the two peaks are distinct.
                if _cents_apart(freq, expected) > 48:
                    continue
                if _cents_apart(freq, expected) >= _cents_apart(freq, written_expected):
                    continue
                if _cents_apart(freq, written_freq) <= 30:
                    continue
                if peak < 0.75 * written_peak and written_rise >= 1.0:
                    continue
                # Do not jump an octave or more when the written bar still
                # has a clear peak. The upper peak is often its partial.
                if abs(use - midi) >= 12 and written_peak >= 0.40 * peak:
                    continue
                if best is None or use_rise > best[0]:
                    best = (use_rise, use)
            if best is not None:
                notes = [best[1]]

        by_midi = {int(event['midi']): event for event in group}
        for midi in notes:
            event = dict(by_midi.get(midi) or group[0])
            event['midi'] = int(midi)
            corrected.append(event)

    corrected.sort(key=lambda e: (e['start'], e['midi']))
    return corrected


def _restore_eighth_partners(raw, cleaned, audio, sr, onsets):
    """Put back an eighth-note partner that the semitone cleaner removed."""
    if audio is None or not raw:
        return cleaned
    times = [float(t) for t in onsets]
    gaps = np.diff(times) if len(times) > 1 else np.array([])
    if len(gaps) >= 8 and float(np.mean(gaps < 0.135)) >= 0.88:
        return cleaned

    def group(events):
        by = {}
        for event in events:
            by.setdefault(round(float(event['start']), 3), []).append(event)
        return by

    raw_by = group(raw)
    clean_by = group(cleaned)
    starts = sorted(clean_by)
    restored = []
    for index, start in enumerate(starts):
        kept = clean_by[start]
        if len({int(e['midi']) for e in kept}) >= 2:
            restored.extend(kept)
            continue
        onset_index = min(range(len(times)), key=lambda i: abs(times[i] - start)) if times else 0
        if not times or not _eighth_stroke(times, onset_index):
            restored.extend(kept)
            continue
        raw_notes = raw_by.get(start) or raw_by.get(round(times[onset_index], 3)) or []
        winner = int(kept[0]['midi'])
        track = _fundamental_track(audio, sr, float(kept[0]['start']))
        partner = None
        for event in raw_notes:
            midi = int(event['midi'])
            if midi == winner:
                continue
            loud, _rise = track.get(midi, (0.0, 0.0))
            if loud >= 2.0:
                partner = event
                break
        if partner is None:
            restored.extend(kept)
        else:
            restored.extend(kept)
            restored.append(dict(partner))
    restored.sort(key=lambda e: e['start'])
    return restored


def predict_custom(
    wav_path: str,
    model,
    audio: np.ndarray,
    sr: int = SR,
    threshold: float = 0.70,
) -> list[dict]:
    """
    Onset-first pitch readout.

    The note written for each attack is the pitch whose energy rose at that
    stroke, including the marimba partial two octaves up. The model fills an
    attack only when that rise is too weak to name a pitch, and only when
    the same bar also rose in the spectrum.
    """
    from predict import predict_probs, notes_at_onsets
    from instrument import detect_mallet_onsets

    perc_onsets = detect_mallet_onsets(audio, sr)
    spectrum = _cqt_magnitude(audio, sr)
    pitch_events = pitches_at_attacks(spectrum, perc_onsets, sr, audio=audio)
    named = [e['start'] for e in pitch_events]

    if model is not None:
        probs = predict_probs(wav_path, model, n_frames=15, align="center")
        for event in notes_at_onsets(probs, perc_onsets, threshold=threshold):
            if any(abs(event['start'] - t) < 0.04 for t in named):
                continue
            # Do not let the model name a decay bump or a click that the
            # attack reader already rejected as unpitched.
            _score, rise = attack_score(spectrum, event['start'], sr)
            if rise < 0.08 or _score.max() < 0.08:
                continue
            k = int(event['midi']) - 41
            if k < 0 or k >= len(_score) or _score[k] < 0.45 * float(_score.max()):
                continue
            pitch_events.append(event)
            named.append(event['start'])

    pitch_events.sort(key=lambda e: e['start'])
    cleaned = clean_pitch_events(pitch_events)
    restored = _restore_eighth_partners(pitch_events, cleaned, audio, sr, perc_onsets)
    events = _retarget_pitch_events(restored, audio, sr, perc_onsets)
    return _reread_fast_run(events, audio, sr, perc_onsets)


def _reread_fast_run(events, audio, sr, onsets):
    """
    On a fast single-note run, check the rules above against a reader that
    learns this marimba's overtones from the take. When the two mostly agree
    the rules stand. When they do not, the rules have locked onto partials.
    """
    from run_reader import read_run

    onsets = np.asarray(onsets, dtype=float)
    gaps = np.diff(onsets)
    if len(gaps) < 24 or float(np.mean(gaps < 0.135)) < 0.88:
        return events
    pitched = [e for e in events if e.get('midi') is not None]
    starts = np.array([e['start'] for e in pitched])
    if len(starts) and np.mean([np.sum(np.abs(starts - t) < 0.03) >= 2 for t in onsets]) > 0.1:
        return events   # double stops: not a single-note run

    notes, fits = read_run(audio, sr, onsets)
    same = [any(abs(e['start'] - t) < 0.03 and int(e['midi']) == n for e in pitched)
            for t, n in zip(onsets, notes)]
    if np.mean(same) >= 0.8:
        return events
    ends = np.append(onsets[1:], onsets[-1] + 0.12)
    return [{'start': float(t), 'end': float(e), 'midi': n, 'peak': f}
            for t, e, n, f in zip(onsets, ends, notes, fits)]


def clean_pitch_events(events, chord_window=0.04):
    """
    Drop the pitch mistakes that survive a high threshold on real marimba takes:

    - a weaker copy an octave (or two) below a note struck at the same time
    - an isolated low note far under the surrounding register, with no
      neighbour near its own pitch

    Real octave writing is kept when the quieter bar is still close to
    the louder one. A weak octave under a louder note is dropped.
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
                elif interval == 12 and low_peak >= 0.62 * high_peak:
                    # Both bars of an octave double-stop stay. A weak octave
                    # under a louder note is still the partial or a ghost.
                    continue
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
    threshold: float = 0.70,
) -> list[dict]:
    """Read pitch events for the marimba model."""
    engine = (engine or "custom").lower().strip()
    if engine not in ENGINES:
        raise ValueError(f"unknown pitch engine {engine!r}; choose from {ENGINES}")

    if model is None or audio is None:
        raise ValueError("custom engine requires model and audio")
    return predict_custom(wav_path, model, audio, sr=sr, threshold=threshold)
