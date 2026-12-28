"""
Sheet-music export via music21.

Converts quantized rhythm events (from quantize.quantize_events_with_tuplets)
into a music21 score with a pitched marimba part and an unpitched drumline
part, then writes MusicXML (opens in MuseScore / Flat / Noteflight) and MIDI.

Usage:
    from score import build_score, export_score
    paths = export_score(result['quantized'], result['tempo'], 'out/score')
"""

from __future__ import annotations

import os
from fractions import Fraction

import music21 as m21

# staff positions for unpitched drumline notation
_PERC_DISPLAY = {
    'snare': ('C', 5),
    'quads': ('A', 4),
    'bass':  ('E', 4),
}

# fallback durations if music21 cannot express an exotic tuplet slot
_SIMPLE_QLS = [
    Fraction(4), Fraction(3), Fraction(2), Fraction(3, 2), Fraction(1),
    Fraction(3, 4), Fraction(1, 2), Fraction(1, 3), Fraction(2, 5),
    Fraction(1, 4), Fraction(1, 5), Fraction(1, 6), Fraction(1, 8),
    Fraction(1, 12), Fraction(2, 9),
]


def _event_offset_ql(ev) -> Fraction:
    """Offset in quarter lengths from the start of the beat grid."""
    return Fraction(ev['beat'] - 1) + Fraction(ev['slot'] * ev['span_beats'], ev['n_divs'])


def _slot_ql(ev) -> Fraction:
    """Duration of one grid slot in quarter lengths."""
    return Fraction(ev['span_beats'], ev['n_divs'])


def _make_duration(ql: Fraction) -> m21.duration.Duration:
    try:
        d = m21.duration.Duration(ql)
        if d.quarterLength > 0:
            return d
    except Exception:
        pass
    closest = min(_SIMPLE_QLS, key=lambda v: abs(v - ql))
    return m21.duration.Duration(closest)


def _group_simultaneous(events):
    """Group events with identical snapped offset into chords."""
    groups = {}
    for ev in events:
        groups.setdefault(_event_offset_ql(ev), []).append(ev)
    return sorted(groups.items())


def _marimba_part(events, tempo):
    part = m21.stream.Part()
    part.partName = 'Marimba'
    part.insert(0, m21.instrument.Marimba())

    grouped = _group_simultaneous(events)
    for idx, (offset, group) in enumerate(grouped):
        # Write the attack grid, not the ringing sustain. A straight 16th
        # exercise otherwise engraves as mixed eighths and dotted values
        # because the bars keep sounding after the mallet leaves.
        if idx + 1 < len(grouped):
            gap = grouped[idx + 1][0] - offset
        else:
            gap = min(_slot_ql(ev) for ev in group)
        slot = min(_slot_ql(ev) for ev in group)
        dur = min(slot, gap) if gap > 0 else slot
        if not any(ev.get('is_tuplet') for ev in group):
            allowed = sorted(set(_SIMPLE_QLS) | {slot, dur})
            printable = [a for a in allowed if a <= dur + Fraction(1, 96)]
            dur = printable[-1] if printable else slot

        midis = sorted({ev['midi'] for ev in group if ev.get('midi') is not None})
        if not midis:
            continue
        if len(midis) == 1:
            n = m21.note.Note(midis[0])
        else:
            n = m21.chord.Chord(midis)
        n.duration = _make_duration(dur)
        part.insert(m21.duration.Duration(offset).quarterLength, n)
    return part


_DRUM_PARTS = (
    ('snare', 'Snare Drum', ('C', 5)),
    ('quads', 'Tenor Drums', ('A', 4)),
    ('bass', 'Bass Drums', ('E', 4)),
)


def _drumline_part(events, instrument=None, part_name='Drumline', display=None):
    part = m21.stream.Part()
    part.partName = part_name
    part.insert(0, m21.clef.PercussionClef())
    voice_events = [
        ev for ev in events
        if instrument is None or (ev.get('instrument') or 'snare') == instrument
    ]

    grouped = _group_simultaneous(voice_events)
    for idx, (offset, group) in enumerate(grouped):
        # Write the gap to the next stroke on this staff. A click or a check
        # pattern hit then reads as a quarter, while a run of sixteenths stays
        # a sixteenth.
        if idx + 1 < len(grouped):
            gap = grouped[idx + 1][0] - offset
        else:
            gap = min(_slot_ql(ev) for ev in group)
        slot = min(_slot_ql(ev) for ev in group)
        # Drum notes are attacks. A close next hit sets the value. A longer
        # gap writes a quarter on the beat, or the grid slot off the beat,
        # so a click does not tie into the next bar.
        if gap <= 0:
            dur = slot
        elif gap <= Fraction(1):
            dur = gap
        elif offset % 1 == 0:
            dur = Fraction(1)
        else:
            dur = slot
        allowed = sorted(set(_SIMPLE_QLS) | {slot, dur})
        printable = [a for a in allowed if a <= dur + Fraction(1, 96)]
        dur = printable[-1] if printable else slot
        for ev in group:
            inst = ev.get('instrument') or 'snare'
            step, octave = display or _PERC_DISPLAY.get(inst, ('C', 5))
            n = m21.note.Unpitched()
            n.displayStep = step
            n.displayOctave = octave
            n.duration = _make_duration(dur)
            if ev.get('articulation') == 'shot':
                n.notehead = 'x'
            n.addLyric('')  # keep exporters happy with empty lyric slot
            part.insert(m21.duration.Duration(offset).quarterLength, n)
    return part


def build_score(quantized, tempo, title='Transcription'):
    """Build a music21 Score from quantized events."""
    score = m21.stream.Score()
    score.insert(0, m21.metadata.Metadata())
    score.metadata.title = title
    score.metadata.composer = 'MarimbaParser'

    marimba_events = [
        e for e in quantized
        if e.get('midi') is not None and (e.get('instrument') in (None, 'marimba'))
    ]
    perc_events = [
        e for e in quantized
        if e.get('instrument') in ('snare', 'bass', 'quads')
        or (e.get('midi') is None and e.get('instrument') != 'marimba')
    ]

    parts = []
    if marimba_events:
        parts.append(_marimba_part(marimba_events, tempo))
    if perc_events:
        wrote_voice = False
        for instrument, part_name, display in _DRUM_PARTS:
            voice_events = [
                ev for ev in perc_events
                if (ev.get('instrument') or 'snare') == instrument
            ]
            if voice_events:
                parts.append(_drumline_part(voice_events, instrument, part_name, display))
                wrote_voice = True
        if not wrote_voice:
            parts.append(_drumline_part(perc_events))
    if not parts:
        raise ValueError('No events to notate')

    for part in parts:
        part.insert(0, m21.tempo.MetronomeMark(number=round(float(tempo), 1)))
        part.insert(0, m21.meter.TimeSignature('4/4'))
        score.insert(0, part)

    return score


def _notate(score):
    try:
        notated = score.makeNotation(inPlace=False)
    except Exception:
        notated = score
    _repair_tuplet_brackets(notated)
    return notated


def _tuplet_key(n):
    if not getattr(n.duration, 'tuplets', None):
        return None
    t = n.duration.tuplets[0]
    return (t.numberNotesActual, t.numberNotesNormal)


def _repair_tuplet_brackets(score):
    """
    Put one bracket on each run of the same tuplet.

    An incomplete triplet can make the writer close the next quintuplet on
    its first note. Marking the start and stop of each run keeps a 5:2
    readable as five notes.
    """
    for part in score.parts:
        for measure in part.getElementsByClass(m21.stream.Measure):
            notes = list(measure.notes)
            i = 0
            while i < len(notes):
                key = _tuplet_key(notes[i])
                if key is None:
                    i += 1
                    continue
                j = i + 1
                while j < len(notes) and _tuplet_key(notes[j]) == key:
                    j += 1
                run = notes[i:j]
                if len(run) >= 2:
                    for k, n in enumerate(run):
                        t = n.duration.tuplets[0]
                        t.bracket = True
                        if k == 0:
                            t.type = 'start'
                        elif k == len(run) - 1:
                            t.type = 'stop'
                        else:
                            t.type = None
                i = j


def export_score(quantized, tempo, out_base, title='Transcription'):
    """
    Write MusicXML (+ MIDI when possible). Returns dict of written paths.

    `out_base` is a path without extension, e.g. 'uploads/score_ab12'.
    """
    os.makedirs(os.path.dirname(out_base) or '.', exist_ok=True)
    score = build_score(quantized, tempo, title=title)

    paths = {}
    notated = _notate(score)

    xml_path = out_base + '.musicxml'
    try:
        notated.write('musicxml', fp=xml_path)
        paths['musicxml'] = xml_path
    except Exception:
        # retry with simplified durations
        for n in score.recurse().notes:
            n.duration = _make_duration(
                min(_SIMPLE_QLS, key=lambda v: abs(v - Fraction(n.duration.quarterLength)))
            )
        _notate(score).write('musicxml', fp=xml_path)
        paths['musicxml'] = xml_path

    try:
        mid_path = out_base + '.mid'
        score.write('midi', fp=mid_path)
        paths['midi'] = mid_path
    except Exception:
        pass

    svg_paths = render_svg(paths.get('musicxml'), out_base)
    if svg_paths:
        paths['svg_pages'] = svg_paths

    return paths


def render_svg(xml_path, out_base):
    """Engrave the MusicXML to SVG pages with verovio (for in-browser view)."""
    if not xml_path:
        return []
    try:
        import verovio
        tk = verovio.toolkit()
        if not tk.loadFile(xml_path):
            return []
        tk.setOptions({
            'pageWidth': 1800,
            'pageHeight': 2400,
            'scale': 42,
            'adjustPageHeight': True,
            'footer': 'none',
        })
        tk.redoLayout()
        pages = []
        for p in range(1, tk.getPageCount() + 1):
            svg_path = f'{out_base}_p{p}.svg'
            with open(svg_path, 'w') as f:
                f.write(tk.renderToSVG(p))
            pages.append(svg_path)
        return pages
    except Exception:
        return []
