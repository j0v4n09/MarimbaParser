import numpy as np

from preprocessing import load, cqt, amp_to_db, normalize, make_windows, crop_to_note
import librosa
MIDI_OFFSET = 41   # F2
N_CLASSES = 56
HOP_LENGTH = 512
SR = 48000

def load_inference(file_path):
    import librosa
    x, sr = librosa.load(file_path, sr=48000)   
    return x, sr

def predict_probs(wav_path, model, n_frames=15, align="center"):
    """Smoothed per-frame note probabilities (n_frames_total × 56).

    Frame t corresponds to time t * HOP_LENGTH / SR seconds.
    The current pitch weights were trained on centered windows.
    """
    print(f"Loading Audio {wav_path}")
    audio, sr = load_inference(wav_path)

    C = cqt(audio, sr)
    C_db = amp_to_db(C)
    C_norm = normalize(C_db)
    windows = make_windows(C_norm, n_frames, align=align)

    print(f"Running inference on {len(windows)} frames...")
    probs = model.predict(windows, verbose=0)
    return smooth_predictions(probs, window=1)


def sequence_from_probs(probs, threshold):
    """Threshold the probability matrix into a per-frame note sequence."""
    active = probs > threshold
    note_sequence = []
    for t in range(len(active)):
        time_sec = t * HOP_LENGTH / SR
        midi_notes = [
            MIDI_OFFSET + k
            for k in np.where(active[t])[0]
        ]
        note_sequence.append((time_sec, midi_notes))
    return note_sequence


def predict_notes(wav_path, model, threshold = 0.95, n_frames = 15):
    probs = predict_probs(wav_path, model, n_frames)
    return sequence_from_probs(probs, threshold)


def notes_at_onsets(probs, onsets, threshold=0.5, look=(0.01, 0.08),
                    rise_min=0.10, pre_frames=6):
    """
    Onset-conditioned pitch readout.

    Timing comes from detected attacks. The struck note is the class whose
    probability rose at that attack, not a bar that is still ringing from
    the previous stroke. A second pitch is kept when it rose with the first,
    which is the double-stop case.
    """
    frame_dt = HOP_LENGTH / SR
    events = []
    last_kept = []
    for t in onsets:
        t = float(t)
        a = int(round((t + look[0]) / frame_dt))
        b = int(round((t + look[1]) / frame_dt))
        a = max(0, min(a, len(probs) - 1))
        b = max(a + 1, min(b, len(probs)))
        pre_a = max(0, a - pre_frames)
        peak = probs[a:b].max(axis=0)
        pre = probs[pre_a:max(pre_a + 1, a)].mean(axis=0)
        rise = peak - pre
        cand = np.where((peak >= threshold) & (rise >= rise_min))[0]
        if len(cand) == 0:
            # A repeated bar can stay loud, so the rise is small. Keep the
            # previous pitch only when this attack still has it near the top.
            k_peak = int(np.argmax(peak))
            if (
                last_kept
                and k_peak in last_kept
                and peak[k_peak] >= threshold
                and rise[k_peak] >= 0.02
            ):
                cand = np.array([k_peak])
            else:
                k_rise = int(np.argmax(rise))
                if rise[k_rise] >= rise_min and peak[k_rise] >= max(0.30, 0.6 * threshold):
                    cand = np.array([k_rise])
        if len(cand) == 0:
            last_kept = []
            continue
        order = cand[np.argsort(rise[cand])[::-1]]
        kept = [int(order[0])]
        for k in order[1:]:
            k = int(k)
            if rise[k] < 0.62 * rise[kept[0]] or peak[k] < threshold:
                continue
            if any(abs(k - other) in (1, 24) for other in kept):
                continue
            kept.append(k)
            if len(kept) >= 3:
                break
        last_kept = kept
        for k in kept:
            j = b
            while j < len(probs) and probs[j, k] >= 0.5 * threshold:
                j += 1
            events.append({
                'start': t,
                'end': max(t + frame_dt, j * frame_dt),
                'midi': int(MIDI_OFFSET + k),
                'peak': float(peak[k]),
            })
    return events


def fallback_events(events, onsets, window=0.09):
    """Old-path events whose attack no flux onset explains (soft notes the
    onset detector missed entirely)."""
    if not len(onsets):
        return list(events)
    on = np.sort(np.asarray(onsets, dtype=float))
    out = []
    for ev in events:
        start = ev['start'] if isinstance(ev, dict) else float(ev[0])
        i = np.searchsorted(on, start)
        near = min(
            (abs(float(on[j]) - start) for j in (i - 1, i) if 0 <= j < len(on)),
            default=float('inf'),
        )
        if near > window:
            out.append(ev)
    return out

def print_events(events):
    print(f"\n{'─'*52}")
    print(f"  {'START':>7}  {'END':>7}  {'DUR':>6}  {'NOTE':<8}")
    print(f"{'─'*52}")

    prev_start = None
    for start, end, midi in events:
        name = midi_to_name(midi)
        dur = end - start

        # print a blank line between notes that are far apart (gap > 0.2s)
        if prev_start is not None and start - prev_start > 0.5:
            print()

        print(f"  {start:>7.3f}  {end:>7.3f}  {dur:>6.3f}  {name:<8}")
        prev_start = start

    print(f"{'─'*52}")
    print(f"  {len(events)} note events detected\n")

def midi_to_name(midi_number):
    midi_number = int(midi_number)
    note_names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
    octave = (midi_number // 12) - 1
    name = note_names[midi_number % 12]
    return f"{name}{octave}"

def consolidate_notes(note_sequence, min_duration=0.1):
    if not note_sequence:
        return []
    
    events = []
    active = {}
    
    for time_sec, midi_notes in note_sequence:
        current = set(int(m) for m in midi_notes)
        previous = set(active.keys())
        
        for note in previous - current:
            start = active.pop(note)
            if time_sec - start >= min_duration:
                events.append((start, time_sec, note))
        
        for note in current - previous:
            active[note] = time_sec
    
    last_time = note_sequence[-1][0]
    for note, start in active.items():
        if last_time - start >= min_duration:
            events.append((start, last_time, note))
    
    events.sort(key=lambda e: e[0])
    return events

def merge_short_gaps(events, max_gap=0.3):
    if not events:
        return events
    merged = [list(events[0])]
    for start, end, midi in events[1:]:
        prev = merged[-1]
        if midi == prev[2] and start - prev[1] < max_gap:
            prev[1] = end   # extend previous event
        else:
            merged.append([start, end, midi])
    return [tuple(e) for e in merged]


"""
It averages the model's probability predictions 
over a sliding window of frames to smooth out sudden spikes and dips.

"""

def smooth_predictions(probs, window=5):
    smoothed = np.zeros_like(probs)

    kernel = np.ones(window) / window

    for note in range(probs.shape[1]):
        smoothed[:, note] = np.convolve(
            probs[:, note],
            kernel,
            mode="same"
        )
    return smoothed

if __name__ == '__main__':
    print("Loading model...")
    import tensorflow as tf
    model = tf.keras.models.load_model('best_model_v2.keras')
    print("Model loaded")


    note_sequence = predict_notes('audio/Broccoli.m4a', model, threshold=0.93, n_frames=15)
    events = consolidate_notes(note_sequence, min_duration = 0.03)
    events = merge_short_gaps(events, max_gap=0.01)

    print_events(events)

    # print(f"\nConsolidated note events:")
    # print(f"{'Start':<10} {'End':<10} {'Duration':<12} {'Note'}")
    # print("-" * 40)
    # for start, end, midi in events:
    #     duration = end - start
    #     name = midi_to_name(midi)
    #     print(f"{start:<10.3f} {end:<10.3f} {duration:<12.3f} {name}")