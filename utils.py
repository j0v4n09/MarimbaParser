"""Shared constants and helpers."""

MIDI_OFFSET = 41  # F2
N_CLASSES = 56    # F2–C7
SR = 48000
HOP_LENGTH = 512

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

INSTRUMENTS = ('marimba', 'snare', 'bass', 'quads', 'unknown')


def midi_to_name(midi_number):
    midi_number = int(midi_number)
    octave = (midi_number // 12) - 1
    name = NOTE_NAMES[midi_number % 12]
    return f"{name}{octave}"


def frames_to_time(frames, sr=SR, hop_length=HOP_LENGTH):
    return frames * hop_length / sr


def time_to_frames(times, sr=SR, hop_length=HOP_LENGTH):
    import numpy as np
    return np.round(np.asarray(times) * sr / hop_length).astype(int)
