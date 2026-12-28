import librosa
import numpy as np
import pathlib


MIDI_OFFSET = 41   # F2
N_CLASSES = 56 # F2 to C7

""""
Load audio file and return waveform and sample rate
wave form is a 1D numpy array of audio samples
Audio samples represent the amplitude of the audio signal at each point in time
"""
def load(file_path):
    print("load started")

    x, sr = librosa.load(file_path, sr=None)
    print(f"  native sr: {sr}, duration: {len(x)/sr:.2f}s")

    return x, sr

"""
Get the note name from the filename
The filename is expected to be in the format "noteoctave_recordingNumber.wav"
"""
def parse_filename(file_path):
    print("parse_filename started")

    filename = pathlib.Path(file_path).stem
    note = filename.split('_')[0]
    return note


"""
Make windows of the CQT representation of the audio signal
C is a 2D numpy array of shape (n_bins, n_frames)
n_frames is the number of frames in each window
The windows are created by padding the CQT representation and then sliding a window of size n_frames
over the padded CQT representation. The windows are returned as a 4D numpy array of shape (n_windows, n_bins, n_frames, 1)
"""
def make_windows(C, n_frames=15, align="center", lookback=3):
    """Stack CQT frames into model windows.

    center: the labeled frame sits in the middle, so the window sees the
    previous attack and the next one.
    attack: a few frames of pre-roll, then the rest of the window after the
    labeled frame, so an onset window is mostly the note that just started.
    """
    print("make_windows started")
    if align == "attack":
        left = lookback
        right = n_frames - lookback
    else:
        left = n_frames // 2
        right = n_frames - left
    C_padded = np.pad(C, ((0, 0), (left, right)), mode="edge")
    windows = []
    for t in range(C.shape[1]):
        w = C_padded[:, t:t + n_frames]
        windows.append(w[..., np.newaxis])

    return np.array(windows)


"""
CQT (Constant-Q Transform) is a time-frequency representation of the audio signal
It is similar to the Short-Time Fourier Transform (STFT) but with a logarithmic frequency scale, 
which is more suitable for musical signals. The CQT representation is computed using the librosa
library's cqt function, which takes the audio signal, sample rate, hop length, number of bins, 
and bins per octave as input and returns the CQT representation as a 2D numpy array of shape (n_bins, n_frames)

frequency bins represent the different frequencies in the audio signal, and the frames represent the different time segments of the audio signal.
"""

def cqt(x, sr, hop_length=512, n_bins=56, bins_per_octave=12):
    print("cqt started")
    C = librosa.cqt(
        y=x,
        sr=sr,
        hop_length=hop_length,
        fmin = librosa.note_to_hz('F2'),
        n_bins=n_bins,
        bins_per_octave=bins_per_octave
    )
    return C

"""
Convert the amplitude of the CQT representation to decibels (dB) and normalize it to the range [0, 1]
The amplitude of the CQT representation is converted to decibels using the librosa library's amplitude_to_db function, which takes the amplitude of the CQT representation and a reference value as input
and returns the decibel representation of the CQT representation. The decibel representation is then normalized to the range [0, 1] by clipping the values to the range [-80, 0]
and then scaling the values to the range [0, 1] by adding 80 and dividing by 80. The normalized decibel representation is returned as a 2D numpy array of shape (n_bins, n_frames)

"""
def amp_to_db(C):
    print("amp_to_db started")
    C_db = librosa.amplitude_to_db(np.abs(C), ref=np.max)
    return C_db

def normalize(C_db):
    print("normalize started")
    C_db_norm = np.clip(C_db, -80, 0)
    C_norm = (C_db_norm + 80) / 80
    return C_norm

"""
Crop the audio signal to the first note onset and a fixed duration of 0.3 seconds
The first note onset is detected using the librosa library's onset_detect function, which takes the
audio signal, sample rate, and units as input and returns the onset times in samples. 
The audio signal is then cropped to the first onset time and a fixed duration of 0.3 seconds, 
and the cropped audio signal is returned as a 1D numpy array of audio samples
"""

def crop_to_note(x, sr, duration = 2.0):
    print("crop_to_note started")
    onsets = librosa.onset.onset_detect(
        y=x,
        sr=sr,
        units = 'samples',
        backtrack=True
    )
    if len(onsets) == 0:
        return x
    start = onsets[0]
    end = start + int(duration*sr)
    x_cropped = x[start:end]
    return x_cropped


"""
remove silence from the windows of the CQT representation of the audio signal
"""
def remove_silence(windows, threshold=0.01):
    print("remove_silence started")
    energy = np.sum(windows**2, axis=(1, 2, 3))
    mask = energy > threshold
    return windows[mask]


"""

"""
def note_to_midi(note_name):
    print("note_to_midi started")

    note_name = note_name.replace('s', '#')
    return librosa.note_to_midi(note_name)

def make_label(midi_number, n_classes=56, midi_offset = MIDI_OFFSET):
    print("make_label started")
    label = np.zeros(n_classes)
    idx = midi_number - midi_offset
    if 0 <= idx < n_classes:
        label[idx] = 1

    return label

def preprocess_file(file):
    waveform, sample_rate = load(file)
    print(f"  raw duration:     {len(waveform)/sample_rate:.2f}s")

    note = parse_filename(file)
    cropped_waveform = crop_to_note(waveform, sample_rate)
    print(f"  cropped duration: {len(cropped_waveform)/sample_rate:.2f}s")
    C = cqt(cropped_waveform, sample_rate)
    C_db = amp_to_db(C)
    C_norm = normalize(C_db)

    windows = make_windows(C_norm)
    windows = remove_silence(windows)

    midi_number = note_to_midi(note)
    label = make_label(midi_number)
    labels = np.repeat(label[np.newaxis, :], len(windows), axis=0)
    return windows, labels




