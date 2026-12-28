import librosa
import numpy as np
import matplotlib.pyplot as plt
from preprocessing import preprocess_file, note_to_midi

test_files = [
    "data/raw/F2_01.m4a",
    "data/raw/F2_02.m4a",
    "data/raw/F2_03.m4a",
    "data/raw/F2_04.m4a",
    "data/raw/F2_05.m4a",
]

fig, axes = plt.subplots(len(test_files), 2, figsize=(14, 4 * len(test_files)))

for i, file in enumerate(test_files):
    windows, labels = preprocess_file(file)
    note_name = file.split('/')[-1].replace('.m4a', '').split('_')[0]
    midi = note_to_midi(note_name)
    expected_bin = midi - 41

    mid = len(windows) // 2
    cqt_slice = windows[mid, :, :, 0]

    axes[i, 0].imshow(cqt_slice, aspect='auto', origin='lower', cmap='magma')
    axes[i, 0].axhline(y=expected_bin, color='cyan', linewidth=2, label=f'expected bin {expected_bin}')
    axes[i, 0].set_title(f'{file.split("/")[-1]} — CQT window')
    axes[i, 0].set_ylabel('bin (semitone)')
    axes[i, 0].set_xlabel('time frame')
    axes[i, 0].legend()

    axes[i, 1].bar(range(56), labels[0])
    axes[i, 1].axvline(x=expected_bin, color='red', linewidth=2, label=f'expected bin {expected_bin}')
    axes[i, 1].set_title(f'{file.split("/")[-1]} — label')
    axes[i, 1].set_xlabel('bin')
    axes[i, 1].set_ylabel('value')
    axes[i, 1].legend()

    print(f"\n--- {file.split('/')[-1]} ---")
    print(f"  MIDI:          {midi}")
    print(f"  Expected bin:  {expected_bin}")        # should be 0 for F2
    print(f"  Label hot at:  {np.where(labels[0])[0]}")  # should be [0]
    print(f"  Windows shape: {windows.shape}")            # (T, 56, 9, 1)
    print(f"  Window count:  {len(windows)}")

plt.tight_layout()
plt.show()