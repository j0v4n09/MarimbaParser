# main.py
import sys
import librosa
import tensorflow as tf

from pitch_engines import detect_pitch_events
from rhythm import analyze_rhythm, print_rhythm_report
from utils import SR


def run(
    wav_path,
    model_path='best_model_v2.keras',
    threshold=0.93,
    n_frames=15,
    tempo=None,
    instrument_mode='auto',
    pitch_engine='custom',
    skip_pitch=False,
):
    """
    Full transcription pipeline: pitch (optional) → rhythm → instruments.

    instrument_mode:
      'auto'     — pitch model + percussion onsets, classify each hit
      'marimba'  — pitch only, force marimba labels
      'drumline' — percussion onsets only (snare / bass / quads)

    pitch_engine: 'custom' (trained CNN) or 'basic_pitch' (Spotify)
    """
    pitch_events = None
    audio, sr = librosa.load(wav_path, sr=SR)

    if not skip_pitch and instrument_mode != 'drumline':
        model = None
        if pitch_engine == 'custom':
            print(f"Loading model: {model_path}")
            model = tf.keras.models.load_model(model_path)
            print("Model loaded\n")

        pitch_events = detect_pitch_events(
            pitch_engine, wav_path,
            model=model, audio=audio, sr=sr, threshold=threshold,
        )
        print(f"\n{len(pitch_events)} note events detected ({pitch_engine})")

    print(f"\nRunning rhythm pipeline (mode={instrument_mode})...")
    result = analyze_rhythm(
        audio=audio,
        sr=sr,
        pitch_events=pitch_events,
        tempo=tempo,
        instrument_mode=instrument_mode,
    )
    print_rhythm_report(result)

    return result


if __name__ == '__main__':
    # usage:
    #   python main.py [audio] [--drumline|--marimba] [--tempo BPM]
    #                   [--basic-pitch|--custom]
    wav = 'audio/test_note2.m4a'
    mode = 'auto'
    tempo = None
    pitch_engine = 'custom'
    args = sys.argv[1:]
    positional = [a for a in args if not a.startswith('--')]
    if positional:
        wav = positional[0]
    if '--drumline' in args:
        mode = 'drumline'
    if '--marimba' in args:
        mode = 'marimba'
    if '--basic-pitch' in args:
        pitch_engine = 'basic_pitch'
    if '--custom' in args:
        pitch_engine = 'custom'
    if '--tempo' in args:
        i = args.index('--tempo')
        tempo = float(args[i + 1])

    run(wav, tempo=tempo, instrument_mode=mode, pitch_engine=pitch_engine)
