# MarimbaParser

MarimbaParser turns a marimba or drumline recording into a quantized hit list and a printable score.

![Score written from the included sample recording](docs/score.jpg)

Upload a take, choose marimba, drumline, or both, and the app writes MusicXML, MIDI, and an engraved page. Marimba attacks are picked from the onset envelope, then each stroke is named by the bar whose energy rose, including the partial two octaves up. The CNN-GRU model fills an attack only when that rise is too weak to name and the same bar rose in the spectrum. Rhythm is fitted to a beat grid that can include tuplets. Unpitched hits are labeled snare, bass, or quads.

## Three attempts at the same recording

The first five seconds of `audio/Broccoli.m4a`, as each approach heard it.

| 1. Harmonic product spectrum | 2. CNN-GRU network alone | 3. Rising energy, network as backup |
| --- | --- | --- |
| ![](docs/attempt1.jpg) | ![](docs/attempt2.jpg) | ![](docs/attempt3.jpg) |

The network tends to lock onto bars that are still ringing. The current version names each stroke by the note whose energy just rose, and asks the network only when that rise is too weak.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

The web UI is built from `web/` into `static/`. After changing the interface:

```bash
cd web
npm install
npm run build
```

## Hosted demo

The hosted copy uses the same trained weights through `pitch_model.py`, which runs the network in NumPy because TensorFlow is too large for the host. `pyproject.toml` and `hosting/` are only for that copy. Uploads there are limited to 4.5 MB.

The default pitch weights are `best_model_v4.keras`. Override with `MARIMBA_MODEL`.

## Fast runs

Low bars through a phone mic can be louder two or three octaves up than at their own pitch, so fast runs were often read too high. `run_reader.py` starts from an average overtone shape, reads the run, re-measures the shape from what it just read, and repeats until it fits that marimba.

Checked against the sheet music on one 148-note excerpt: 77 notes right before, 117 after. The settings were chosen on the first 60 notes; on the other 88 it went from 40 to 65. It only takes over on fast single-note runs where it disagrees with the older rules, and one excerpt is a small test.

## What it expects

- A single player, close enough that attacks are clear
- Marimba mode for pitched exercises
- Drumline mode for battery parts
- An optional tempo if you already know the BPM

The included sample, `audio/Broccoli.m4a`, is a straight 16th-note marimba exercise near 140 BPM.

## Data

`samples.py` and `download_data.py` build the training bank from two sources: my own single-note recordings (56 notes, five strikes each) and the free [University of Iowa Musical Instrument Samples](https://theremin.music.uiowa.edu/mis.html).

## Limits

Octave ghosts and ringing overtones still happen on live recordings. The score follows attack timing, so a note that rings is written as the grid value of that stroke, not as its full sustain.
