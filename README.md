# MarimbaParser

MarimbaParser turns a marimba or drumline recording into a quantized hit list and a printable score.

![Score written from the included sample recording](docs/score.jpg)

Upload a take, choose marimba, drumline, or both, and the app writes MusicXML, MIDI, and an engraved page. Marimba attacks are picked from the onset envelope, then each stroke is named by the bar whose energy rose, including the partial two octaves up. The CNN-GRU model fills an attack only when that rise is too weak to name. Rhythm is fitted to a beat grid that can include tuplets. Unpitched hits are labeled snare, bass, or quads.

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

The default pitch weights are `best_model_v2.keras`. Override with `MARIMBA_MODEL`.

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
