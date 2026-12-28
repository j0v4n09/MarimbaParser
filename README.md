# MarimbaParser

MarimbaParser turns a marimba or drumline recording into a quantized hit list and a printable score.

Upload a take, choose marimba, drumline, or both, and the app writes MusicXML, MIDI, and an engraved page. Marimba attacks are picked from the onset envelope, then each stroke is named by the bar whose energy rose, including the partial two octaves up. The CNN-GRU model fills an attack only when that rise is too weak to name. Rhythm is fitted to a beat grid that can include tuplets. Unpitched hits are labeled snare, bass, or quads.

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

## Limits

Octave ghosts and ringing overtones still happen on live recordings. The score follows attack timing, so a note that rings is written as the grid value of that stroke, not as its full sustain.
