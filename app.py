"""
MarimbaParser web UI — FastAPI backend.

Run:
    .venv/bin/python app.py
    # → http://127.0.0.1:7860
"""

from __future__ import annotations

import json
import os
import tempfile
import traceback
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from utils import SR

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
UPLOADS = ROOT / "uploads"
UPLOADS.mkdir(exist_ok=True)

app = FastAPI(title="MarimbaParser")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

_model = None

# which pitch model the "custom" engine uses; override with e.g.
#   MARIMBA_MODEL=best_model_v3.keras .venv/bin/uvicorn app:app
DEFAULT_MODEL = os.environ.get("MARIMBA_MODEL", "best_model_v4.keras")


def get_model(model_path: str = None):
    global _model
    if _model is None:
        import tensorflow as tf
        path = ROOT / (model_path or DEFAULT_MODEL)
        print(f"Loading pitch model {path.name}")
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")
        _model = tf.keras.models.load_model(str(path))
    return _model


def _json_safe(obj):
    """Convert numpy types for JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int, float)):
        return obj
    return str(obj)


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/sample")
def sample_take():
    path = ROOT / "audio" / "Broccoli.m4a"
    if not path.exists():
        raise HTTPException(404, "sample take is missing")
    return FileResponse(path, media_type="audio/mp4", filename="Broccoli.m4a")


@app.get("/api/health")
def health():
    from instrument import load_drum_model
    return {
        "ok": True,
        "model_loaded": _model is not None,
        "pitch_model": DEFAULT_MODEL,
        "drum_model": load_drum_model() is not None,
    }


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    tempo: str = Form(""),
    threshold: str = Form("0.70"),
    pitch_engine: str = Form("custom"),
):
    if mode not in ("auto", "marimba", "drumline"):
        raise HTTPException(400, "mode must be auto, marimba, or drumline")

    from pitch_engines import ENGINES, detect_pitch_events
    engine = (pitch_engine or "custom").lower().strip()
    if engine not in ENGINES:
        raise HTTPException(400, f"pitch_engine must be one of {list(ENGINES)}")

    tempo_val = None
    if tempo.strip():
        try:
            tempo_val = float(tempo)
        except ValueError:
            raise HTTPException(400, "tempo must be a number")

    try:
        thresh = float(threshold)
    except ValueError:
        raise HTTPException(400, "threshold must be a number")

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty file")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=UPLOADS) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    try:
        import librosa
        from rhythm import analyze_rhythm

        y, sr = librosa.load(tmp_path, sr=SR)
        duration = float(len(y) / sr)

        pitch_events = None
        if mode != "drumline":
            model = get_model() if engine == "custom" else None
            pitch_events = detect_pitch_events(
                engine, tmp_path,
                model=model, audio=y, sr=sr, threshold=thresh,
            )

        result = analyze_rhythm(
            audio=y,
            sr=sr,
            pitch_events=pitch_events,
            tempo=tempo_val,
            instrument_mode=mode,
        )

        quantized = result.get("quantized") or []
        events = result.get("events") or []

        # sheet-music export
        score_urls = {}
        if quantized:
            try:
                import uuid
                from score import export_score
                token = uuid.uuid4().hex[:12]
                title = Path(file.filename or "Transcription").stem
                paths = export_score(
                    quantized, float(result["tempo"]),
                    str(UPLOADS / f"score_{token}"), title=title,
                )
                for kind, p in paths.items():
                    if kind == "svg_pages":
                        score_urls["svg_pages"] = [
                            f"/api/score/{Path(sp).name}" for sp in p
                        ]
                    else:
                        score_urls[kind] = f"/api/score/{Path(p).name}"
            except Exception:
                traceback.print_exc()

        from instrument import load_drum_model
        payload = {
            "filename": file.filename,
            "mode": mode,
            "pitch_engine": engine,
            "drum_model": load_drum_model() is not None,
            "tempo": float(result["tempo"]),
            "duration": duration,
            "instruments": result.get("instruments") or {},
            "events": _json_safe(events),
            "quantized": _json_safe(quantized),
            "pitch_count": len(pitch_events) if pitch_events else 0,
            "hit_count": len(quantized) if quantized else len(events),
            "score": score_urls,
        }
        return payload
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.get("/api/score/{fname}")
def download_score(fname: str):
    if not fname.startswith("score_") or "/" in fname or ".." in fname:
        raise HTTPException(404, "not found")
    path = UPLOADS / fname
    if not path.exists() or path.suffix not in (".musicxml", ".mid", ".svg"):
        raise HTTPException(404, "not found")
    media = {
        ".musicxml": "application/vnd.recordare.musicxml+xml",
        ".mid": "audio/midi",
        ".svg": "image/svg+xml",
    }[path.suffix]
    return FileResponse(path, media_type=media, filename=fname)


def main():
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=7860, reload=False)


if __name__ == "__main__":
    main()
