"""
Download free marimba sample sets for training.

University of Iowa Musical Instrument Samples (free, no restrictions):
  https://theremin.music.uiowa.edu/mis.html

  2014 set — one file per note, ff dynamic, three mallet types
  2013 set — one file per chromatic octave (C..B), pp / mf / ff;
             split into notes by onset in samples.py

Run:
    .venv/bin/python download_data.py
"""

from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IOWA_DIR = ROOT / "data" / "external" / "iowa"

_BASE_2014 = "https://theremin.music.uiowa.edu/sound%20files/MIS%20Pitches%20-%202014/Percussion/Marimba/"
_BASE_2013 = "https://theremin.music.uiowa.edu/sound%20files/MIS/Percussion/Marimba/"

IOWA_ZIPS = {
    # per-note files
    "pernote": [
        _BASE_2014 + "Marimba.yarn.ff.stereo.zip",
        _BASE_2014 + "Marimba.cord.ff.stereo.zip",
        _BASE_2014 + "Marimba.rubber.ff.stereo.zip",
    ],
    # octave-scale files (segmented later)
    "scales": [
        _BASE_2013 + f"Marimba.{mallet}.{dyn}.zip"
        for mallet in ("yarn", "cord", "rubber")
        for dyn in ("pp", "mf", "ff")
    ],
}


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached   {dest.name}")
        return dest
    print(f"  fetching {dest.name} ...", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 1e6:6.1f} / {total / 1e6:6.1f} MB", end="", flush=True)
    print()
    tmp.rename(dest)
    return dest


def _extract(zip_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if (info.is_dir() or "__MACOSX" in info.filename
                    or name.startswith("._")
                    or not name.lower().endswith((".aif", ".aiff", ".wav"))):
                continue
            target = out_dir / name
            if not target.exists():
                with z.open(info) as src, open(target, "wb") as dst:
                    dst.write(src.read())
            n += 1
    return n


def download_iowa(include_scales: bool = True) -> None:
    zips_dir = IOWA_DIR / "_zips"
    for group, urls in IOWA_ZIPS.items():
        if group == "scales" and not include_scales:
            continue
        out_dir = IOWA_DIR / group
        print(f"\n[{group}] → {out_dir}")
        for url in urls:
            name = url.rsplit("/", 1)[-1]
            try:
                zp = _download(url, zips_dir / name)
            except Exception as e:  # noqa: BLE001
                print(f"  !! failed {name}: {e}")
                continue
            n = _extract(zp, out_dir)
            print(f"  extracted {n:3d} audio files from {name}")


if __name__ == "__main__":
    scales = "--no-scales" not in sys.argv
    download_iowa(include_scales=scales)
    print("\nDone. Next: .venv/bin/python dataset.py")
