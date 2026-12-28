"""
Sample bank: every single-note marimba recording we have, loaded once,
trimmed to the attack, resampled to 48 kHz mono and peak-normalised.

Sources
    data/raw/<Note>_<take>.m4a           your own recordings ("Fs4_03" → F#4)
    data/external/iowa/pernote/*.aif     Iowa MIS 2014, one note per file
    data/external/iowa/scales/*.aif      Iowa MIS 2013, one chromatic octave
                                         per file → split on onsets

The bank is cached in data/processed/bank.pkl because decoding ~400 files
takes a few minutes.  Delete the cache after adding recordings.
"""

from __future__ import annotations

import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
IOWA_DIR = ROOT / "data" / "external" / "iowa"
CACHE = ROOT / "data" / "processed" / "bank.pkl"

SR = 48000
MIDI_LO, MIDI_HI = 41, 96          # F2 .. C7 (56 classes)
MAX_SAMPLE_SEC = 2.5


@dataclass
class Sample:
    midi: int
    wave: np.ndarray          # float32 mono @ SR, starts at the attack
    source: str               # "raw" | "iowa"
    rec_id: str               # unique per physical recording (split unit)

    @property
    def dur(self) -> float:
        return len(self.wave) / SR


# ---------------------------------------------------------------- parsing

_NOTE_RE = re.compile(r"^([A-Ga-g])([sb#]?)(-?\d)$")


def note_name_to_midi(name: str) -> int | None:
    m = _NOTE_RE.match(name.strip())
    if not m:
        return None
    letter, acc, octv = m.groups()
    acc = {"s": "#", "#": "#", "b": "b", "": ""}[acc]
    try:
        return int(librosa.note_to_midi(f"{letter.upper()}{acc}{octv}"))
    except Exception:  # noqa: BLE001
        return None


def parse_raw_stem(stem: str) -> int | None:
    """'Fs4_03' → 66"""
    return note_name_to_midi(stem.split("_")[0])


def parse_iowa_pernote(stem: str) -> int | None:
    """'Marimba.cord.ff.Db2.stereo' → 37"""
    parts = stem.split(".")
    for p in parts:
        m = note_name_to_midi(p)
        if m is not None:
            return m
    return None


def parse_iowa_scale(stem: str) -> tuple[int, int] | None:
    """'Marimba.yarn.mf.C2B2' → (36, 47); 'Marimba.yarn.mf.C7' → (96, 96)"""
    tail = stem.split(".")[-1]
    m = re.match(r"^([A-G][b#]?\d)([A-G][b#]?\d)?$", tail)
    if not m:
        return None
    lo = note_name_to_midi(m.group(1))
    hi = note_name_to_midi(m.group(2)) if m.group(2) else lo
    if lo is None or hi is None:
        return None
    return lo, hi


# ---------------------------------------------------------------- audio

def _trim_to_attack(x: np.ndarray, sr: int = SR, max_sec: float = MAX_SAMPLE_SEC,
                    pre_ms: float = 3.0) -> np.ndarray | None:
    if len(x) == 0:
        return None
    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        return None
    env = np.abs(x)
    above = np.where(env > 0.02 * peak)[0]
    if len(above) == 0:
        return None
    start = max(0, int(above[0]) - int(pre_ms * 1e-3 * sr))
    end = min(len(x), start + int(max_sec * sr))
    y = x[start:end].astype(np.float32)
    # fade out the tail so truncated rings don't click
    fade = min(len(y), int(0.05 * sr))
    if fade > 1:
        y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    y /= (np.max(np.abs(y)) + 1e-9)
    return y


def _load_mono(path: Path, sr: int = SR) -> np.ndarray:
    x, _ = librosa.load(str(path), sr=sr, mono=True)
    return x.astype(np.float32)


def _segment_scale(x: np.ndarray, n_notes: int, sr: int = SR) -> list[np.ndarray] | None:
    """Split a 'C2 .. B2' scale file into its notes using onsets.
    Returns None unless exactly n_notes attacks are found."""
    hop = 512
    oenv = librosa.onset.onset_strength(y=x, sr=sr, hop_length=hop)
    frames = librosa.onset.onset_detect(
        onset_envelope=oenv, sr=sr, hop_length=hop, units="frames",
        backtrack=False, pre_max=20, post_max=20, pre_avg=100, post_avg=100,
        delta=0.0, wait=int(1.0 * sr / hop),  # notes are seconds apart
    )
    if len(frames) == 0:
        return None
    strengths = oenv[frames]
    # keep the n strongest, in time order
    keep = np.sort(frames[np.argsort(strengths)[::-1][:n_notes]])
    if len(keep) != n_notes:
        return None
    # sanity: attacks should be roughly evenly spaced
    gaps = np.diff(keep) * hop / sr
    if len(gaps) and (gaps.min() < 1.0 or gaps.max() > 5 * np.median(gaps)):
        return None
    bounds = list(keep * hop) + [len(x)]
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        a = max(0, int(a) - int(0.05 * sr))
        segs.append(x[a:int(b)])
    return segs


# ---------------------------------------------------------------- bank

def _collect_raw(verbose: bool) -> list[Sample]:
    out = []
    for f in sorted(RAW_DIR.glob("*.m4a")):
        midi = parse_raw_stem(f.stem)
        if midi is None or not (MIDI_LO <= midi <= MIDI_HI):
            if verbose:
                print(f"  skip {f.name}: unparsable/out of range")
            continue
        y = _trim_to_attack(_load_mono(f))
        if y is None:
            continue
        out.append(Sample(midi, y, "raw", f"raw/{f.stem}"))
    return out


def _collect_iowa(verbose: bool) -> list[Sample]:
    out = []
    pernote = IOWA_DIR / "pernote"
    for f in sorted(pernote.glob("*.aif*")) if pernote.exists() else []:
        midi = parse_iowa_pernote(f.stem)
        if midi is None or not (MIDI_LO <= midi <= MIDI_HI):
            continue
        y = _trim_to_attack(_load_mono(f))
        if y is None:
            continue
        out.append(Sample(midi, y, "iowa", f"iowa/{f.stem}"))

    scales = IOWA_DIR / "scales"
    for f in sorted(scales.glob("*.aif*")) if scales.exists() else []:
        rng = parse_iowa_scale(f.stem)
        if rng is None:
            continue
        lo, hi = rng
        n = hi - lo + 1
        x = _load_mono(f)
        segs = [x] if n == 1 else _segment_scale(x, n)
        if segs is None:
            if verbose:
                print(f"  skip {f.name}: could not find {n} attacks")
            continue
        for i, seg in enumerate(segs):
            midi = lo + i
            if not (MIDI_LO <= midi <= MIDI_HI):
                continue
            y = _trim_to_attack(seg)
            if y is None:
                continue
            out.append(Sample(midi, y, "iowa", f"iowa/{f.stem}#{midi}"))
    return out


def build_bank(use_cache: bool = True, verbose: bool = True) -> list[Sample]:
    if use_cache and CACHE.exists():
        with open(CACHE, "rb") as fh:
            bank = pickle.load(fh)
        if verbose:
            print(f"Loaded sample bank from cache: {len(bank)} samples")
        return bank

    if verbose:
        print("Building sample bank ...")
    bank = _collect_raw(verbose)
    if verbose:
        print(f"  raw:  {len(bank)} samples")
    iowa = _collect_iowa(verbose)
    if verbose:
        print(f"  iowa: {len(iowa)} samples")
    bank += iowa

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(bank, fh, protocol=pickle.HIGHEST_PROTOCOL)
    if verbose:
        print(f"Cached → {CACHE}")
    return bank


def by_midi(bank: list[Sample]) -> dict[int, list[Sample]]:
    d: dict[int, list[Sample]] = defaultdict(list)
    for s in bank:
        d[s.midi].append(s)
    return dict(d)


def split_bank(bank: list[Sample], seed: int = 42,
               n_val: int = 1, n_test: int = 1) -> dict[str, list[Sample]]:
    """
    Recording-level split.  For every pitch, whole recordings go to exactly
    one of train / val / test, so no window of a test recording is ever
    seen in training.  Each split keeps at least one recording per pitch
    whenever there are ≥3 recordings of it.
    """
    rng = np.random.default_rng(seed)
    splits: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    for midi, samples in sorted(by_midi(bank).items()):
        recs = sorted({s.rec_id for s in samples})
        rng.shuffle(recs)
        if len(recs) >= 3:
            test_ids = set(recs[:n_test])
            val_ids = set(recs[n_test:n_test + n_val])
        else:
            test_ids, val_ids = set(), set()
        for s in samples:
            if s.rec_id in test_ids:
                splits["test"].append(s)
            elif s.rec_id in val_ids:
                splits["val"].append(s)
            else:
                splits["train"].append(s)
    return splits


def pitch_sanity_report(bank: list[Sample]) -> None:
    """Warn when a sample's strongest CQT bin disagrees with its label
    (catches misnamed files)."""
    from preprocessing import cqt  # local import: preprocessing prints a lot
    import contextlib, io
    bad = 0
    for s in bank:
        seg = s.wave[: int(0.4 * SR)]
        with contextlib.redirect_stdout(io.StringIO()):
            C = np.abs(cqt(seg, SR))
        prof = C.mean(axis=1)
        top = int(np.argmax(prof)) + MIDI_LO
        if (top - s.midi) % 12 != 0:
            bad += 1
            print(f"  ? {s.rec_id}: labelled {s.midi}, strongest bin {top}")
    print(f"pitch sanity: {bad}/{len(bank)} samples flagged")


if __name__ == "__main__":
    bank = build_bank(use_cache=False)
    cov = by_midi(bank)
    missing = [m for m in range(MIDI_LO, MIDI_HI + 1) if m not in cov]
    print(f"{len(bank)} samples, {len(cov)} / {MIDI_HI - MIDI_LO + 1} pitches covered")
    if missing:
        print("missing pitches:", missing)
    print("per-pitch count: min", min(len(v) for v in cov.values()),
          "max", max(len(v) for v in cov.values()))
    sp = split_bank(bank)
    print({k: len(v) for k, v in sp.items()})
    pitch_sanity_report(bank)
