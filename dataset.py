"""
Build the training set.

    1. load every single-note recording into a sample bank   (samples.py)
    2. split the bank by *recording*, per pitch, 70/15/15     (no leakage)
    3. render synthetic passages from each split's own bank   (synth.py)
    4. CQT → 15-frame windows, onset-window labels
    5. save float16 arrays to data/processed/

Run:
    .venv/bin/python dataset.py [--passages 300] [--seconds 8] [--seed 42]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from preprocessing import amp_to_db, cqt, make_windows, normalize
from samples import SR, build_bank, by_midi, split_bank
from synth import HOP, Note, frame_labels, onset_list, render_passage

OUT = Path(__file__).resolve().parent / "data" / "processed"
N_FRAMES = 15


def passage_to_windows(audio: np.ndarray, notes: list[Note]):
    with contextlib.redirect_stdout(io.StringIO()):
        C = cqt(audio, SR, hop_length=HOP)
        C_norm = normalize(amp_to_db(C))
        X = make_windows(C_norm, N_FRAMES, align="center")
    Y = frame_labels(notes, X.shape[0])
    return X.astype(np.float16), Y


def subsample_negatives(X, Y, rng, keep: float):
    """Keep every frame that has an active note (plus the 2 frames before an
    attack, which are the hard negatives) and a fraction of the rest."""
    pos = Y.any(axis=1)
    near = np.zeros_like(pos)
    on = np.where(pos & ~np.roll(pos, 1))[0]          # label rising edges
    for i in on:
        near[max(0, i - 2):i] = True
    mask = pos | near | (rng.random(len(pos)) < keep)
    return X[mask], Y[mask]


def build_split(name: str, bank, n_passages: int, seconds: float, rng,
                keep_neg: float, save_audio: int = 0):
    bm = by_midi(bank)
    Xs, Ys = [], []
    n_notes = 0
    audio_dir = OUT / f"{name}_passages"
    if save_audio:
        audio_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_passages):
        audio, notes = render_passage(bm, rng, duration=seconds)
        X, Y = passage_to_windows(audio, notes)
        X, Y = subsample_negatives(X, Y, rng, keep_neg)
        Xs.append(X)
        Ys.append(Y)
        n_notes += len(notes)
        if i < save_audio:
            sf.write(audio_dir / f"{i:03d}.wav", audio, SR)
            with open(audio_dir / f"{i:03d}.json", "w") as fh:
                json.dump({"onsets": onset_list(notes),
                           "notes": [n.__dict__ for n in notes]}, fh)
        if (i + 1) % 25 == 0 or i + 1 == n_passages:
            print(f"  {name}: {i + 1}/{n_passages} passages, "
                  f"{sum(len(x) for x in Xs)} windows, {n_notes} notes")
    X = np.concatenate(Xs)
    Y = np.concatenate(Ys)
    return X, Y, n_notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", type=int, default=300, help="train passages")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-neg", type=float, default=0.35)
    ap.add_argument("--rebuild-bank", action="store_true")
    args = ap.parse_args()

    bank = build_bank(use_cache=not args.rebuild_bank)
    splits = split_bank(bank, seed=args.seed)
    cov = {k: len(by_midi(v)) for k, v in splits.items()}
    print("recordings per split:", {k: len({s.rec_id for s in v}) for k, v in splits.items()})
    print("pitches covered per split:", cov)

    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"seed": args.seed, "seconds": args.seconds, "hop": HOP, "sr": SR,
            "n_frames": N_FRAMES, "splits": {}}

    plan = {
        "train": (args.passages, 0),
        "val": (max(20, args.passages // 8), 0),
        "test": (max(20, args.passages // 8), 20),   # keep 20 wavs for note-level eval
    }
    for name, (n, save_audio) in plan.items():
        print(f"\nRendering {name} ({n} passages × {args.seconds:.0f}s)")
        X, Y, n_notes = build_split(name, splits[name], n, args.seconds, rng,
                                    args.keep_neg, save_audio=save_audio)
        np.save(OUT / f"X_{name}.npy", X)
        np.save(OUT / f"Y_{name}.npy", Y)
        pos_frac = float(Y.any(axis=1).mean())
        meta["splits"][name] = {"windows": int(len(X)), "notes": n_notes,
                                "positive_frame_frac": pos_frac,
                                "recordings": sorted({s.rec_id for s in splits[name]})}
        print(f"  saved X_{name} {X.shape} ({X.nbytes / 1e6:.0f} MB), "
              f"positive frames {pos_frac:.1%}")

    with open(OUT / "meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"\nDone → {OUT}")


if __name__ == "__main__":
    main()
