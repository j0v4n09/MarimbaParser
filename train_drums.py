"""
Train the drumline onset classifier.

    ~/.venvs/marimba-train/bin/python train_drums.py

Writes data/processed/drum_model.npz (mean/std + softmax weights).
Uses real marimba recordings when the sample bank is cached, plus
synthetic bass / snare / quads / marimba hits.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from drum_synth import SYNTH, colour
from instrument import FEATURE_KEYS, extract_onset_features, feature_vector
from utils import SR

OUT = Path(__file__).resolve().parent / "data" / "processed" / "drum_model.npz"
LABELS = ("marimba", "snare", "bass", "quads")
N_PER = 500


def _onset_of(y: np.ndarray, sr: int = SR) -> float:
    peak = float(np.max(np.abs(y)))
    if peak < 1e-6:
        return 0.02
    i = int(np.argmax(np.abs(y) > 0.15 * peak))
    return max(0.005, i / sr)


def _real_marimba(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    try:
        from samples import build_bank
        bank = build_bank(use_cache=True, verbose=False)
    except Exception as e:  # noqa: BLE001
        print(f"  (no sample bank: {e})")
        return []
    raw = [s.wave for s in bank if s.source == "raw"] or [s.wave for s in bank]
    if not raw:
        return []
    out = []
    for _ in range(n):
        w = raw[int(rng.integers(len(raw)))]
        out.append(colour(w.copy(), rng))
    return out


def _make_hits(label: str, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    fn = SYNTH[label]
    return [colour(fn(rng), rng) for _ in range(n)]


def _features(waves: list[np.ndarray]) -> np.ndarray:
    rows = []
    for y in waves:
        f = extract_onset_features(y, SR, _onset_of(y))
        rows.append(feature_vector(f))
    return np.stack(rows)


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _train_softmax(X, Y, lr=0.4, epochs=400, l2=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    k = Y.max() + 1
    W = rng.normal(0, 0.05, (d, k)).astype(np.float64)
    b = np.zeros(k)
    Yoh = np.eye(k)[Y]
    for ep in range(epochs):
        P = _softmax(X @ W + b)
        grad = (P - Yoh) / n
        W -= lr * (X.T @ grad + l2 * W)
        b -= lr * grad.sum(axis=0)
        if ep in (0, 50, 150, 399):
            acc = (P.argmax(1) == Y).mean()
            print(f"  epoch {ep:3d}  acc={acc:.3f}")
    return W.astype(np.float32), b.astype(np.float32)


def main():
    rng = np.random.default_rng(7)
    X_list, y_list = [], []

    print("Synthesising drumline hits …")
    for i, lab in enumerate(LABELS):
        waves = _make_hits(lab, N_PER, rng)
        if lab == "marimba":
            extra = _real_marimba(N_PER, rng)
            print(f"  marimba: {N_PER} synth + {len(extra)} real")
            waves += extra
        else:
            print(f"  {lab}: {len(waves)} synth")
        X_list.append(_features(waves))
        y_list.append(np.full(len(waves), i, dtype=np.int64))

    X = np.concatenate(X_list).astype(np.float64)
    Y = np.concatenate(y_list)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xn = (X - mean) / std

    idx = rng.permutation(len(Xn))
    cut = int(0.85 * len(idx))
    tr, te = idx[:cut], idx[cut:]

    print("Fitting softmax …")
    W, b = _train_softmax(Xn[tr], Y[tr])
    pred = (Xn[te] @ W + b).argmax(1)
    acc = float((pred == Y[te]).mean())
    print(f"held-out accuracy: {acc:.3f}  ({len(te)} hits)")
    print("per class:")
    for i, lab in enumerate(LABELS):
        m = Y[te] == i
        if m.any():
            print(f"  {lab:<8} {(pred[m] == i).mean():.3f}  n={int(m.sum())}")
    print("confusion (rows=true):")
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for t, p in zip(Y[te], pred):
        cm[t, p] += 1
    print(cm)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, mean=mean.astype(np.float32), std=std.astype(np.float32),
             W=W, b=b, labels=np.array(LABELS), keys=np.array(FEATURE_KEYS),
             test_acc=np.array(acc))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
