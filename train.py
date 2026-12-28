"""
Train the pitch model (v3) on synthetic passages and evaluate it the way
the app actually uses it.

    .venv/bin/python train.py --online 300 [--epochs 30] [--batch 64]

--online N renders N fresh passages from the train bank every epoch (needs
data/processed/bank.pkl from dataset.py); without it the fixed X_train.npy
is used, which overfits within 2 epochs.

Outputs
    best_model_v3.keras     best val-loss checkpoint (what the app loads)
    training_history.png    loss / F1 curves
    eval_v3.json            frame-level + note-level metrics on the test split
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from model import build_model

PROC = Path(__file__).resolve().parent / "data" / "processed"


# ---------------------------------------------------------------- data

def load_split(name: str):
    X = np.load(PROC / f"X_{name}.npy", mmap_mode="r")
    Y = np.load(PROC / f"Y_{name}.npy")
    return X, Y.astype(np.float32)


def make_ds(X, Y, batch: int, shuffle: bool):
    """tf.data pipeline that upcasts float16 → float32 per batch, so the
    whole set never needs to live in RAM as float32."""
    idx = np.arange(len(X))

    def gen():
        order = np.random.permutation(idx) if shuffle else idx
        for i in range(0, len(order), batch):
            sel = np.sort(order[i:i + batch])
            yield X[sel].astype(np.float32), Y[sel]

    sig = (tf.TensorSpec((None,) + X.shape[1:], tf.float32),
           tf.TensorSpec((None, Y.shape[1]), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4)


def make_online_ds(batch: int, passages_per_epoch: int, seconds: float, seed: int,
                   keep_neg: float = 0.35, raw_boost: int = 1):
    """Infinite stream of windows from passages rendered on the fly from the
    *train* bank — fresh music every epoch, so the model cannot memorise a
    fixed set of passages.  Returns (dataset, steps_per_epoch).

    raw_boost: how many times more often your own recordings (data/raw) are
    drawn than external samples — matches the model to your instrument/mic."""
    from dataset import passage_to_windows, subsample_negatives
    from samples import build_bank, by_midi, split_bank
    from synth import render_passage

    bank = build_bank(use_cache=True, verbose=False)
    train_bank = split_bank(bank, seed=seed)["train"]
    if raw_boost > 1:
        train_bank = train_bank + [s for s in train_bank if s.source == "raw"] * (raw_boost - 1)
    bm = by_midi(train_bank)
    rng = np.random.default_rng(seed + 1)

    # estimate windows per passage once so steps_per_epoch is meaningful
    a, n = render_passage(bm, rng, duration=seconds)
    Xp, Yp = subsample_negatives(*passage_to_windows(a, n), rng, keep_neg)
    per_passage = len(Xp)
    steps = max(1, passages_per_epoch * per_passage // batch)

    def gen():
        pool_X, pool_Y = [], []
        while True:
            # render a few passages, shuffle their windows together, emit batches
            for _ in range(8):
                a, n = render_passage(bm, rng, duration=seconds)
                X, Y = subsample_negatives(*passage_to_windows(a, n), rng, keep_neg)
                pool_X.append(X.astype(np.float32)); pool_Y.append(Y)
            X = np.concatenate(pool_X); Y = np.concatenate(pool_Y)
            pool_X, pool_Y = [], []
            order = rng.permutation(len(X))
            for i in range(0, len(order) - batch + 1, batch):
                sel = order[i:i + batch]
                yield X[sel], Y[sel]

    sig = (tf.TensorSpec((None,) + Xp.shape[1:], tf.float32),
           tf.TensorSpec((None, Yp.shape[1]), tf.float32))
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(16)
    return ds, steps


# ---------------------------------------------------------------- metrics

def frame_prf(Y_true: np.ndarray, P: np.ndarray, th: float):
    pred = P >= th
    tp = np.sum(pred & (Y_true > 0.5))
    fp = np.sum(pred & (Y_true <= 0.5))
    fn = np.sum(~pred & (Y_true > 0.5))
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f = 2 * p * r / max(1e-9, p + r)
    return float(p), float(r), float(f)


def note_level_eval(model, thresholds, tol: float = 0.05):
    """Run the real inference path (predict_probs → notes_at_onsets) on the
    held-out test passages.  Two numbers per threshold:
      oracle  — onsets given (pure pitch accuracy)
      flux    — onsets from instrument.detect_percussion_onsets (full pipeline)
    """
    from instrument import detect_percussion_onsets
    from predict import notes_at_onsets, predict_probs
    import librosa

    pdir = PROC / "test_passages"
    wavs = sorted(pdir.glob("*.wav"))
    if not wavs:
        return {}
    cache = []
    for w in wavs:
        with open(w.with_suffix(".json")) as fh:
            gt = json.load(fh)["onsets"]
        with contextlib.redirect_stdout(io.StringIO()):
            probs = predict_probs(str(w), model)
        y, sr = librosa.load(str(w), sr=48000)
        flux = detect_percussion_onsets(y, sr)
        cache.append((gt, probs, flux))

    def score(events, gt):
        gt_notes = [(t, m) for t, ms in gt for m in ms]
        used = [False] * len(gt_notes)
        tp = 0
        for ev in events:
            for j, (t, m) in enumerate(gt_notes):
                if not used[j] and m == ev["midi"] and abs(t - ev["start"]) <= tol:
                    used[j] = True
                    tp += 1
                    break
        return tp, len(events) - tp, len(gt_notes) - tp

    out = {}
    for th in thresholds:
        agg = {"oracle": [0, 0, 0], "flux": [0, 0, 0]}
        for gt, probs, flux in cache:
            gt_on = [t for t, _ in gt]
            for key, onsets in (("oracle", gt_on), ("flux", flux)):
                ev = notes_at_onsets(probs, onsets, threshold=th)
                tp, fp, fn = score(ev, gt)
                for i, v in enumerate((tp, fp, fn)):
                    agg[key][i] += v
        res = {}
        for key, (tp, fp, fn) in agg.items():
            p = tp / max(1, tp + fp)
            r = tp / max(1, tp + fn)
            res[key] = {"precision": p, "recall": r,
                        "f1": 2 * p * r / max(1e-9, p + r)}
        out[f"{th:.2f}"] = res
    return out


# ---------------------------------------------------------------- train

def train(epochs: int, batch: int, out_name: str, lr: float,
          online: int = 0, seconds: float = 8.0, seed: int = 42, init: str | None = None,
          raw_boost: int = 1, eval_json: str = "eval_v3.json"):
    print("Loading dataset ...")
    X_val, Y_val = load_split("val")
    X_test, Y_test = load_split("test")
    val_ds = make_ds(X_val, Y_val, batch, shuffle=False)
    steps = None
    if online:
        print(f"  train: {online} freshly rendered passages per epoch")
        train_ds, steps = make_online_ds(batch, online, seconds, seed, raw_boost=raw_boost)
        print(f"  ≈ {steps} steps/epoch")
    else:
        X_train, Y_train = load_split("train")
        print(f"  train: {X_train.shape}")
        train_ds = make_ds(X_train, Y_train, batch, shuffle=True)
    print(f"  val: {X_val.shape}   test: {X_test.shape}")

    model = build_model()
    if init:
        model.load_weights(init)
        print(f"  initialised from {init}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.Precision(thresholds=0.5, name="prec"),
                 keras.metrics.Recall(thresholds=0.5, name="rec")],
    )
    model.summary()

    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        steps_per_epoch=steps,
        verbose=2,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                          restore_best_weights=True, verbose=1),
            keras.callbacks.ModelCheckpoint(out_name, monitor="val_loss",
                                            save_best_only=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                              patience=3, verbose=1),
        ],
    )

    # ------------------------------------------------ evaluation
    print("\nFrame-level test metrics")
    P = np.concatenate([model.predict(X_test[i:i + 2048].astype(np.float32), verbose=0)
                        for i in range(0, len(X_test), 2048)])
    frame = {}
    for th in (0.5, 0.7, 0.8, 0.9, 0.93):
        p, r, f = frame_prf(Y_test, P, th)
        frame[f"{th:.2f}"] = {"precision": p, "recall": r, "f1": f}
        print(f"  th={th:.2f}  P={p:.3f}  R={r:.3f}  F1={f:.3f}")

    print("\nNote-level test metrics (real inference path)")
    note = note_level_eval(model, thresholds=(0.5, 0.7, 0.8, 0.9, 0.93))
    for th, res in note.items():
        o, f = res["oracle"], res["flux"]
        print(f"  th={th}  oracle P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f}"
              f"   | flux P={f['precision']:.3f} R={f['recall']:.3f} F1={f['f1']:.3f}")
    if note:
        best = max(note.items(), key=lambda kv: kv[1]["flux"]["f1"])
        print(f"\n  best full-pipeline threshold: {best[0]} (F1 {best[1]['flux']['f1']:.3f})")

    with open(eval_json, "w") as fh:
        json.dump({"frame": frame, "note": note,
                   "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}},
                  fh, indent=1)

    # ------------------------------------------------ plot (optional)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        h = hist.history
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(h["loss"], label="train"); ax[0].plot(h["val_loss"], label="val")
        ax[0].set_title("BCE loss"); ax[0].legend()
        f1 = lambda p, r: [2 * a * b / max(1e-9, a + b) for a, b in zip(p, r)]
        ax[1].plot(f1(h["prec"], h["rec"]), label="train F1@0.5")
        ax[1].plot(f1(h["val_prec"], h["val_rec"]), label="val F1@0.5")
        ax[1].set_title("frame F1"); ax[1].legend()
        plt.tight_layout(); plt.savefig("training_history.png")
        print("saved training_history.png")
    except Exception as e:  # noqa: BLE001
        print(f"(plot skipped: {e}; history is in {eval_json})")
    print("saved", eval_json + ",", out_name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="best_model_v3.keras")
    ap.add_argument("--online", type=int, default=0,
                    help="render this many fresh passages per epoch instead of "
                         "using the fixed X_train.npy (recommended: 300)")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", default=None, help="warm-start from a .keras file")
    ap.add_argument("--raw-boost", type=int, default=1,
                    help="draw your own recordings N× more often than external samples")
    ap.add_argument("--eval-json", default="eval_v3.json")
    a = ap.parse_args()
    train(a.epochs, a.batch, a.out, a.lr, online=a.online, seconds=a.seconds,
          seed=a.seed, init=a.init, raw_boost=a.raw_boost, eval_json=a.eval_json)
