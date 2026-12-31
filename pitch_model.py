"""Runs the trained pitch network with NumPy, so the hosted demo does not need TensorFlow."""

import numpy as np


def _relu(x):
    return np.maximum(x, 0, out=x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


class PitchModel:
    """Same layers and weights as model.py."""

    def __init__(self, path):
        with np.load(path) as saved:
            self.w = {key: saved[key] for key in saved.files}

    def _conv(self, name, x):
        kernel, bias = self.w[f"{name}/0"], self.w[f"{name}/1"]
        kh, kw, cin, cout = kernel.shape
        n, h, w, _ = x.shape
        top, left = (kh - 1) // 2, (kw - 1) // 2
        padded = np.pad(x, ((0, 0), (top, kh - 1 - top), (left, kw - 1 - left), (0, 0)))
        out = np.tile(bias, (n * h * w, 1)).astype(np.float32)
        for i in range(kh):
            for j in range(kw):
                patch = padded[:, i:i + h, j:j + w, :].reshape(-1, cin)
                out += patch @ kernel[i, j]
        return self._norm(name.replace("conv", "bn"), _relu(out.reshape(n, h, w, cout)))

    def _norm(self, name, x):
        gamma, beta, mean, var = (self.w[f"{name}/{i}"] for i in range(4))
        scale = gamma / np.sqrt(var + 1e-3)
        return x * scale + (beta - mean * scale)

    @staticmethod
    def _pool(x):
        n, h, w, c = x.shape
        return x[:, : h // 2 * 2, : w // 3 * 3].reshape(n, h // 2, 2, w // 3, 3, c).max(axis=(2, 4))

    def _gru(self, x):
        kernel, recurrent, bias = (self.w[f"gru/{i}"] for i in range(3))
        units = recurrent.shape[0]
        state = np.zeros((len(x), units), np.float32)
        for step in range(x.shape[1]):
            a = x[:, step] @ kernel + bias[0]
            b = state @ recurrent + bias[1]
            gates = _sigmoid(a[:, : 2 * units] + b[:, : 2 * units])
            update, reset = gates[:, :units], gates[:, units:]
            fresh = np.tanh(a[:, 2 * units:] + reset * b[:, 2 * units:])
            state = update * state + (1 - update) * fresh
        return state

    def _run(self, x):
        h = self._pool(self._conv("harmonic_conv2", self._conv("harmonic_conv1", x)))
        t = self._pool(self._conv("temporal_conv2", self._conv("temporal_conv1", x)))
        x = self._conv("joint_conv", np.concatenate([h, t], axis=-1))
        x = self._gru(x.reshape(len(x), -1, x.shape[1] * x.shape[3]))
        x = _relu(x @ self.w["dense1/0"] + self.w["dense1/1"])
        return _sigmoid(x @ self.w["output/0"] + self.w["output/1"])

    def predict(self, windows, verbose=0, batch=128):
        windows = np.asarray(windows, np.float32)
        return np.concatenate([self._run(windows[i:i + batch]) for i in range(0, len(windows), batch)])
