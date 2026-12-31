"""Small stand-in for Numba, for hosting only.

librosa compiles a few loops with Numba, which is too large for the hosted demo.
These versions run the same loops as ordinary Python, slower but with the same results.
"""

import functools
import itertools
import re

import numpy as np

__version__ = "0.60.0"
uint32 = np.uint32
_TYPES = {"bool_": np.bool_, "complex64": np.complex64, "complex128": np.complex128}


def jit(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda function: function


njit = jit


def vectorize(*args, **kwargs):
    def wrap(function):
        return functools.wraps(function)(np.vectorize(function))
    return wrap


class _Window:
    """Lets a stencil kernel read neighbours with relative indexes."""

    def __init__(self, data):
        self.data, self.at = data, 0

    def __getitem__(self, offset):
        return self.data[self.at + offset]


def stencil(function):
    offsets = [-1, 1]

    @functools.wraps(function)
    def run(x):
        window = _Window(x)
        first = None
        out = None
        for window.at in range(-min(offsets), len(x) - max(offsets)):
            value = function(window)
            if out is None:
                out = np.zeros(len(x), dtype=np.asarray(value).dtype)
            out[window.at] = value
        return np.zeros(len(x), dtype=bool) if out is None else out
    return run


def _dtype(text):
    name = text.strip().split("[")[0]
    return _TYPES.get(name) or getattr(np, name)


def guvectorize(signatures, layout, **kwargs):
    sides = [re.findall(r"\(([^)]*)\)", side) for side in layout.split("->")]
    ins, outs = ([[d for d in core.split(",") if d] for core in side] for side in sides)
    types = [[_dtype(part) for part in re.findall(r"\w+(?:\[[^\]]*\])?", s[s.index("(") + 1:])] for s in signatures]

    def wrap(function):
        @functools.wraps(function)
        def run(*args, **_):
            arrays = [np.asarray(a) for a in args[: len(ins)]]
            sizes, loops = {}, []
            for array, core in zip(arrays, ins):
                split = array.ndim - len(core)
                loops.append(array.shape[:split])
                sizes.update(zip(core, array.shape[split:]))
            loop = np.broadcast_shapes(*loops)
            arrays = [np.broadcast_to(a, loop + a.shape[a.ndim - len(c):]) for a, c in zip(arrays, ins)]
            chosen = next((t for t in types if t[0] == arrays[0].dtype), types[-1])
            given = list(args[len(ins):])
            results = given or [
                np.zeros(loop + tuple(sizes[d] for d in core), chosen[len(ins) + i]) for i, core in enumerate(outs)
            ]
            for index in itertools.product(*(range(n) for n in loop)):
                # Numba passes scalars unless the signature writes them as arrays.
                inner = [a[index] for a in arrays]
                targets = [r[index + (np.newaxis,)] if not c else r[index] for r, c in zip(results, outs)]
                function(*inner, *targets)
            return results[0] if len(results) == 1 else tuple(results)
        return run
    return wrap
