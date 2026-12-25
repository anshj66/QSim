"""Optional GPU kernels built on slicing, so they need no CUDA source code.

The arithmetic is written against ``xp``, an array module. With ``xp = cupy``
it runs on the GPU. The test suite runs the same code with ``xp = numpy``, which
checks the logic on machines without a GPU. It does not check GPU performance.
"""

from __future__ import annotations

import numpy as np


class ArrayModuleKernels:
    """Gate kernels for any NumPy-compatible array module."""

    def __init__(self, xp, name):
        self.xp = xp
        self.name = name
        self._buffers = {}

    def _buffer(self, like, slot):
        """Reuse one scratch buffer per size and slot instead of reallocating."""
        key = (like.size, str(like.dtype), slot)
        buf = self._buffers.get(key)
        if buf is None:
            if len(self._buffers) > 8:
                self._buffers.clear()
            buf = self._buffers[key] = self.xp.empty(like.size, dtype=like.dtype)
        return buf.reshape(like.shape)

    @staticmethod
    def _views(state, targets, controls):
        """One view per target basis state, restricted to all controls equal to 1."""
        m = max((*targets, *controls)) + 1
        tensor = state.reshape((-1,) + (2,) * m)
        views = []
        for local in range(1 << len(targets)):
            index = [slice(None)] * (m + 1)
            for c in controls:
                index[m - c] = 1
            for j, t in enumerate(targets):
                index[m - t] = (local >> j) & 1
            views.append(tensor[tuple(index)])
        return views

    def apply_matrix(self, state, matrix, targets, controls=()):
        views = self._views(state, targets, controls)
        scalar = state.dtype.type
        old = []
        for slot, view in enumerate(views):
            buf = self._buffer(view, slot)
            buf[...] = view
            old.append(buf)
        for r, view in enumerate(views):
            view[...] = 0
            for c, amplitude in enumerate(old):
                coefficient = complex(matrix[r][c])
                if coefficient != 0:
                    view += scalar(coefficient) * amplitude

    def apply_diagonal(self, state, diagonal, targets, controls=()):
        scalar = state.dtype.type
        for view, factor in zip(self._views(state, targets, controls), diagonal):
            if factor != 1:
                view *= scalar(complex(factor))

    def _exchange(self, a, b):
        buf = self._buffer(a, 0)
        buf[...] = a
        a[...] = b
        b[...] = buf

    def apply_x(self, state, target, controls=()):
        zero, one = self._views(state, (target,), controls)
        self._exchange(zero, one)

    def apply_swap(self, state, a, b, controls=()):
        _, ten, one, _ = self._views(state, (a, b), controls)
        self._exchange(ten, one)

    def norm_squared(self, state) -> float:
        xp = self.xp
        return float(xp.sum(state.real.astype(xp.float64) ** 2 + state.imag.astype(xp.float64) ** 2))

    def probability_one(self, state, qubit) -> float:
        return self.norm_squared(state.reshape(-1, 2, 1 << qubit)[:, 1, :])

    def collapse(self, state, qubit, outcome, scale) -> None:
        tensor = state.reshape(-1, 2, 1 << qubit)
        tensor[:, 1 - outcome, :] = 0
        tensor[:, outcome, :] *= state.real.dtype.type(scale)


def gpu_available() -> bool:
    """True only if CuPy imports and at least one CUDA device answers."""
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def get_gpu_kernels() -> ArrayModuleKernels:
    import cupy

    return ArrayModuleKernels(cupy, "cupy")


def get_logic_test_kernels() -> ArrayModuleKernels:
    """The GPU code path executed by NumPy, for tests only."""
    return ArrayModuleKernels(np, "cupy-logic-on-numpy")
