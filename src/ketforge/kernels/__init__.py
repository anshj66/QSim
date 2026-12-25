"""Numerical kernels and the dispatcher that picks the cheapest one for a gate.

The modules are named ``numpy_kernels`` and so on, not ``numpy``, so that they can
never shadow the real packages.
"""

from __future__ import annotations

from ..errors import UnsupportedError, ValidationError
from . import numpy_kernels


def get_kernels(name: str = "auto"):
    """Return a kernel set: ``'numba'``, ``'numpy'``, ``'cupy'`` or ``'auto'``.

    ``'auto'`` prefers Numba and falls back to NumPy.
    """
    if name in ("auto", "numba"):
        try:
            from . import numba_kernels

            return numba_kernels
        except ImportError:
            if name == "numba":
                raise UnsupportedError("Numba is not installed") from None
            return numpy_kernels
    if name == "numpy":
        return numpy_kernels
    if name == "cupy":
        from .cupy_kernels import get_gpu_kernels, gpu_available

        if not gpu_available():
            raise UnsupportedError("no CUDA GPU with CuPy is available")
        return get_gpu_kernels()
    if name == "cupy-logic":
        from .cupy_kernels import get_logic_test_kernels

        return get_logic_test_kernels()
    raise ValidationError(f"unknown kernel set '{name}'")


def apply_gate(kernels, state, gate, targets, controls=()):
    """Apply ``gate`` in place, using a special-case kernel where one exists."""
    if gate.name == "id":
        return
    if gate.name == "x":
        kernels.apply_x(state, targets[0], controls)
    elif gate.name == "swap":
        kernels.apply_swap(state, targets[0], targets[1], controls)
    elif gate.is_diagonal:
        kernels.apply_diagonal(state, gate.diagonal, targets, controls)
    else:
        kernels.apply_matrix(state, gate.matrix, targets, controls)


__all__ = ["get_kernels", "apply_gate"]
