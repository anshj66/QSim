"""The immutable :class:`Gate` object: a name, parameters and a unitary matrix."""

from __future__ import annotations

import math

import numpy as np

from ..errors import ValidationError
from . import library as lib


class Gate:
    """A unitary on ``num_qubits`` target qubits. Controls belong to the circuit operation."""

    __slots__ = ("name", "params", "num_qubits", "_matrix", "_diagonal", "label")

    def __init__(self, name: str, params=(), matrix=None, label: str | None = None):
        params = tuple(float(p) for p in params)
        if not all(math.isfinite(p) for p in params):
            raise ValidationError(f"gate '{name}' has a non-finite parameter")
        if name == "unitary":
            if matrix is None:
                raise ValidationError("a 'unitary' gate needs a matrix")
            m = np.array(matrix, dtype=np.complex128)
            if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 2:
                raise ValidationError("a unitary must be a square matrix of size 2^k, k >= 1")
            k = m.shape[0].bit_length() - 1
            if 1 << k != m.shape[0]:
                raise ValidationError(f"matrix size {m.shape[0]} is not a power of two")
            if not lib.is_unitary(m):
                raise ValidationError("matrix is not unitary within 1e-10")
            num_qubits = k
        else:
            if name not in lib.DEFINITIONS:
                raise ValidationError(f"unknown gate '{name}'")
            if matrix is not None:
                raise ValidationError("standard gates do not take a matrix")
            num_qubits, n_params, definition = lib.DEFINITIONS[name]
            if len(params) != n_params:
                raise ValidationError(f"gate '{name}' takes {n_params} parameter(s), got {len(params)}")
            m = definition(*params) if callable(definition) else definition
        m = np.ascontiguousarray(m)
        m.setflags(write=False)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "num_qubits", num_qubits)
        object.__setattr__(self, "_matrix", m)
        diagonal = None
        if name in lib.DIAGONAL or (name == "unitary" and np.count_nonzero(m - np.diag(np.diag(m))) == 0):
            diagonal = np.ascontiguousarray(np.diag(m)).copy()
            diagonal.setflags(write=False)
        object.__setattr__(self, "_diagonal", diagonal)
        object.__setattr__(self, "label", label)

    def __setattr__(self, *_):
        raise AttributeError("Gate objects are immutable")

    # Immutable, so copies can share the object. Pickling goes through the constructor.
    def __copy__(self):
        return self

    def __deepcopy__(self, _memo):
        return self

    def __reduce__(self):
        matrix = np.array(self._matrix) if self.name == "unitary" else None
        return (Gate, (self.name, self.params, matrix, self.label))

    @property
    def matrix(self) -> np.ndarray:
        """The unitary matrix (read-only)."""
        return self._matrix

    @property
    def diagonal(self) -> np.ndarray | None:
        """The diagonal if the gate is diagonal, else ``None``."""
        return self._diagonal

    @property
    def is_diagonal(self) -> bool:
        return self._diagonal is not None

    def inverse(self) -> "Gate":
        if self.name in lib.SELF_INVERSE:
            return self
        if self.name in lib.INVERSE_PAIRS:
            return Gate(lib.INVERSE_PAIRS[self.name])
        if self.name in lib.ROTATIONS:
            return Gate(self.name, tuple(-p for p in self.params))
        if self.name == "u":
            theta, phi, lam = self.params
            return Gate("u", (-theta, -lam, -phi))
        return Gate("unitary", matrix=self._matrix.conj().T, label=self.label and f"{self.label}_dg")

    def __eq__(self, other):
        if not isinstance(other, Gate):
            return NotImplemented
        if self.name != other.name or self.params != other.params:
            return False
        return self.name != "unitary" or np.array_equal(self._matrix, other._matrix)

    def __hash__(self):
        return hash((self.name, self.params, self.num_qubits))

    def __repr__(self):
        if self.name == "unitary":
            return f"Gate({self.label or 'unitary'}, {self.num_qubits} qubits)"
        args = ", ".join(f"{p:.6g}" for p in self.params)
        return f"Gate({self.name}{'(' + args + ')' if args else ''})"
