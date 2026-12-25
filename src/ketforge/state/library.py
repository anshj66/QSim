"""Ready-made states: basis, plus/minus, Bell, GHZ, W and random states."""

from __future__ import annotations

import math

import numpy as np

from ..errors import ValidationError
from .statevector import StateVector, index_of, resolve_dtype, validate_num_qubits


def zero_state(num_qubits: int, dtype=np.complex128) -> StateVector:
    return StateVector.zero(num_qubits, dtype)


def basis_state(num_qubits: int, label, dtype=np.complex128) -> StateVector:
    """Computational basis state from an index or a bitstring (qubit 0 rightmost)."""
    state = StateVector.zero(num_qubits, dtype)
    state.data[0] = 0
    state.data[index_of(label, num_qubits)] = 1
    return state


def plus_state(num_qubits: int = 1, dtype=np.complex128) -> StateVector:
    """|+>^n, the uniform superposition."""
    state = StateVector.zero(num_qubits, dtype)
    state.data[:] = 2.0 ** (-num_qubits / 2)
    return state


def minus_state(num_qubits: int = 1, dtype=np.complex128) -> StateVector:
    """|->^n: amplitude sign is the parity of the basis index."""
    signs = np.array([1.0])
    for _ in range(validate_num_qubits(num_qubits)):
        signs = np.concatenate([signs, -signs])
    return StateVector((signs * 2.0 ** (-num_qubits / 2)).astype(resolve_dtype(dtype)))


def bell_state(kind: str = "phi+", dtype=np.complex128) -> StateVector:
    """One of the four Bell states.

    phi+- = (|00> +- |11>)/sqrt2 and psi+- = (|01> +- |10>)/sqrt2, where the
    rightmost label is qubit 0.
    """
    table = {"phi+": (0, 3, 1), "phi-": (0, 3, -1), "psi+": (1, 2, 1), "psi-": (1, 2, -1)}
    if kind not in table:
        raise ValidationError(f"unknown Bell state '{kind}', choose from {sorted(table)}")
    i, j, sign = table[kind]
    state = StateVector.zero(2, dtype)
    state.data[0] = 0
    state.data[i] = 1 / math.sqrt(2)
    state.data[j] = sign / math.sqrt(2)
    return state


def ghz_state(num_qubits: int, dtype=np.complex128) -> StateVector:
    """(|0...0> + |1...1>)/sqrt2."""
    if num_qubits < 2:
        raise ValidationError("a GHZ state needs at least two qubits")
    state = StateVector.zero(num_qubits, dtype)
    state.data[0] = state.data[-1] = 1 / math.sqrt(2)
    return state


def w_state(num_qubits: int, dtype=np.complex128) -> StateVector:
    """Equal superposition of the n basis states with exactly one 1."""
    if num_qubits < 2:
        raise ValidationError("a W state needs at least two qubits")
    state = StateVector.zero(num_qubits, dtype)
    state.data[0] = 0
    for q in range(num_qubits):
        state.data[1 << q] = 1 / math.sqrt(num_qubits)
    return state


def random_state(num_qubits: int, seed=None, dtype=np.complex128) -> StateVector:
    """Haar-random pure state: a normalized vector of complex Gaussians."""
    StateVector.zero(num_qubits, dtype)  # runs the validation and the memory guard
    rng = np.random.default_rng(seed)
    dim = 1 << num_qubits
    return StateVector.normalized(rng.normal(size=dim) + 1j * rng.normal(size=dim), dtype)


def random_unitary(dim: int, seed=None) -> np.ndarray:
    """Haar-random unitary from the QR decomposition of a Gaussian matrix."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))
