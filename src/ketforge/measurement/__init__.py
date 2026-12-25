"""Computational-basis measurement: sampling, collapse and sampling error."""

from __future__ import annotations

import math

import numpy as np

from ..errors import ValidationError
from ..state import DensityMatrix, StateVector, bitstring


def validate_shots(shots) -> int:
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 1:
        raise ValidationError("shots must be a positive integer")
    return int(shots)


def sample_indices(probabilities, shots: int, rng) -> np.ndarray:
    """Draw basis-state indices by inverting the cumulative distribution."""
    shots = validate_shots(shots)
    cumulative = np.cumsum(np.asarray(probabilities, dtype=np.float64))
    total = cumulative[-1]
    if not np.isfinite(total) or total <= 0:
        raise ValidationError("probabilities must be finite and not all zero")
    indices = np.searchsorted(cumulative, rng.random(shots) * total, side="right")
    return np.minimum(indices, len(cumulative) - 1)


def sample_counts(probabilities, shots: int, seed=None) -> dict[str, int]:
    """Sample a distribution of length 2^n and count bitstrings."""
    probabilities = np.asarray(probabilities)
    n = probabilities.size.bit_length() - 1
    indices = sample_indices(probabilities, shots, np.random.default_rng(seed))
    values, counts = np.unique(indices, return_counts=True)
    return {bitstring(v, n): int(c) for v, c in zip(values, counts)}


def sampling_standard_error(probability: float, shots: int) -> float:
    """Standard error of an estimated probability."""
    return math.sqrt(max(probability * (1 - probability), 0.0) / shots)


def worst_case_sampling_error(shots: int) -> float:
    """Largest possible standard error of any estimated probability, at p = 1/2."""
    return 0.5 / math.sqrt(shots)


def measure(state, qubits, seed=None):
    """Projectively measure ``qubits``.

    Returns ``(outcome, collapsed_state)``. ``outcome`` is a tuple of bits in the
    order of ``qubits``. The input state is not modified.
    """
    if isinstance(qubits, (int, np.integer)):
        qubits = (int(qubits),)
    qubits = tuple(int(q) for q in qubits)
    n = state.num_qubits
    if not qubits or len(set(qubits)) != len(qubits) or any(not 0 <= q < n for q in qubits):
        raise ValidationError(f"invalid qubits {qubits} for a {n}-qubit state")
    rng = np.random.default_rng(seed)
    index = int(sample_indices(state.probabilities(qubits), 1, rng)[0])
    outcome = tuple((index >> j) & 1 for j in range(len(qubits)))
    return outcome, project(state, qubits, outcome)


def project(state, qubits, outcome):
    """The normalized state after observing ``outcome`` on ``qubits``."""
    n = state.num_qubits
    basis = np.arange(1 << n)
    keep = np.ones(1 << n, dtype=bool)
    for q, bit in zip(qubits, outcome):
        keep &= ((basis >> q) & 1) == bit
    if isinstance(state, StateVector):
        data = np.where(keep, state.data, 0).astype(np.complex128)
        norm = np.linalg.norm(data)
        if norm < 1e-12:
            raise ValidationError("the requested outcome has zero probability")
        return StateVector((data / norm).astype(state.dtype), validate=False)
    if isinstance(state, DensityMatrix):
        m = np.where(keep[:, None] & keep[None, :], state.matrix, 0).astype(np.complex128)
        p = np.trace(m).real
        if p < 1e-24:
            raise ValidationError("the requested outcome has zero probability")
        return DensityMatrix((m / p).astype(state.dtype), validate=False)
    raise ValidationError("expected a StateVector or DensityMatrix")


__all__ = [
    "sample_counts", "sample_indices", "measure", "project", "validate_shots",
    "sampling_standard_error", "worst_case_sampling_error",
]
