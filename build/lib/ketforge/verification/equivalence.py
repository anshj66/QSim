"""Equality of circuits up to a global phase, tested by |Tr(U^dagger V)| / 2^n = 1."""

from __future__ import annotations

import numpy as np

from ..errors import ValidationError
from ..kernels import apply_gate, get_kernels
from ..memory import check_allocation

MAX_QUBITS = 12


def circuit_unitary(circuit, kernels: str = "auto") -> np.ndarray:
    """Full unitary from the production kernels: all basis states evolve as one batch."""
    n = circuit.num_qubits
    if not circuit.is_unitary:
        raise ValidationError("only circuits without measurement or classical control have a unitary")
    if n > MAX_QUBITS:
        raise ValidationError(f"full-unitary checks are limited to {MAX_QUBITS} qubits")
    check_allocation(2 * (16 << (2 * n)), f"the unitary of a {n}-qubit circuit")
    k = get_kernels(kernels)
    states = np.eye(1 << n, dtype=np.complex128).reshape(-1)  # row i starts as |i>
    for op in circuit.operations:
        if op.name != "barrier":
            apply_gate(k, states, op.gate, op.targets, op.controls)
    return states.reshape(1 << n, 1 << n).T


def phase_overlap(u: np.ndarray, v: np.ndarray) -> float:
    """|Tr(U^dagger V)| / dim. Equals 1 exactly when U and V agree up to a phase."""
    return float(abs(np.vdot(u, v)) / u.shape[0])


def equivalent(a, b, atol: float = 1e-9) -> bool:
    """Whether two unitary circuits agree up to global phase."""
    if a.num_qubits != b.num_qubits:
        return False
    return abs(phase_overlap(circuit_unitary(a), circuit_unitary(b)) - 1) <= atol


def permutation_unitary(mapping) -> np.ndarray:
    """Matrix that moves the value of qubit ``q`` to qubit ``mapping[q]``."""
    n = len(mapping)
    x = np.arange(1 << n)
    y = np.zeros_like(x)
    for q, target in enumerate(mapping):
        y |= ((x >> q) & 1) << target
    p = np.zeros((1 << n, 1 << n))
    p[y, x] = 1
    return p


def equivalent_after_routing(original, routed, initial_layout, final_layout, atol: float = 1e-9) -> bool:
    """Check a routed circuit against the original one.

    ``initial_layout[q]`` and ``final_layout[q]`` are the physical positions of logical
    qubit ``q`` before and after the circuit. The circuits must have equal width.
    """
    u = circuit_unitary(original)
    v = circuit_unitary(routed)
    expected = permutation_unitary(final_layout) @ u @ permutation_unitary(initial_layout).T
    return abs(phase_overlap(expected, v) - 1) <= atol


def state_difference(a, b) -> float:
    """2-norm distance between two states after removing the global phase."""
    x = np.asarray(getattr(a, "data", a), dtype=np.complex128)
    y = np.asarray(getattr(b, "data", b), dtype=np.complex128)
    overlap = np.vdot(x, y)
    phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
    return float(np.linalg.norm(y - phase * x))
