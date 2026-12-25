"""Reduced states, entropies, fidelity and entanglement measures.

Entropies use base-2 logarithms, so a Bell pair has entanglement entropy 1.
Fidelity uses the squared convention: F(psi, phi) = |<psi|phi>|^2.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import sqrtm

from ..errors import ValidationError
from ..memory import check_allocation, density_matrix_bytes
from ..state import DensityMatrix, StateVector


def _check_subset(qubits, num_qubits, allow_all=True):
    qubits = [int(q) for q in qubits]
    if not qubits or len(set(qubits)) != len(qubits) or any(not 0 <= q < num_qubits for q in qubits):
        raise ValidationError(f"invalid qubit subset {qubits} for {num_qubits} qubits")
    if not allow_all and len(qubits) == num_qubits:
        raise ValidationError("the subsystem must leave at least one qubit out")
    return qubits


def _split_matrix(state: StateVector, keep) -> np.ndarray:
    """Amplitudes as a (2^k, 2^(n-k)) matrix; bit j of the row index is keep[j]."""
    n = state.num_qubits
    rest = [q for q in range(n) if q not in keep]
    axes = [n - 1 - q for q in reversed(keep)] + [n - 1 - q for q in reversed(rest)]
    tensor = state.data.astype(np.complex128, copy=False).reshape((2,) * n)
    return np.transpose(tensor, axes).reshape(1 << len(keep), -1)


def reduced_density_matrix(state, keep) -> DensityMatrix:
    """Trace out every qubit not in ``keep``. ``keep[j]`` becomes qubit ``j``."""
    n = state.num_qubits
    keep = _check_subset(keep, n)
    k = len(keep)
    check_allocation(density_matrix_bytes(k), f"a {k}-qubit reduced density matrix")
    if isinstance(state, StateVector):
        m = _split_matrix(state, keep)
        return DensityMatrix(m @ m.conj().T, copy=False, validate=False)
    if isinstance(state, DensityMatrix):
        rest = [q for q in range(n) if q not in keep]
        tensor = state.data.astype(np.complex128, copy=False).reshape((2,) * (2 * n))
        rows = [n - 1 - q for q in reversed(keep)] + [n - 1 - q for q in reversed(rest)]
        cols = [a + n for a in rows]
        dk, dr = 1 << k, 1 << (n - k)
        t = np.transpose(tensor, rows[:k] + cols[:k] + rows[k:] + cols[k:]).reshape(dk, dk, dr, dr)
        return DensityMatrix(np.einsum("abii->ab", t), validate=False)
    raise ValidationError("expected a StateVector or DensityMatrix")


def partial_trace(state, trace_out) -> DensityMatrix:
    """Trace out the listed qubits, keeping the others in ascending order."""
    trace_out = set(_check_subset(trace_out, state.num_qubits, allow_all=False))
    return reduced_density_matrix(state, [q for q in range(state.num_qubits) if q not in trace_out])


def entropy_of_spectrum(probabilities) -> float:
    """Shannon entropy in bits; values at rounding level count as zero."""
    p = np.asarray(probabilities, dtype=float)
    p = p[p > 1e-15]
    return float(max(0.0, -np.sum(p * np.log2(p))))


def von_neumann_entropy(state) -> float:
    """-Tr(rho log2 rho). Zero for every pure state."""
    if isinstance(state, StateVector):
        return 0.0
    return entropy_of_spectrum(state.eigenvalues())


def purity(state) -> float:
    """Tr(rho^2): 1 for a pure state, 1/2^n for the maximally mixed one."""
    return 1.0 if isinstance(state, StateVector) else state.purity()


def schmidt_coefficients(state: StateVector, subsystem) -> np.ndarray:
    """Schmidt coefficients across the cut subsystem | rest, from an SVD."""
    if not isinstance(state, StateVector):
        raise ValidationError("the Schmidt decomposition is defined for pure states")
    subsystem = _check_subset(subsystem, state.num_qubits, allow_all=False)
    return np.linalg.svd(_split_matrix(state, subsystem), compute_uv=False)


def entanglement_entropy(state: StateVector, subsystem) -> float:
    """Entropy of either side of a pure state's bipartition, in bits.

    Uses singular values of the reshaped state, so no density matrix is formed.
    """
    return entropy_of_spectrum(schmidt_coefficients(state, subsystem) ** 2)


def state_fidelity(a, b) -> float:
    """Squared fidelity between any mix of pure and mixed states."""
    if a.num_qubits != b.num_qubits:
        raise ValidationError("states have different numbers of qubits")
    pure_a, pure_b = isinstance(a, StateVector), isinstance(b, StateVector)
    if pure_a and pure_b:
        return a.fidelity(b)
    if pure_a or pure_b:
        psi, rho = (a, b) if pure_a else (b, a)
        v = psi.data.astype(np.complex128, copy=False)
        return float(np.vdot(v, rho.matrix @ v).real)
    # Tr sqrt(sqrt(a) b sqrt(a)) equals the nuclear norm of sqrt(a) sqrt(b).
    root_a = _psd_sqrt(a.matrix)
    root_b = _psd_sqrt(b.matrix)
    return float(np.linalg.svd(root_a @ root_b, compute_uv=False).sum() ** 2)


def _psd_sqrt(m) -> np.ndarray:
    m = np.asarray(m, dtype=np.complex128)
    w, v = np.linalg.eigh((m + m.conj().T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


def fidelity_by_definition(a: DensityMatrix, b: DensityMatrix) -> float:
    """(Tr sqrt(sqrt(a) b sqrt(a)))^2 with SciPy's matrix square root, for cross-checks."""
    root = sqrtm(a.matrix.astype(np.complex128))
    return float(np.trace(sqrtm(root @ b.matrix @ root)).real ** 2)


def trace_distance(a, b) -> float:
    """Half the trace norm of the difference."""
    as_dm = lambda s: s if isinstance(s, DensityMatrix) else DensityMatrix.from_statevector(s)
    difference = as_dm(a).matrix - as_dm(b).matrix
    return float(0.5 * np.abs(np.linalg.eigvalsh((difference + difference.conj().T) / 2)).sum())


def concurrence(state) -> float:
    """Wootters concurrence of a two-qubit state: 0 separable, 1 maximally entangled."""
    if state.num_qubits != 2:
        raise ValidationError("concurrence is defined for two-qubit states")
    if isinstance(state, StateVector):
        a = state.data
        return float(2 * abs(a[0] * a[3] - a[1] * a[2]))
    yy = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.complex128)
    rho = state.matrix.astype(np.complex128)
    # Singular values of sqrt(rho)^T yy sqrt(rho) are the numbers in Wootters' formula.
    root = _psd_sqrt(rho)
    s = np.sort(np.linalg.svd(root.T @ yy @ root, compute_uv=False))[::-1]
    return float(max(0.0, s[0] - s[1] - s[2] - s[3]))


def mutual_information(state, a, b) -> float:
    """S(A) + S(B) - S(AB) in bits."""
    a, b = list(a), list(b)
    if set(a) & set(b):
        raise ValidationError("subsystems must be disjoint")
    s = lambda q: von_neumann_entropy(reduced_density_matrix(state, q))
    return s(a) + s(b) - s(a + b)
