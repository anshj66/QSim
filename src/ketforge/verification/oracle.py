"""A deliberately naive simulator used only as an independent check.

Every operator is written out as a full ``2^n x 2^n`` matrix built from Kronecker
products, and applied by ordinary matrix multiplication. It imports no kernel, no
backend and no indexing helper, so a shared bug is unlikely. Use it for at most
about eight qubits.
"""

from __future__ import annotations

import numpy as np

MAX_QUBITS = 10

_UNITS = {
    (r, c): np.array([[1.0 if (i, j) == (r, c) else 0.0 for j in range(2)] for i in range(2)], dtype=complex)
    for r in range(2) for c in range(2)
}
_IDENTITY = np.eye(2, dtype=complex)


def _kron_chain(factors: dict, num_qubits: int) -> np.ndarray:
    """Tensor product with qubit ``n-1`` as the leftmost factor."""
    out = np.array([[1.0 + 0j]])
    for q in range(num_qubits - 1, -1, -1):
        out = np.kron(out, factors.get(q, _IDENTITY))
    return out


def embed(matrix: np.ndarray, qubits, num_qubits: int) -> np.ndarray:
    """Expand ``matrix`` on ``qubits`` to the whole register.

    Uses ``M = sum_rc M[r, c] |r><c|`` and splits each ``|r><c|`` into one factor per
    qubit.
    """
    if num_qubits > MAX_QUBITS:
        raise ValueError(f"the oracle is limited to {MAX_QUBITS} qubits")
    k = len(qubits)
    full = np.zeros((2**num_qubits, 2**num_qubits), dtype=complex)
    for r in range(2**k):
        for c in range(2**k):
            if matrix[r, c] != 0:
                factors = {q: _UNITS[(r // 2**j) % 2, (c // 2**j) % 2] for j, q in enumerate(qubits)}
                full += matrix[r, c] * _kron_chain(factors, num_qubits)
    return full


def operation_matrix(op, num_qubits: int) -> np.ndarray:
    """Full matrix of a possibly controlled gate, as P_0 (x) I + P_1 (x) U."""
    if not op.controls:
        return embed(op.gate.matrix, op.targets, num_qubits)
    projector = _kron_chain({c: _UNITS[1, 1] for c in op.controls}, num_qubits)
    acting = embed(op.gate.matrix, op.targets, num_qubits)
    return (np.eye(2**num_qubits) - projector) + projector @ acting


def _gates(circuit):
    for op in circuit.operations:
        if op.name in ("barrier", "measure"):
            continue
        if op.condition is not None or not hasattr(op, "gate"):
            raise ValueError("the oracle handles only unitary circuits with final measurements")
        yield op


def circuit_unitary(circuit) -> np.ndarray:
    u = np.eye(2**circuit.num_qubits, dtype=complex)
    for op in _gates(circuit):
        u = operation_matrix(op, circuit.num_qubits) @ u
    return u


def simulate_state(circuit) -> np.ndarray:
    psi = np.zeros(2**circuit.num_qubits, dtype=complex)
    psi[0] = 1
    for op in _gates(circuit):
        psi = operation_matrix(op, circuit.num_qubits) @ psi
    return psi


def simulate_density(circuit, noise=None) -> np.ndarray:
    n = circuit.num_qubits
    rho = np.zeros((2**n, 2**n), dtype=complex)
    rho[0, 0] = 1
    for op in _gates(circuit):
        u = operation_matrix(op, n)
        rho = u @ rho @ u.conj().T
        for channel, qubits in noise.channels_for(op) if noise is not None else ():
            operators = [embed(k, qubits, n) for k in channel.kraus]
            rho = sum(k @ rho @ k.conj().T for k in operators)
    return rho


def partial_trace(rho: np.ndarray, keep, num_qubits: int) -> np.ndarray:
    """Reduced matrix by the defining sum over basis states of the discarded qubits."""
    rest = [q for q in range(num_qubits) if q not in keep]
    dk = 2 ** len(keep)
    out = np.zeros((dk, dk), dtype=complex)
    for e in range(2 ** len(rest)):
        offset = sum(((e >> j) & 1) * 2**q for j, q in enumerate(rest))
        for r in range(dk):
            row = offset + sum(((r >> j) & 1) * 2**q for j, q in enumerate(keep))
            for c in range(dk):
                col = offset + sum(((c >> j) & 1) * 2**q for j, q in enumerate(keep))
                out[r, c] += rho[row, col]
    return out


def dft_matrix(num_qubits: int) -> np.ndarray:
    """DFT with a positive exponent, omega = e^(+2 pi i / N), which is the QFT convention."""
    size = 2**num_qubits
    # numpy's forward FFT uses e^(-2 pi i jk / N), so the conjugate is taken.
    return np.fft.fft(np.eye(size)).conj() / np.sqrt(size)
