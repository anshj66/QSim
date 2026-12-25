"""Exact noisy expectation values in the Heisenberg picture.

The observable is written as a sum of Pauli strings and pulled backwards through every
channel and gate. For Clifford gates with Pauli noise one string stays one string, so
the method reaches any width. Otherwise the number of strings can grow up to 4^n, and
the function gives up at a limit instead of approximating. Nothing here uses the state
kernels, which makes it an independent reference for all noisy backends.
"""

from __future__ import annotations

import itertools

import numpy as np

from ..circuit import Barrier, GateOp, Measure
from ..errors import MemoryLimitError, UnsupportedError
from ..gates import controlled_matrix
from ..observables import PauliString, PauliSum, as_observable

_PAULIS = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def _local_paulis(k: int) -> np.ndarray:
    """All 4^k strings; digit j (base 4) of the index is the letter on local qubit j."""
    out = []
    for letters in itertools.product(range(4), repeat=k):  # the first letter is the highest digit
        m = np.eye(1)
        for letter in letters:
            m = np.kron(m, _PAULIS[letter])
        out.append(m)
    return np.array(out)


def adjoint_transfer(kraus) -> np.ndarray:
    """T[q, p]: coefficient of string q in sum_i K_i^dagger P_p K_i. Always real."""
    k = kraus[0].shape[0].bit_length() - 1
    paulis = _local_paulis(k)
    images = sum(np.einsum("ba,pbc,cd->pad", K.conj(), paulis, K) for K in kraus)
    return np.einsum("qab,pba->qp", paulis, images).real / (1 << k)


def propagate(circuit, observable, noise=None, max_terms: int = 2_000_000) -> float:
    """<observable> after ``circuit`` with ``noise``, starting from |0...0>."""
    observable = as_observable(observable)
    terms = observable.terms if isinstance(observable, PauliSum) else ((observable, 1.0),)
    if not all(isinstance(p, PauliString) for p, _ in terms):
        raise UnsupportedError("propagation needs Pauli observables")
    n = circuit.num_qubits
    if n > 31:
        raise UnsupportedError("strings are packed into 64 bits, which allows 31 qubits")
    keys = np.array([sum("IXYZ".index(p.letter(q)) << (2 * q) for q in p.support) for p, _ in terms], dtype=np.uint64)
    values = np.array([c for _, c in terms], dtype=float)
    cache: dict = {}

    def apply(kraus_source, kraus, qubits):
        nonlocal keys, values
        name = id(kraus_source)
        if name not in cache:
            cache[name] = (kraus_source, adjoint_transfer(kraus))
        transfer = cache[name][1]
        local = np.zeros(len(keys), dtype=np.int64)
        mask = 0
        for j, q in enumerate(qubits):
            local |= (((keys >> np.uint64(2 * q)) & np.uint64(3)) << np.uint64(2 * j)).astype(np.int64)
            mask |= 3 << (2 * q)
        rest = keys & np.uint64(~mask & (1 << 64) - 1)
        new_keys, new_values = [], []
        for q_index in range(transfer.shape[0]):
            coefficient = transfer[q_index, local]
            hit = np.abs(coefficient) > 1e-15
            if not hit.any():
                continue
            placed = sum(((q_index >> (2 * j)) & 3) << (2 * q) for j, q in enumerate(qubits))
            new_keys.append(rest[hit] | np.uint64(placed))
            new_values.append(values[hit] * coefficient[hit])
        if not new_keys:
            keys, values = np.zeros(0, dtype=np.uint64), np.zeros(0)
            return
        keys, inverse = np.unique(np.concatenate(new_keys), return_inverse=True)
        values = np.bincount(inverse, weights=np.concatenate(new_values), minlength=len(keys))
        keep = np.abs(values) > 1e-17
        keys, values = keys[keep], values[keep]
        if len(keys) > max_terms:
            raise MemoryLimitError(f"more than {max_terms} Pauli strings")

    for op in reversed(circuit.operations):
        if isinstance(op, (Barrier, Measure)):
            continue
        if not isinstance(op, GateOp) or op.condition is not None:
            raise UnsupportedError("propagation handles gates and noise only")
        if noise is not None:
            for channel, qubits in reversed(noise.channels_for(op)):
                apply(channel, channel.kraus, qubits)
        key = (op.gate, len(op.controls))
        source = cache.setdefault(key, controlled_matrix(op.gate.matrix, len(op.controls)))
        apply(source, [source], op.qubits)
    low, high = keys & np.uint64(0x5555555555555555), (keys >> np.uint64(1)) & np.uint64(0x5555555555555555)
    return float(values[(low ^ high) == 0].sum())  # only I and Z survive on |0...0>
