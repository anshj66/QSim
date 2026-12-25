"""Benchmark circuits. Every random circuit is fixed by its seed."""

from __future__ import annotations

import math

import numpy as np

from ..circuit import Circuit
from ..gates import library as lib
from ..state import random_unitary


def random_circuit(num_qubits: int, num_gates: int, seed=0, max_controls: int = 2) -> Circuit:
    """Gates drawn from the whole library with random controls. Used mostly by tests."""
    rng = np.random.default_rng(seed)
    circuit = Circuit(num_qubits, name=f"random_n{num_qubits}_g{num_gates}_s{seed}")
    names = sorted(lib.DEFINITIONS) + ["unitary"]
    while len(circuit) < num_gates:
        name = names[rng.integers(len(names))]
        if name == "unitary":
            width, n_params = int(rng.integers(1, min(3, num_qubits) + 1)), 0
        else:
            width, n_params, _ = lib.DEFINITIONS[name]
        if width > num_qubits:
            continue
        n_controls = int(rng.integers(0, min(max_controls, num_qubits - width) + 1))
        chosen = [int(q) for q in rng.permutation(num_qubits)[: width + n_controls]]
        if name == "unitary":
            matrix = random_unitary(1 << width, seed=int(rng.integers(2**31)))
            circuit.unitary(matrix, chosen[:width], chosen[width:])
        else:
            params = tuple(rng.uniform(-2 * math.pi, 2 * math.pi, n_params))
            circuit.gate(name, chosen[:width], chosen[width:], params)
    return circuit


def brickwork(num_qubits: int, depth: int, seed=0, entangler: str = "cz", angle: float = math.pi) -> Circuit:
    """Layers of Haar-random single-qubit gates followed by alternating nearest-neighbour gates.

    ``entangler='cz'`` is maximally entangling. ``'rzz'`` uses ``angle`` and can be made
    weakly entangling.
    """
    rng = np.random.default_rng(seed)
    c = Circuit(num_qubits, name=f"brickwork_n{num_qubits}_d{depth}")
    for layer in range(depth):
        for q in range(num_qubits):
            theta = math.acos(1 - 2 * rng.random())
            phi, lam = rng.uniform(0, 2 * math.pi, 2)
            c.u(theta, phi, lam, q)
        for q in range(layer % 2, num_qubits - 1, 2):
            c.cz(q, q + 1) if entangler == "cz" else c.rzz(angle, q, q + 1)
    return c


def random_pairs(num_qubits: int, depth: int, seed=0) -> Circuit:
    """Like :func:`brickwork`, but each layer couples a random pairing of all qubits."""
    rng = np.random.default_rng(seed)
    c = Circuit(num_qubits, name=f"random_pairs_n{num_qubits}_d{depth}")
    for _ in range(depth):
        for q in range(num_qubits):
            theta = math.acos(1 - 2 * rng.random())
            phi, lam = rng.uniform(0, 2 * math.pi, 2)
            c.u(theta, phi, lam, q)
        order = [int(q) for q in rng.permutation(num_qubits)]
        for a, b in zip(order[::2], order[1::2]):
            c.cz(a, b)
    return c


def ghz(num_qubits: int) -> Circuit:
    c = Circuit(num_qubits, name=f"ghz_n{num_qubits}").h(0)
    for q in range(num_qubits - 1):
        c.cx(q, q + 1)
    return c


def qft(num_qubits: int, seed=0) -> Circuit:
    """QFT applied to a random basis state, so the input is not trivial."""
    from ..algorithms.qft import qft_circuit

    c = Circuit(num_qubits, name=f"qft_n{num_qubits}")
    bits = int(np.random.default_rng(seed).integers(1 << num_qubits))
    c.x([q for q in range(num_qubits) if (bits >> q) & 1])
    return c.compose(qft_circuit(num_qubits))


def qaoa_ring(num_qubits: int, layers: int = 2, seed=0) -> Circuit:
    """QAOA for MaxCut on a ring with random angles."""
    rng = np.random.default_rng(seed)
    c = Circuit(num_qubits, name=f"qaoa_ring_n{num_qubits}_p{layers}").h(range(num_qubits))
    for _ in range(layers):
        g, b = rng.uniform(0.2, 1.0, 2)
        for q in range(num_qubits):
            c.rzz(g, q, (q + 1) % num_qubits)
        c.rx(2 * b, range(num_qubits))
    return c


def ising_trotter(num_qubits: int, steps: int, dt: float = 0.2, field: float = 1.0) -> Circuit:
    """First-order Trotter evolution of the transverse-field Ising chain."""
    c = Circuit(num_qubits, name=f"ising_n{num_qubits}_t{steps}")
    for _ in range(steps):
        for q in range(num_qubits - 1):
            c.rzz(2 * dt, q, q + 1)
        c.rx(2 * field * dt, range(num_qubits))
    return c


def hardware_efficient(num_qubits: int, layers: int, seed=0) -> Circuit:
    """RY-RZ rotations and a CX ladder, as used in variational algorithms."""
    rng = np.random.default_rng(seed)
    c = Circuit(num_qubits, name=f"hea_n{num_qubits}_l{layers}")
    for _ in range(layers):
        for q in range(num_qubits):
            c.ry(rng.uniform(0, math.pi), q).rz(rng.uniform(0, 2 * math.pi), q)
        for q in range(num_qubits - 1):
            c.cx(q, q + 1)
    return c


FAMILIES = {"brickwork": brickwork, "ghz": ghz, "qft": qft, "qaoa": qaoa_ring}
