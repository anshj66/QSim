"""Noisy and matrix-product comparisons with Qiskit Aer.

Same rules as the main harness: warm-up, at least five repetitions, and a timing is
valid only when the result passes a correctness check.
"""

from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone

import numpy as np

from .. import noise as nz
from ..backends import DensityMatrixBackend, MPSBackend, TrajectoryBackend
from ..circuit import Circuit
from ..observables import PauliString
from ..verification.external import to_qiskit
from . import circuits
from .harness import environment


def _time(function, repetitions, warmups=1):
    for _ in range(warmups):
        function()
    seconds, value = [], None
    for _ in range(repetitions):
        value = None
        start = time.perf_counter()
        value = function()
        seconds.append(time.perf_counter() - start)
    return seconds, value


def aer_noise_model(p1: float, p2: float, gamma: float):
    """Depolarizing noise on 1- and 2-qubit gates, then amplitude damping on each qubit."""
    from qiskit_aer.noise import NoiseModel, amplitude_damping_error, depolarizing_error

    model = NoiseModel()
    damping = amplitude_damping_error(gamma)
    # ketforge's p is the probability of a random non-identity Pauli; Aer's is the
    # weight of the maximally mixed state: p_aer = p * 4^k / (4^k - 1).
    one = depolarizing_error(p1 * 4 / 3, 1).compose(damping)
    two = depolarizing_error(p2 * 16 / 15, 2).compose(damping.tensor(damping))
    model.add_all_qubit_quantum_error(one, ["u", "h", "rx", "ry", "rz", "x"])
    model.add_all_qubit_quantum_error(two, ["cx", "cz", "rzz"])
    return model


def ketforge_noise_model(p1: float, p2: float, gamma: float) -> nz.NoiseModel:
    model = nz.NoiseModel()
    model.add_channel(nz.depolarizing(p1), arity=1)
    model.add_channel(nz.depolarizing(p2, 2), arity=2)
    model.add_channel(nz.amplitude_damping(gamma))
    return model


def _record(suite, engine, circuit, seconds, error, tolerance, **extra):
    return {
        "suite": suite, "engine": engine, "circuit": circuit.name, "qubits": circuit.num_qubits,
        "gates": circuit.num_gates, "depth": circuit.depth(), "seconds": seconds,
        "median_seconds": statistics.median(seconds), "min_seconds": min(seconds), "max_seconds": max(seconds),
        "repetitions": len(seconds), "error": float(error), "tolerance": float(tolerance),
        "valid": bool(error <= tolerance), "precision": "double", "environment": environment(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra,
    }


def density_matrix_suite(sizes=(4, 6, 8, 10), depth=6, repetitions=5):
    """Full density matrices. The two engines are compared entry by entry."""
    from qiskit_aer import AerSimulator

    rates, records = (0.001, 0.01, 0.005), []
    for n in sizes:
        c = circuits.brickwork(n, depth, seed=1)
        model, aer_model = ketforge_noise_model(*rates), aer_noise_model(*rates)
        qc = to_qiskit(c)
        qc.save_density_matrix()
        aer = AerSimulator(method="density_matrix", noise_model=aer_model)
        ours, rho = _time(lambda: DensityMatrixBackend().run(c, model, seed=0).state.matrix, repetitions)
        theirs, sigma = _time(lambda: np.asarray(aer.run(qc, shots=1).result().data(0)["density_matrix"]), repetitions)
        error = np.linalg.norm(rho - sigma)
        records.append(_record("density_matrix", "ketforge", c, ours, error, 1e-10))
        records.append(_record("density_matrix", "aer", c, theirs, error, 1e-10))
    return records


def trajectory_suite(sizes=(6, 10, 14), depth=6, trajectories=1000, repetitions=5):
    """Mean of a Pauli observable over a fixed number of trajectories.

    The check asks for agreement within five combined standard errors. Aer reports no
    standard error, so ketforge's is used for both.
    """
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator

    rates, records = (0.001, 0.01, 0.005), []
    for n in sizes:
        c = circuits.brickwork(n, depth, seed=1)
        label = "".join("Z" if q in (n // 2, n // 2 - 1) else "I" for q in range(n - 1, -1, -1))
        qc = to_qiskit(c)
        qc.save_expectation_value(SparsePauliOp(label), range(n))
        aer = AerSimulator(method="statevector", noise_model=aer_noise_model(*rates), seed_simulator=1)
        model = ketforge_noise_model(*rates)
        r_ours, r = _time(lambda: TrajectoryBackend().run(c, model, seed=1, observables=label,
                                                         trajectories=trajectories), repetitions)
        r_aer, v = _time(lambda: float(aer.run(qc, shots=trajectories).result().data(0)["expectation_value"]), repetitions)
        value, se = r.expectations[label], r.expectation_errors[label]
        error, tolerance = abs(value - v), 5 * np.sqrt(2) * se
        records.append(_record("trajectories", "ketforge", c, r_ours, error, tolerance, trajectories=trajectories))
        records.append(_record("trajectories", "aer", c, r_aer, error, tolerance, trajectories=trajectories))
    return records


def mps_suite(repetitions=5):
    """Wide, weakly entangled circuits, compared through Pauli expectation values."""
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator

    records = []
    cases: list[Circuit] = [circuits.ghz(50), circuits.ising_trotter(30, 6), circuits.ising_trotter(50, 8, 0.1),
                            circuits.brickwork(30, 8, 1), circuits.brickwork(24, 12, 1)]
    for c in cases:
        n = c.num_qubits
        label = "".join("Z" if q in (n // 2, n // 2 - 1) else "I" for q in range(n - 1, -1, -1))
        qc = to_qiskit(c)
        qc.save_expectation_value(SparsePauliOp(label), range(n))
        aer = AerSimulator(method="matrix_product_state", matrix_product_state_truncation_threshold=1e-16)
        ours, r = _time(lambda: MPSBackend(cutoff=1e-16).run(c, observables=PauliString(label), seed=0, keep_state=False), repetitions)
        theirs, v = _time(lambda: float(aer.run(qc, shots=1).result().data(0)["expectation_value"]), repetitions)
        error = abs(next(iter(r.expectations.values())) - v)
        extra = {"max_bond_dimension": r.metadata["max_bond_dimension"], "cutoff": 1e-16}
        records.append(_record("mps", "ketforge", c, ours, error, 1e-6, **extra))
        records.append(_record("mps", "aer", c, theirs, error, 1e-6, **extra))
    return records


SUITES = {"density_matrix": density_matrix_suite, "trajectories": trajectory_suite, "mps": mps_suite}
