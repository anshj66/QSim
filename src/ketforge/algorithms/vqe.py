"""Variational quantum eigensolver.

For any trial state <psi(x)|H|psi(x)> is at least the ground energy, so minimizing over
circuit parameters gives an upper bound. When each parameter drives exactly one gate
e^(-i x P/2), the gradient is exact: dE/dx = [E(x + pi/2) - E(x - pi/2)] / 2.

Limitation: the answer is only as good as the ansatz, the landscape has local minima, and
random deep ansatze have exponentially small gradients (barren plateaus). On hardware,
every energy value also carries sampling and gate errors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from ..backends import DensityMatrixBackend, StateVectorBackend
from ..circuit import Circuit
from ..observables import PauliSum

#: Molecular hydrogen at 0.735 angstrom in the STO-3G basis, reduced to two qubits by the
#: parity mapping. Electronic part only, in hartree. These widely used coefficients are
#: quoted from the Qiskit documentation; the library checks them only by diagonalization.
H2_HAMILTONIAN = {
    "II": -1.052373245772859, "IZ": 0.39793742484318045, "ZI": -0.39793742484318045,
    "ZZ": -0.01128010425623538, "XX": 0.18093119978423156,
}
H2_NUCLEAR_REPULSION = 0.7199689944489797


@dataclass(frozen=True)
class VQEResult:
    energy: float
    parameters: np.ndarray
    evaluations: int
    converged: bool
    history: list = field(repr=False, default_factory=list)


def hardware_efficient_ansatz(num_qubits: int, layers: int):
    """RY rotations and CX ladders. Returns ``(function of parameters -> Circuit, count)``."""
    count = num_qubits * (layers + 1)

    def build(x) -> Circuit:
        x = np.asarray(x).reshape(layers + 1, num_qubits)
        c = Circuit(num_qubits, name="ry_ansatz")
        for layer in range(layers + 1):
            for q in range(num_qubits):
                c.ry(x[layer, q], q)
            if layer < layers:
                for q in range(num_qubits - 1):
                    c.cx(q, q + 1)
        return c

    return build, count


def transverse_ising(num_qubits: int, coupling: float = 1.0, field_strength: float = 1.0) -> PauliSum:
    """H = -J sum Z_i Z_(i+1) - h sum X_i on an open chain."""
    terms = {}
    for q in range(num_qubits - 1):
        label = ["I"] * num_qubits
        label[num_qubits - 1 - q] = label[num_qubits - 2 - q] = "Z"
        terms["".join(label)] = -coupling
    for q in range(num_qubits):
        label = ["I"] * num_qubits
        label[num_qubits - 1 - q] = "X"
        terms["".join(label)] = -field_strength
    return PauliSum(terms)


def energy(hamiltonian, circuit: Circuit, noise=None) -> float:
    backend = StateVectorBackend() if noise is None else DensityMatrixBackend()
    return backend.run(circuit, noise, observables={"H": hamiltonian}, seed=0).expectations["H"]


def parameter_shift_gradient(function, x) -> np.ndarray:
    """Exact gradient when each parameter appears in one Pauli rotation."""
    x = np.asarray(x, dtype=float)
    grad = np.empty_like(x)
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = math.pi / 2
        grad[i] = (function(x + step) - function(x - step)) / 2
    return grad


def vqe(hamiltonian, ansatz, initial, noise=None, max_iterations: int = 200, tolerance: float = 1e-10) -> VQEResult:
    """Minimize the energy with BFGS and parameter-shift gradients."""
    hamiltonian = hamiltonian if isinstance(hamiltonian, PauliSum) else PauliSum(hamiltonian)
    evaluations, history = 0, []

    def f(x):
        nonlocal evaluations
        evaluations += 1
        return energy(hamiltonian, ansatz(x), noise)

    r = minimize(f, np.asarray(initial, dtype=float), jac=lambda x: parameter_shift_gradient(f, x),
                 method="BFGS", callback=lambda x: history.append(energy(hamiltonian, ansatz(x), noise)),
                 options={"maxiter": max_iterations, "gtol": math.sqrt(tolerance) * 0.1})
    converged = bool(r.success) or float(np.linalg.norm(r.jac)) < 1e-4
    return VQEResult(float(r.fun), r.x, evaluations, converged, history)
