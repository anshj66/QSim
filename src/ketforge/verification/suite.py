"""One-call self-checks. They are also what the planted-bug tests must defeat."""

from __future__ import annotations

import numpy as np

from ..kernels import apply_gate, get_kernels
from . import oracle


def check_kernels(kernels="auto", num_circuits: int = 12, atol: float = 1e-12) -> list[str]:
    """Compare a kernel set with the Kronecker oracle. Returns a list of failures."""
    from ..benchmarks.circuits import random_circuit

    k = get_kernels(kernels) if isinstance(kernels, str) else kernels
    failures = []
    for seed in range(num_circuits):
        circuit = random_circuit(4, 25, seed)
        states = np.eye(16, dtype=np.complex128).reshape(-1)
        for op in circuit.operations:
            apply_gate(k, states, op.gate, op.targets, op.controls)
        error = float(np.max(np.abs(states.reshape(16, 16).T - oracle.circuit_unitary(circuit))))
        if not error <= atol:
            failures.append(f"circuit {seed}: unitary differs from the oracle by {error:.2e}")
    return failures


def check_noise(backend=None, atol: float = 1e-12) -> list[str]:
    """Compare noisy density matrices with the oracle and check that they are physical."""
    from .. import noise as nz
    from ..backends import DensityMatrixBackend
    from ..benchmarks.circuits import random_circuit

    backend = backend or DensityMatrixBackend()
    channels = [nz.bit_flip(0.1), nz.phase_flip(0.1), nz.bit_phase_flip(0.1), nz.depolarizing(0.1),
                nz.amplitude_damping(0.2), nz.phase_damping(0.2), nz.thermal_relaxation(50, 60, 10)]
    failures = []
    for i, channel in enumerate(channels):
        model = nz.NoiseModel().add_channel(channel)
        circuit = random_circuit(3, 12, seed=i)
        rho = backend.run(circuit, model).state
        error = float(np.max(np.abs(rho.matrix - oracle.simulate_density(circuit, model))))
        if not error <= atol:
            failures.append(f"{channel.name}: density matrix differs from the oracle by {error:.2e}")
        if abs(rho.trace() - 1) > atol or rho.hermiticity_error() > atol or rho.min_eigenvalue() < -atol:
            failures.append(f"{channel.name}: the result is not a physical state")
    return failures


def check_backends(atol: float = 1e-10) -> list[str]:
    """State vector, density matrix, MPS and tensor network must agree."""
    from ..backends import get_backend
    from ..benchmarks.circuits import random_circuit

    failures = []
    for seed in range(6):
        circuit = random_circuit(5, 20, seed)
        psi = get_backend("statevector").run(circuit).state.data
        others = {
            "mps": get_backend("mps").run(circuit).state.to_statevector().data,
            "tensor_network": get_backend("tensor_network").run(circuit).state.data,
        }
        for name, other in others.items():
            error = float(np.max(np.abs(other - psi)))
            if not error <= atol:
                failures.append(f"{name} differs from the state vector by {error:.2e}")
        rho = get_backend("density_matrix").run(circuit).state.matrix
        error = float(np.max(np.abs(rho - np.outer(psi, psi.conj()))))
        if not error <= atol:
            failures.append(f"density_matrix differs from the state vector by {error:.2e}")
    return failures


def run_all() -> dict[str, list[str]]:
    """Every self-check, as ``{name: failures}``. Used by ``ketforge verify``."""
    return {
        "numpy kernels": check_kernels("numpy"),
        "compiled kernels": check_kernels("auto"),
        "noise channels": check_noise(),
        "backends agree": check_backends(),
    }
