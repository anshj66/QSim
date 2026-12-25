"""Quantum teleportation of an unknown one-qubit state.

Alice holds |psi> on qubit 0 and half of a Bell pair on qubit 1; Bob holds qubit 2.
A Bell measurement by Alice leaves Bob with X^b Z^a |psi>, and he applies the
correction selected by her two classical bits.

Limitation: two classical bits must be sent, so nothing travels faster than light,
and the original state is destroyed, in agreement with the no-cloning theorem.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..backends import DensityMatrixBackend, StateVectorBackend
from ..circuit import Circuit
from ..observables import reduced_density_matrix, state_fidelity
from ..state import DensityMatrix, StateVector, zero_state


@dataclass(frozen=True)
class TeleportationResult:
    outcome: str  # Alice's two bits
    received: DensityMatrix  # Bob's qubit
    fidelity: float


def teleportation_circuit(prepare: Circuit | None = None) -> Circuit:
    """Three-qubit circuit. ``prepare`` is an optional one-qubit circuit making |psi>."""
    c = Circuit(3, 2, name="teleportation")
    if prepare is not None:
        c.compose(prepare, [0])
    c.h(1).cx(1, 2).barrier()
    c.cx(0, 1).h(0).measure([0, 1], [0, 1])
    with c.when(1):
        c.x(2)
    with c.when(0):
        c.z(2)
    return c


def teleport(state: StateVector, seed=None) -> TeleportationResult:
    """Teleport a one-qubit state once, with a random measurement outcome."""
    r = StateVectorBackend().run(teleportation_circuit(), seed=seed, initial_state=state.tensor(zero_state(2)))
    received = reduced_density_matrix(r.state, [2])
    return TeleportationResult(r.metadata["classical_bits"], received, state_fidelity(state, received))


def average_fidelity(state: StateVector, noise=None) -> float:
    """Fidelity averaged exactly over all four outcomes, optionally with noise."""
    r = DensityMatrixBackend().run(teleportation_circuit(), noise, initial_state=state.tensor(zero_state(2)))
    return state_fidelity(state, r.state.partial_trace([2]))
