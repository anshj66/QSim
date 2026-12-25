"""Quantum algorithms built only on ketforge circuits and backends.

Every module explains its mathematics and its limitations in the docstring.
"""

from .amplitude_estimation import (
    amplitude_estimation, exact_amplitude, expectation_circuit, maximum_likelihood_estimation,
)
from .bernstein_vazirani import bernstein_vazirani, secret_oracle
from .complexity import query_counts
from .counting import quantum_counting
from .deutsch_jozsa import deutsch_jozsa
from .grover import grover_search
from .oracles import bit_oracle, phase_oracle
from .phase_estimation import ideal_distribution, phase_estimation, phase_estimation_circuit
from .qaoa import qaoa_circuit, qaoa_maxcut
from .qft import inverse_qft_circuit, qft_circuit
from .shor import factor, find_period, period_finding_circuit
from .simon import simon, simon_oracle
from .superdense import send, superdense_circuit
from .teleportation import average_fidelity, teleport, teleportation_circuit
from .vqe import H2_HAMILTONIAN, H2_NUCLEAR_REPULSION, hardware_efficient_ansatz, transverse_ising, vqe

__all__ = [
    "superdense_circuit", "send", "teleportation_circuit", "teleport", "average_fidelity",
    "deutsch_jozsa", "bernstein_vazirani", "secret_oracle", "simon", "simon_oracle",
    "qft_circuit", "inverse_qft_circuit", "phase_estimation", "phase_estimation_circuit",
    "ideal_distribution", "grover_search", "quantum_counting", "amplitude_estimation",
    "maximum_likelihood_estimation", "expectation_circuit", "exact_amplitude", "vqe",
    "hardware_efficient_ansatz", "transverse_ising", "H2_HAMILTONIAN", "H2_NUCLEAR_REPULSION",
    "qaoa_maxcut", "qaoa_circuit", "factor", "find_period", "period_finding_circuit",
    "bit_oracle", "phase_oracle", "query_counts",
]
