"""Independent checks: a naive oracle, symbolic proofs, equivalence tests, other simulators.

``symbolic`` needs SymPy and ``external`` needs Qiskit or Cirq, so neither is
imported here.
"""

from . import oracle
from .equivalence import (
    circuit_unitary,
    equivalent,
    equivalent_after_routing,
    phase_overlap,
    state_difference,
)

__all__ = ["oracle", "circuit_unitary", "equivalent", "equivalent_after_routing",
           "phase_overlap", "state_difference"]
