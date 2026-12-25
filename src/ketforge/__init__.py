"""ketforge: a from-scratch, verification-first quantum circuit simulator.

Conventions, in short: qubit 0 is the least significant bit, bitstrings put qubit 0
on the right, entropy uses base-2 logarithms, and fidelity is |<a|b>|^2.
"""

from . import gates, noise, observables
from .backends import (
    CostEstimate, DensityMatrixBackend, MatrixProductState, MPSBackend, Result,
    StateVectorBackend, TensorNetworkBackend, TrajectoryBackend, get_backend,
)
from .circuit import Circuit, Register, load, save
from .errors import (
    ChannelError, CircuitError, KetforgeError, MemoryLimitError, UnsupportedError, ValidationError,
)
from .gates import Gate
from .measurement import measure, sample_counts
from .memory import get_memory_limit, set_memory_limit
from .noise import NoiseModel, ReadoutError
from .observables import (
    MatrixObservable, PauliString, PauliSum, concurrence, entanglement_entropy, expectation,
    partial_trace, purity, reduced_density_matrix, state_fidelity, von_neumann_entropy,
)
from .state import (
    DensityMatrix, StateVector, basis_state, bell_state, ghz_state, minus_state, plus_state,
    random_state, random_unitary, w_state, zero_state,
)

__version__ = "1.1.0"


def simulate(circuit, noise=None, shots=None, seed=None, *, backend="auto", target_error=None,
             observables=None, **options) -> Result:
    """Run a circuit and return a :class:`Result`.

    ``backend='auto'`` lets the planner choose and stores its reasons in
    ``result.metadata['plan']``. Any backend name runs that backend directly.
    """
    if backend == "auto":
        from .planner import Planner

        return Planner().run(circuit, noise, shots, seed, target_error=target_error,
                             observables=observables, **options)
    return get_backend(backend).run(circuit, noise, shots, seed, observables=observables, **options)


__all__ = [
    "Circuit", "Register", "Gate", "load", "save", "simulate", "get_backend", "Result", "CostEstimate",
    "StateVectorBackend", "DensityMatrixBackend", "TrajectoryBackend", "MPSBackend",
    "MatrixProductState", "TensorNetworkBackend", "StateVector", "DensityMatrix", "NoiseModel",
    "ReadoutError", "PauliString", "PauliSum", "MatrixObservable", "expectation", "measure",
    "sample_counts", "partial_trace", "reduced_density_matrix", "von_neumann_entropy", "purity",
    "entanglement_entropy", "concurrence", "state_fidelity", "zero_state", "basis_state",
    "plus_state", "minus_state", "bell_state", "ghz_state", "w_state", "random_state",
    "random_unitary", "get_memory_limit", "set_memory_limit", "gates", "noise", "observables",
    "KetforgeError", "ValidationError", "CircuitError", "ChannelError", "MemoryLimitError",
    "UnsupportedError", "__version__",
]
