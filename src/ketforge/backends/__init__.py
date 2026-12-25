"""Simulation engines behind one contract."""

from ..errors import ValidationError
from .base import Backend, CostEstimate, Result, Support
from .density_matrix import DensityMatrixBackend
from .mps import MatrixProductState, MPSBackend
from .statevector import StateVectorBackend
from .tensor_network import TensorNetworkBackend
from .trajectories import TrajectoryBackend

BACKENDS = {
    "statevector": StateVectorBackend,
    "density_matrix": DensityMatrixBackend,
    "trajectories": TrajectoryBackend,
    "mps": MPSBackend,
    "tensor_network": TensorNetworkBackend,
}


def get_backend(name: str, **options) -> Backend:
    """Create a backend by name."""
    if name not in BACKENDS:
        raise ValidationError(f"unknown backend '{name}', choose from {sorted(BACKENDS)}")
    return BACKENDS[name](**options)


__all__ = [
    "Backend", "Result", "Support", "CostEstimate", "StateVectorBackend", "DensityMatrixBackend",
    "TrajectoryBackend", "MPSBackend", "MatrixProductState", "TensorNetworkBackend",
    "BACKENDS", "get_backend",
]
