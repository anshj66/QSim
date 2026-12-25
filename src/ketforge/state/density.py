"""Mixed states stored as a flat array of ``4^n`` complex entries (row-major)."""

from __future__ import annotations

import numpy as np

from ..errors import ValidationError
from ..memory import check_allocation, density_matrix_bytes
from .statevector import StateVector, bitstring, marginal, resolve_dtype, validate_num_qubits


class DensityMatrix:
    """An n-qubit density matrix.

    Entry ``rho[r, c]`` is stored at ``r * 2^n + c``. Seen as a state on ``2n``
    qubits, bits ``0..n-1`` are the column index and bits ``n..2n-1`` the row index.
    """

    def __init__(self, data, dtype=None, *, copy: bool = True, validate: bool = True):
        array = np.asarray(data)
        if array.ndim == 2:
            if array.shape[0] != array.shape[1]:
                raise ValidationError("a density matrix must be square")
            array = array.reshape(-1)
        if dtype is None:
            dtype = array.dtype if array.dtype == np.complex64 else np.complex128
        dtype = resolve_dtype(dtype)
        if array.ndim != 1:
            raise ValidationError("a density matrix must be a square matrix or a flat array")
        bits = array.size.bit_length() - 1
        if array.size < 4 or 1 << bits != array.size or bits % 2:
            raise ValidationError(f"length {array.size} is not 4^n with n >= 1")
        self.num_qubits = bits // 2
        check_allocation(array.size * dtype.itemsize, f"a {self.num_qubits}-qubit density matrix")
        self.data = np.array(array, dtype=dtype, copy=True, order="C") if copy else np.ascontiguousarray(array, dtype=dtype)
        if validate:
            self.check_valid()

    # --- construction -----------------------------------------------------

    @classmethod
    def zero(cls, num_qubits: int, dtype=np.complex128) -> "DensityMatrix":
        n = validate_num_qubits(num_qubits)
        dtype = resolve_dtype(dtype)
        check_allocation(density_matrix_bytes(n, dtype.itemsize), f"a {n}-qubit density matrix")
        data = np.zeros(1 << (2 * n), dtype=dtype)
        data[0] = 1.0
        return cls(data, dtype, copy=False, validate=False)

    @classmethod
    def from_statevector(cls, state: StateVector, dtype=None) -> "DensityMatrix":
        dtype = resolve_dtype(dtype or state.dtype)
        check_allocation(density_matrix_bytes(state.num_qubits, dtype.itemsize), "a density matrix")
        return cls(np.outer(state.data, state.data.conj()).astype(dtype), copy=False, validate=False)

    @classmethod
    def maximally_mixed(cls, num_qubits: int, dtype=np.complex128) -> "DensityMatrix":
        rho = cls.zero(num_qubits, dtype)
        rho.data[:] = 0
        rho.data[:: rho.dim + 1] = 1.0 / rho.dim
        return rho

    @classmethod
    def mixture(cls, weights, states) -> "DensityMatrix":
        """sum_i w_i |psi_i><psi_i| for probabilities ``weights``."""
        weights = np.asarray(weights, dtype=float)
        if np.any(weights < 0) or abs(weights.sum() - 1) > 1e-10 or len(weights) != len(states):
            raise ValidationError("weights must be probabilities, one per state")
        rho = cls.zero(states[0].num_qubits)
        rho.data[:] = 0
        for w, s in zip(weights, states):
            rho.data += w * np.outer(s.data, s.data.conj()).reshape(-1)
        return rho

    def copy(self) -> "DensityMatrix":
        return DensityMatrix(self.data, self.dtype, validate=False)

    # --- properties -------------------------------------------------------

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def dim(self) -> int:
        return 1 << self.num_qubits

    @property
    def matrix(self) -> np.ndarray:
        """The matrix as a ``2^n x 2^n`` view."""
        return self.data.reshape(self.dim, self.dim)

    def trace(self) -> complex:
        return complex(self.data[:: self.dim + 1].astype(np.complex128).sum())

    def hermiticity_error(self) -> float:
        """Largest entry of |rho - rho^dagger|."""
        m = self.matrix
        return float(np.max(np.abs(m - m.conj().T)))

    def eigenvalues(self) -> np.ndarray:
        m = self.matrix.astype(np.complex128, copy=False)
        return np.linalg.eigvalsh((m + m.conj().T) / 2)

    def min_eigenvalue(self) -> float:
        return float(self.eigenvalues()[0])

    def check_valid(self, atol: float | None = None) -> None:
        """Raise unless trace is 1 and the matrix is Hermitian and positive."""
        if atol is None:
            atol = 1e-10 if self.dtype == np.complex128 else 1e-5
        if not np.all(np.isfinite(self.data)):
            raise ValidationError("density matrix entries must be finite")
        if abs(self.trace() - 1) > atol:
            raise ValidationError(f"trace is {self.trace():.12g}, not 1")
        if self.hermiticity_error() > atol:
            raise ValidationError("density matrix is not Hermitian")
        smallest = self.min_eigenvalue()
        if smallest < -atol:
            raise ValidationError(f"density matrix has a negative eigenvalue {smallest:.3g}")

    def purity(self) -> float:
        """Tr(rho^2)."""
        return float(np.sum(np.abs(self.data.astype(np.complex128, copy=False)) ** 2))

    def entropy(self) -> float:
        from ..observables import von_neumann_entropy

        return von_neumann_entropy(self)

    def probabilities(self, qubits=None) -> np.ndarray:
        p = self.data[:: self.dim + 1].real.astype(np.float64)
        p = np.clip(p, 0.0, None)
        return p if qubits is None else marginal(p, self.num_qubits, qubits)

    def probability_dict(self, threshold: float = 1e-12) -> dict[str, float]:
        p = self.probabilities()
        return {bitstring(i, self.num_qubits): float(p[i]) for i in np.nonzero(p > threshold)[0]}

    # --- delegates --------------------------------------------------------

    def partial_trace(self, keep) -> "DensityMatrix":
        """Reduced state of the qubits in ``keep``; ``keep[j]`` becomes qubit ``j``."""
        from ..observables import reduced_density_matrix

        return reduced_density_matrix(self, keep)

    def fidelity(self, other) -> float:
        from ..observables import state_fidelity

        return state_fidelity(self, other)

    def expectation(self, observable) -> float:
        from ..observables import expectation

        return expectation(self, observable)

    def sample(self, shots: int, seed=None, qubits=None) -> dict[str, int]:
        from ..measurement import sample_counts

        return sample_counts(self.probabilities(qubits), shots, seed)

    def measure(self, qubits, seed=None):
        from ..measurement import measure

        return measure(self, qubits, seed)

    def __repr__(self):
        return f"DensityMatrix({self.num_qubits} qubits, purity={self.purity():.6f})"
