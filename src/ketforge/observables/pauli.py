"""Pauli strings, weighted sums of them, and expectation values."""

from __future__ import annotations

import numpy as np

from ..errors import ValidationError
from ..gates.library import I2, X, Y, Z

_PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def _parity(values: np.ndarray) -> np.ndarray:
    """Parity (0 or 1) of the number of set bits."""
    v = values.astype(np.uint64, copy=True)
    for shift in (32, 16, 8, 4, 2, 1):
        v ^= v >> np.uint64(shift)
    return (v & np.uint64(1)).astype(np.int64)


class PauliString:
    """A tensor product of I, X, Y, Z. The rightmost letter acts on qubit 0."""

    __slots__ = ("label", "x_mask", "z_mask", "num_y")

    def __init__(self, label: str):
        if not label or set(label) - set("IXYZ"):
            raise ValidationError(f"'{label}' is not a Pauli string")
        self.label = label
        self.x_mask = self.z_mask = self.num_y = 0
        for q, letter in enumerate(reversed(label)):
            if letter in "XY":
                self.x_mask |= 1 << q
            if letter in "ZY":
                self.z_mask |= 1 << q
            self.num_y += letter == "Y"

    @classmethod
    def from_dict(cls, num_qubits: int, letters: dict[int, str]) -> "PauliString":
        """``PauliString.from_dict(5, {0: 'Z', 3: 'X'})`` is ``IXIIZ``."""
        chars = ["I"] * num_qubits
        for q, letter in letters.items():
            if not 0 <= q < num_qubits:
                raise ValidationError(f"qubit {q} is out of range")
            chars[num_qubits - 1 - q] = letter
        return cls("".join(chars))

    @property
    def num_qubits(self) -> int:
        return len(self.label)

    @property
    def support(self) -> tuple[int, ...]:
        return tuple(q for q, c in enumerate(reversed(self.label)) if c != "I")

    def letter(self, qubit: int) -> str:
        return self.label[self.num_qubits - 1 - qubit]

    def matrix(self) -> np.ndarray:
        """Dense matrix, for small systems."""
        out = np.array([[1.0 + 0j]])
        for letter in self.label:  # leftmost letter is the most significant qubit
            out = np.kron(out, _PAULI[letter])
        return out

    def phases(self, dim: int) -> np.ndarray:
        """``P|x> = phases[x] |x ^ x_mask>``."""
        signs = 1 - 2 * _parity(np.arange(dim, dtype=np.uint64) & np.uint64(self.z_mask))
        return (1j**self.num_y) * signs

    def __eq__(self, other):
        return isinstance(other, PauliString) and self.label == other.label

    def __hash__(self):
        return hash(self.label)

    def __repr__(self):
        return f"PauliString('{self.label}')"


class PauliSum:
    """A real linear combination of Pauli strings, such as a Hamiltonian."""

    def __init__(self, terms):
        items = terms.items() if isinstance(terms, dict) else terms
        merged: dict[str, float] = {}
        for label, coefficient in items:
            label = label.label if isinstance(label, PauliString) else label
            c = complex(coefficient)
            if abs(c.imag) > 1e-12:
                raise ValidationError("coefficients must be real for a Hermitian observable")
            merged[label] = merged.get(label, 0.0) + c.real
        if not merged:
            raise ValidationError("a Pauli sum needs at least one term")
        if len({len(k) for k in merged}) != 1:
            raise ValidationError("all Pauli strings must have the same length")
        self.terms = [(PauliString(k), v) for k, v in merged.items()]

    @property
    def num_qubits(self) -> int:
        return self.terms[0][0].num_qubits

    def matrix(self) -> np.ndarray:
        return sum(c * p.matrix() for p, c in self.terms)

    def ground_energy(self) -> float:
        """Smallest eigenvalue by exact diagonalization, for small systems."""
        return float(np.linalg.eigvalsh(self.matrix())[0])

    def bound(self) -> float:
        """Upper bound on the operator norm: the sum of |coefficients|."""
        return float(sum(abs(c) for _, c in self.terms))

    def __repr__(self):
        body = " ".join(f"{c:+.4g}*{p.label}" for p, c in self.terms[:6])
        return f"PauliSum({body}{' ...' if len(self.terms) > 6 else ''})"


class MatrixObservable:
    """A Hermitian matrix acting on selected qubits. ``qubits[0]`` is the lowest bit."""

    def __init__(self, matrix, qubits):
        m = np.array(matrix, dtype=np.complex128)
        self.qubits = tuple(int(q) for q in qubits)
        if m.shape != (1 << len(self.qubits),) * 2:
            raise ValidationError("matrix size does not match the number of qubits")
        if len(set(self.qubits)) != len(self.qubits):
            raise ValidationError("duplicate qubits in observable")
        if not np.allclose(m, m.conj().T, atol=1e-10):
            raise ValidationError("an observable must be Hermitian")
        self.matrix_data = m

    def bound(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvalsh(self.matrix_data))))


def as_observable(observable):
    """Accept a label, a dict of labels, or an observable object."""
    if isinstance(observable, str):
        return PauliString(observable)
    if isinstance(observable, dict):
        return PauliSum(observable)
    if isinstance(observable, (PauliString, PauliSum, MatrixObservable)):
        return observable
    raise ValidationError(f"cannot interpret {type(observable).__name__} as an observable")


def observable_bound(observable) -> float:
    observable = as_observable(observable)
    return 1.0 if isinstance(observable, PauliString) else observable.bound()


def _pauli_vector(vector, pauli: PauliString) -> float:
    dim = vector.size
    index = np.arange(dim)
    transformed = pauli.phases(dim) * vector
    return float(np.vdot(vector[index ^ pauli.x_mask], transformed).real)


def expectation(state, observable) -> float:
    """<O> for a StateVector, DensityMatrix or matrix product state."""
    from ..state import DensityMatrix, StateVector

    observable = as_observable(observable)
    if hasattr(state, "mps_expectation"):
        return state.mps_expectation(observable)
    if isinstance(observable, PauliSum):
        return float(sum(c * expectation(state, p) for p, c in observable.terms))
    n = state.num_qubits
    if isinstance(observable, PauliString):
        if observable.num_qubits != n:
            raise ValidationError(f"observable acts on {observable.num_qubits} qubits, state has {n}")
        if isinstance(state, StateVector):
            try:
                from ..kernels.numba_kernels import pauli_expectation

                return pauli_expectation(state.data, observable.x_mask, observable.z_mask, observable.num_y)
            except ImportError:
                return _pauli_vector(state.data, observable)
        if isinstance(state, DensityMatrix):
            y = np.arange(state.dim)
            return float(np.sum(observable.phases(state.dim) * state.matrix[y, y ^ observable.x_mask]).real)
    if isinstance(observable, MatrixObservable):
        from .analysis import reduced_density_matrix

        if any(not 0 <= q < n for q in observable.qubits):
            raise ValidationError("observable acts on a qubit outside the state")
        rho = reduced_density_matrix(state, observable.qubits).matrix
        return float(np.sum(observable.matrix_data * rho.T).real)
    raise ValidationError("unsupported state or observable")
