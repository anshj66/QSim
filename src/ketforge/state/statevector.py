"""Pure states stored as a flat array of ``2^n`` complex amplitudes."""

from __future__ import annotations

import numpy as np

from ..errors import ValidationError
from ..memory import check_allocation, statevector_bytes

SUPPORTED_DTYPES = (np.complex128, np.complex64)


def resolve_dtype(dtype) -> np.dtype:
    names = {"double": np.complex128, "single": np.complex64}
    resolved = np.dtype(names.get(dtype, dtype) if isinstance(dtype, str) else dtype)
    if resolved not in (np.dtype(np.complex128), np.dtype(np.complex64)):
        raise ValidationError(f"dtype must be complex128 or complex64, got {resolved}")
    return resolved


def norm_tolerance(dtype) -> float:
    """Largest accepted deviation of the norm for user-supplied states."""
    return 1e-10 if np.dtype(dtype) == np.complex128 else 1e-5


def validate_num_qubits(num_qubits) -> int:
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, (int, np.integer)):
        raise ValidationError("the number of qubits must be an integer")
    if num_qubits < 1:
        raise ValidationError("at least one qubit is required")
    return int(num_qubits)


def bitstring(index: int, num_qubits: int) -> str:
    """Label of a basis state. Qubit 0 is the rightmost character."""
    return format(int(index), f"0{num_qubits}b")


def index_of(label, num_qubits: int) -> int:
    """Inverse of :func:`bitstring`. Also accepts an integer index."""
    if isinstance(label, str):
        if len(label) != num_qubits or set(label) - {"0", "1"}:
            raise ValidationError(f"'{label}' is not a bitstring of length {num_qubits}")
        return int(label, 2)
    index = int(label)
    if not 0 <= index < (1 << num_qubits):
        raise ValidationError(f"basis index {index} is out of range for {num_qubits} qubits")
    return index


class StateVector:
    """An n-qubit pure state. Index ``x`` has qubit ``q`` equal to bit ``q`` of ``x``."""

    def __init__(self, data, dtype=None, *, copy: bool = True, validate: bool = True):
        array = np.asarray(data)
        if dtype is None:
            dtype = array.dtype if array.dtype == np.complex64 else np.complex128
        dtype = resolve_dtype(dtype)
        array = np.array(array, dtype=dtype, copy=True, order="C") if copy else np.ascontiguousarray(array, dtype=dtype)
        if array.ndim != 1:
            raise ValidationError("a state vector must be one-dimensional")
        n = array.size.bit_length() - 1
        if array.size < 2 or 1 << n != array.size:
            raise ValidationError(f"length {array.size} is not 2^n with n >= 1")
        if validate:
            if not np.all(np.isfinite(array)):
                raise ValidationError("amplitudes must be finite")
            norm = float(np.linalg.norm(array.astype(np.complex128, copy=False)))
            if abs(norm - 1.0) > norm_tolerance(dtype):
                raise ValidationError(f"state is not normalized: norm = {norm:.12g}")
        self.data = array
        self.num_qubits = n

    # --- construction -----------------------------------------------------

    @classmethod
    def zero(cls, num_qubits: int, dtype=np.complex128) -> "StateVector":
        """The initial state |0...0>."""
        n = validate_num_qubits(num_qubits)
        dtype = resolve_dtype(dtype)
        check_allocation(statevector_bytes(n, dtype.itemsize), f"a {n}-qubit state vector")
        data = np.zeros(1 << n, dtype=dtype)
        data[0] = 1.0
        return cls(data, dtype, copy=False, validate=False)

    @classmethod
    def normalized(cls, data, dtype=np.complex128) -> "StateVector":
        """Build a state from an unnormalized vector."""
        array = np.asarray(data, dtype=np.complex128)
        norm = np.linalg.norm(array)
        if not np.isfinite(norm) or norm == 0:
            raise ValidationError("cannot normalize a zero or non-finite vector")
        return cls((array / norm).astype(resolve_dtype(dtype)))

    def copy(self) -> "StateVector":
        return StateVector(self.data, self.dtype, validate=False)

    # --- basic properties -------------------------------------------------

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def dim(self) -> int:
        return self.data.size

    def norm(self) -> float:
        return float(np.linalg.norm(self.data.astype(np.complex128, copy=False)))

    def amplitude(self, label) -> complex:
        return complex(self.data[index_of(label, self.num_qubits)])

    def probabilities(self, qubits=None) -> np.ndarray:
        """Outcome probabilities, optionally marginalized to ``qubits``.

        In the marginal, bit ``j`` of the index refers to ``qubits[j]``.
        """
        p = self.data.real.astype(np.float64) ** 2 + self.data.imag.astype(np.float64) ** 2
        return p if qubits is None else marginal(p, self.num_qubits, qubits)

    def probability_dict(self, threshold: float = 1e-12) -> dict[str, float]:
        p = self.probabilities()
        return {bitstring(i, self.num_qubits): float(p[i]) for i in np.nonzero(p > threshold)[0]}

    # --- comparison -------------------------------------------------------

    def inner(self, other: "StateVector") -> complex:
        """<self|other>."""
        if other.num_qubits != self.num_qubits:
            raise ValidationError("states have different numbers of qubits")
        return complex(np.vdot(self.data.astype(np.complex128, copy=False), other.data))

    def fidelity(self, other: "StateVector") -> float:
        """|<self|other>|^2, the squared convention."""
        return abs(self.inner(other)) ** 2

    def tensor(self, other: "StateVector") -> "StateVector":
        """``other`` is placed on the higher-numbered qubits."""
        check_allocation(statevector_bytes(self.num_qubits + other.num_qubits, 16), "a tensor product")
        return StateVector(np.kron(other.data, self.data), validate=False)

    # --- conveniences that delegate to other modules -----------------------

    def expectation(self, observable) -> float:
        from ..observables import expectation

        return expectation(self, observable)

    def sample(self, shots: int, seed=None, qubits=None) -> dict[str, int]:
        from ..measurement import sample_counts

        return sample_counts(self.probabilities(qubits), shots, seed)

    def measure(self, qubits, seed=None):
        """Collapse a copy of the state. Returns ``(outcome_bits, new_state)``."""
        from ..measurement import measure

        return measure(self, qubits, seed)

    def evolve(self, circuit) -> "StateVector":
        """Apply a measurement-free circuit and return the new state."""
        from ..backends.statevector import StateVectorBackend

        return StateVectorBackend(dtype=self.dtype).run(circuit, initial_state=self).state

    def __len__(self):
        return self.data.size

    def __repr__(self):
        terms = []
        order = np.argsort(-np.abs(self.data), kind="stable")[:4]
        for i in sorted(order):
            a = complex(self.data[i])
            if abs(a) > 1e-12:
                terms.append(f"({a.real:+.4f}{a.imag:+.4f}j)|{bitstring(i, self.num_qubits)}>")
        more = " + ..." if np.count_nonzero(np.abs(self.data) > 1e-12) > len(terms) else ""
        return f"StateVector({self.num_qubits} qubits: {' + '.join(terms)}{more})"


def marginal(probabilities: np.ndarray, num_qubits: int, qubits) -> np.ndarray:
    """Marginal distribution over ``qubits``; bit ``j`` of the result is ``qubits[j]``."""
    qubits = [int(q) for q in qubits]
    if len(set(qubits)) != len(qubits) or any(not 0 <= q < num_qubits for q in qubits):
        raise ValidationError(f"invalid qubits {qubits} for a {num_qubits}-qubit state")
    if not qubits:
        raise ValidationError("at least one qubit is required")
    tensor = probabilities.reshape((2,) * num_qubits)
    drop = tuple(num_qubits - 1 - q for q in range(num_qubits) if q not in qubits)
    reduced = tensor.sum(axis=drop) if drop else tensor
    remaining = sorted(qubits, reverse=True)  # axis order after the sum
    axes = [remaining.index(q) for q in reversed(qubits)]
    return np.transpose(reduced, axes).reshape(-1)
