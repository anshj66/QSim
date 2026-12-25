"""Quantum channels in Kraus form, and classical readout error.

A channel maps rho to sum_i K_i rho K_i^dagger with sum_i K_i^dagger K_i = I.
Matrix index bit ``j`` refers to the ``j``-th qubit the channel is applied to.
"""

from __future__ import annotations

import math

import numpy as np

from ..errors import ChannelError
from ..gates.library import I2, X, Y, Z

COMPLETENESS_TOLERANCE = 1e-10


class KrausChannel:
    """A completely positive, trace-preserving map, validated when it is created."""

    def __init__(self, kraus, name: str = "kraus", parameters: dict | None = None):
        ops = [np.array(k, dtype=np.complex128) for k in kraus]
        if not ops:
            raise ChannelError("a channel needs at least one Kraus operator")
        dim = ops[0].shape[0]
        n = dim.bit_length() - 1
        if dim < 2 or 1 << n != dim or any(k.shape != (dim, dim) for k in ops):
            raise ChannelError("Kraus operators must be square matrices of the same size 2^k")
        if not all(np.all(np.isfinite(k)) for k in ops):
            raise ChannelError("Kraus operators must be finite")
        total = sum(k.conj().T @ k for k in ops)
        error = float(np.max(np.abs(total - np.eye(dim))))
        if error > COMPLETENESS_TOLERANCE:
            raise ChannelError(f"Kraus operators are not complete: |sum K^dagger K - I| = {error:.3g}")
        # Operators that are exactly zero carry no information.
        ops = [k for k in ops if np.max(np.abs(k)) > 1e-15]
        self.kraus = tuple(ops)
        for k in self.kraus:
            k.setflags(write=False)
        self.num_qubits = n
        self.name = name
        self.parameters = dict(parameters or {})
        self._mixed_unitary = self._find_mixed_unitary()
        self._diagonal = all(np.count_nonzero(k - np.diag(np.diag(k))) == 0 for k in self.kraus)

    def _find_mixed_unitary(self):
        """``(probabilities, unitaries, is_identity)`` if every K_i is sqrt(p) times a unitary."""
        probabilities, unitaries, identity = [], [], []
        dim = 1 << self.num_qubits
        for k in self.kraus:
            gram = k.conj().T @ k
            p = gram[0, 0].real
            if np.max(np.abs(gram - p * np.eye(dim))) > 1e-12:
                return None
            u = k / math.sqrt(p)
            probabilities.append(p)
            unitaries.append(u)
            identity.append(bool(np.max(np.abs(u - u[0, 0] * np.eye(dim))) < 1e-12))
        p = np.array(probabilities)
        return p / p.sum(), unitaries, np.array(identity)

    @property
    def mixed_unitary(self):
        return self._mixed_unitary

    @property
    def is_identity(self) -> bool:
        return self._mixed_unitary is not None and bool(np.all(self._mixed_unitary[2]))

    @property
    def is_diagonal(self) -> bool:
        """Whether the superoperator is diagonal, as it is for pure dephasing."""
        return self._diagonal

    def superoperator(self) -> np.ndarray:
        """Matrix acting on the vectorized state, with column bits below row bits.

        Entry index is ``c + 2^k r`` for ``rho[r, c]``, matching
        :class:`~ketforge.state.DensityMatrix`.
        """
        return sum(np.kron(k, k.conj()) for k in self.kraus)

    def choi(self) -> np.ndarray:
        """Choi matrix sum_ij |i><j| (x) E(|i><j|). Positive if and only if E is CP."""
        dim = 1 << self.num_qubits
        out = np.zeros((dim * dim, dim * dim), dtype=np.complex128)
        for i in range(dim):
            for j in range(dim):
                unit = np.zeros((dim, dim), dtype=np.complex128)
                unit[i, j] = 1
                out += np.kron(unit, self.apply(unit))
        return out

    def apply(self, rho: np.ndarray) -> np.ndarray:
        """Direct application to a dense matrix, used for checks."""
        return sum(k @ rho @ k.conj().T for k in self.kraus)

    def compose(self, then: "KrausChannel") -> "KrausChannel":
        """The channel that applies ``self`` first and ``then`` second."""
        if then.num_qubits != self.num_qubits:
            raise ChannelError("channels act on different numbers of qubits")
        products = [b @ a for a in self.kraus for b in then.kraus]
        return KrausChannel.from_superoperator(
            sum(np.kron(k, k.conj()) for k in products), f"{then.name}*{self.name}"
        )

    @classmethod
    def from_superoperator(cls, superop: np.ndarray, name="channel") -> "KrausChannel":
        """Recover at most 4^k Kraus operators from the eigenvectors of the Choi matrix."""
        dim = int(round(superop.shape[0] ** 0.5))
        s = superop.reshape(dim, dim, dim, dim)  # [r', c', r, c]
        choi = np.transpose(s, (0, 2, 1, 3)).reshape(dim * dim, dim * dim)  # [(r', r), (c', c)]
        w, v = np.linalg.eigh((choi + choi.conj().T) / 2)
        if w[0] < -1e-9:
            raise ChannelError("map is not completely positive")
        ops = [math.sqrt(x) * v[:, i].reshape(dim, dim) for i, x in enumerate(w) if x > 1e-14]
        return cls(ops, name)

    def process_fidelity(self, unitary=None) -> float:
        """Entanglement fidelity with a target unitary, the identity by default."""
        dim = 1 << self.num_qubits
        u = np.eye(dim) if unitary is None else np.asarray(unitary)
        return float(sum(abs(np.trace(u.conj().T @ k)) ** 2 for k in self.kraus) / dim**2)

    def average_gate_fidelity(self, unitary=None) -> float:
        """(d F_process + 1) / (d + 1)."""
        dim = 1 << self.num_qubits
        return (dim * self.process_fidelity(unitary) + 1) / (dim + 1)

    def tensor(self, other: "KrausChannel") -> "KrausChannel":
        """Independent channels; ``other`` acts on the higher qubits."""
        return KrausChannel([np.kron(b, a) for a in self.kraus for b in other.kraus],
                            f"{other.name}(x){self.name}")

    def __repr__(self):
        args = ", ".join(f"{k}={v:.4g}" for k, v in self.parameters.items())
        return f"KrausChannel({self.name}{'; ' + args if args else ''}, {self.num_qubits} qubit(s))"


def _probability(value, name) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ChannelError(f"{name} must be between 0 and 1, got {value}")
    return value


def bit_flip(p: float) -> KrausChannel:
    """X with probability p. Shrinks <Y> and <Z> by 1 - 2p."""
    p = _probability(p, "p")
    return KrausChannel([math.sqrt(1 - p) * I2, math.sqrt(p) * X], "bit_flip", {"p": p})


def phase_flip(p: float) -> KrausChannel:
    """Z with probability p. Shrinks <X> and <Y> by 1 - 2p."""
    p = _probability(p, "p")
    return KrausChannel([math.sqrt(1 - p) * I2, math.sqrt(p) * Z], "phase_flip", {"p": p})


def bit_phase_flip(p: float) -> KrausChannel:
    """Y with probability p. Shrinks <X> and <Z> by 1 - 2p."""
    p = _probability(p, "p")
    return KrausChannel([math.sqrt(1 - p) * I2, math.sqrt(p) * Y], "bit_phase_flip", {"p": p})


def depolarizing(p: float, num_qubits: int = 1) -> KrausChannel:
    """A uniformly random non-identity Pauli error with total probability p.

    For one qubit: K0 = sqrt(1-p) I and K1..K3 = sqrt(p/3) X, Y, Z, which shrinks
    every Bloch component by 1 - 4p/3. This is *not* the convention that replaces
    the state by the maximally mixed state with probability p.
    """
    p = _probability(p, "p")
    if num_qubits < 1 or num_qubits > 3:
        raise ChannelError("depolarizing noise is provided for 1 to 3 qubits")
    paulis = [np.eye(1, dtype=np.complex128)]
    for _ in range(num_qubits):
        paulis = [np.kron(b, a) for b in (I2, X, Y, Z) for a in paulis]
    errors = len(paulis) - 1
    kraus = [math.sqrt(1 - p) * paulis[0]] + [math.sqrt(p / errors) * m for m in paulis[1:]]
    return KrausChannel(kraus, "depolarizing", {"p": p})


def amplitude_damping(gamma: float) -> KrausChannel:
    """|1> decays to |0> with probability gamma. Coherence shrinks by sqrt(1 - gamma)."""
    g = _probability(gamma, "gamma")
    return KrausChannel(
        [np.diag([1.0, math.sqrt(1 - g)]), np.array([[0, math.sqrt(g)], [0, 0]])],
        "amplitude_damping", {"gamma": g},
    )


def phase_damping(lam: float) -> KrausChannel:
    """Populations are kept and coherence shrinks by sqrt(1 - lambda)."""
    lam = _probability(lam, "lambda")
    return KrausChannel(
        [np.diag([1.0, math.sqrt(1 - lam)]), np.diag([0.0, math.sqrt(lam)])],
        "phase_damping", {"lambda": lam},
    )


def thermal_relaxation(t1: float, t2: float, time: float, excited_population: float = 0.0) -> KrausChannel:
    """Relaxation for a duration ``time`` with time constants T1 and T2.

    The excited population decays toward ``excited_population`` as e^(-t/T1) and
    coherence decays as e^(-t/T2). T2 > 2 T1 is unphysical and is rejected.
    """
    for value, name in ((t1, "T1"), (t2, "T2")):
        if not math.isfinite(value) or value <= 0:
            raise ChannelError(f"{name} must be positive and finite")
    if not math.isfinite(time) or time < 0:
        raise ChannelError("time must be non-negative and finite")
    if t2 > 2 * t1 * (1 + 1e-12):
        raise ChannelError(f"T2 = {t2} exceeds 2*T1 = {2 * t1}, which is unphysical")
    pe = _probability(excited_population, "excited_population")
    gamma = 1 - math.exp(-time / t1)
    # Amplitude damping already shrinks coherence by e^(-t/2T1); dephasing supplies the rest.
    lam = max(0.0, 1 - math.exp(-2 * time / t2 + time / t1))
    down = [math.sqrt(1 - pe) * k for k in amplitude_damping(gamma).kraus]
    up = [math.sqrt(pe) * X @ k @ X for k in amplitude_damping(gamma).kraus]
    damping = KrausChannel([k for k in down + up], "generalized_amplitude_damping")
    channel = damping.compose(phase_damping(lam))
    return KrausChannel(channel.kraus, "thermal_relaxation",
                        {"T1": t1, "T2": t2, "time": time, "excited_population": pe})


class ReadoutError:
    """Classical assignment error. ``matrix[r, m]`` is P(record r | true outcome m)."""

    def __init__(self, p1_given_0: float, p0_given_1: float | None = None):
        a = _probability(p1_given_0, "P(1|0)")
        b = _probability(p1_given_0 if p0_given_1 is None else p0_given_1, "P(0|1)")
        self.p1_given_0, self.p0_given_1 = a, b
        self.matrix = np.array([[1 - a, b], [a, 1 - b]])
        self.matrix.setflags(write=False)

    @property
    def is_trivial(self) -> bool:
        return self.p1_given_0 == 0 and self.p0_given_1 == 0

    def __repr__(self):
        return f"ReadoutError(P(1|0)={self.p1_given_0:.4g}, P(0|1)={self.p0_given_1:.4g})"
