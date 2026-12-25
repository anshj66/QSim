"""Matrix product state simulation with controlled truncation.

The state of n qubits is a chain of tensors ``A[i]`` with shape
``(left bond, 2, right bond)``; site ``i`` is qubit ``i``. The chain is kept in mixed
canonical form around one centre site: everything to its left is left-isometric and
everything to its right is right-isometric. In that form, discarding singular values
at the centre is the optimal local truncation, and the discarded weight is exactly
the squared 2-norm that is lost.
"""

from __future__ import annotations

import math
import time

import numpy as np
import scipy.linalg

from ..circuit import Barrier, GateOp, IfElse, Measure, Reset, WhileLoop
from ..errors import ValidationError
from ..measurement import validate_shots, worst_case_sampling_error
from ..memory import check_allocation
from ..observables import MatrixObservable, PauliString, PauliSum
from ..observables.analysis import entropy_of_spectrum
from ..observables.pauli import _PAULI
from ..state import StateVector
from ..state.statevector import resolve_dtype, validate_num_qubits
from .base import (
    Backend, CostEstimate, Result, Support, normalize_observables, register_string,
    resolve_seed, rounding_estimate,
)

#: Singular values below this fraction of the largest one are rounding noise.
ROUNDING_CUTOFF = 1e-14


def _svd(m):
    try:
        return np.linalg.svd(m, full_matrices=False)
    except np.linalg.LinAlgError:  # rare failure of the divide-and-conquer driver
        return scipy.linalg.svd(m, full_matrices=False, lapack_driver="gesvd")


class MatrixProductState:
    """A matrix product state with an orthogonality centre and a truncation record."""

    def __init__(self, num_qubits: int, max_bond: int | None = None, cutoff: float = 0.0, dtype=np.complex128):
        self.num_qubits = validate_num_qubits(num_qubits)
        if max_bond is not None and max_bond < 1:
            raise ValidationError("max_bond must be at least 1")
        if not 0 <= cutoff < 1:
            raise ValidationError("cutoff must be in [0, 1)")
        self.dtype = resolve_dtype(dtype)
        self.max_bond = max_bond
        self.cutoff = float(cutoff)
        site = np.zeros((1, 2, 1), dtype=self.dtype)
        site[0, 0, 0] = 1
        self.tensors = [site.copy() for _ in range(self.num_qubits)]
        self.centre = 0
        self.discarded: list[float] = []  # discarded weight of every lossy truncation
        self.peak_bond = 1
        self.work: list | None = None  # set to a list to log (kind, left bond, right bond)

    def copy(self) -> "MatrixProductState":
        new = object.__new__(MatrixProductState)
        new.__dict__.update(self.__dict__)
        new.tensors = list(self.tensors)  # tensors are replaced, never edited in place
        new.discarded = list(self.discarded)
        return new

    @classmethod
    def from_statevector(cls, state: StateVector, max_bond=None, cutoff=0.0) -> "MatrixProductState":
        mps = cls(state.num_qubits, max_bond, cutoff)
        rest = state.data.astype(np.complex128).reshape((2,) * state.num_qubits)
        rest = np.transpose(rest).reshape(1, -1)  # axis 0 becomes qubit 0
        tensors = []
        for _ in range(state.num_qubits - 1):
            left = rest.shape[0]
            u, s, vh = _svd(rest.reshape(left * 2, -1))
            keep = mps._truncate(s)
            tensors.append(u[:, :keep].reshape(left, 2, keep))
            s = s[:keep] / np.linalg.norm(s[:keep])
            rest = s[:, None] * vh[:keep]
        tensors.append(rest.reshape(-1, 2, 1))
        mps.tensors, mps.centre = tensors, state.num_qubits - 1
        return mps

    # --- bookkeeping ------------------------------------------------------

    @property
    def bond_dimensions(self) -> list[int]:
        return [t.shape[2] for t in self.tensors[:-1]]

    @property
    def max_bond_dimension(self) -> int:
        return max(self.bond_dimensions, default=1)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    @property
    def is_exact(self) -> bool:
        return not self.discarded

    @property
    def fidelity_estimate(self) -> float:
        """Product of (1 - discarded weight). Accurate when truncations are independent."""
        return float(np.exp(np.sum(np.log1p(-np.array(self.discarded))))) if self.discarded else 1.0

    @property
    def truncation_error(self) -> float:
        return 1.0 - self.fidelity_estimate

    @property
    def state_error_bound(self) -> float:
        """Rigorous bound on the 2-norm distance to the exact state (up to phase and rounding).

        Each truncation moves the normalized state by sqrt(2 - 2 sqrt(1 - w)). Unitaries
        preserve distances, so the triangle inequality adds the steps. Not valid after a
        mid-circuit measurement or a noise step.
        """
        w = np.array(self.discarded)
        return float(np.sum(np.sqrt(np.maximum(2 - 2 * np.sqrt(1 - w), 0)))) if self.discarded else 0.0

    def _truncate(self, s) -> int:
        """Number of singular values to keep; records whatever weight is dropped."""
        weights = s.astype(np.float64) ** 2
        total = weights.sum()
        keep = max(1, int(np.count_nonzero(s > ROUNDING_CUTOFF * s[0])))
        if self.cutoff > 0:
            tail = np.cumsum(weights[::-1])[::-1] / total  # tail[k]: weight dropped by keeping k
            within = np.nonzero(tail <= self.cutoff)[0]
            if len(within):
                keep = min(keep, max(1, int(within[0])))
        if self.max_bond is not None:
            keep = min(keep, self.max_bond)
        lost = float(weights[keep:].sum() / total)
        if lost > 1e-26:  # above the rounding cutoff squared
            self.discarded.append(min(lost, 1 - 1e-16))
        self.peak_bond = max(self.peak_bond, keep)
        return keep

    def _move_centre(self, site: int) -> None:
        while self.centre < site:
            i = self.centre
            a = self.tensors[i]
            if self.work is not None:
                self.work.append(("move", a.shape[0], a.shape[2]))
            q, r = np.linalg.qr(a.reshape(-1, a.shape[2]))
            self.tensors[i] = q.reshape(a.shape[0], 2, -1)
            self.tensors[i + 1] = np.tensordot(r, self.tensors[i + 1], axes=(1, 0))
            self.centre += 1
        while self.centre > site:
            i = self.centre
            a = self.tensors[i]
            if self.work is not None:
                self.work.append(("move", a.shape[0], a.shape[2]))
            q, r = np.linalg.qr(a.reshape(a.shape[0], -1).conj().T)
            self.tensors[i] = q.conj().T.reshape(-1, 2, a.shape[2])
            self.tensors[i - 1] = np.tensordot(self.tensors[i - 1], r.conj().T, axes=(2, 0))
            self.centre -= 1

    # --- gates ------------------------------------------------------------

    def apply_1q(self, matrix, site: int) -> None:
        """Local unitaries keep every canonical condition, so the centre stays put."""
        if self.work is not None:
            self.work.append(("local", self.tensors[site].shape[0], self.tensors[site].shape[2]))
        self.tensors[site] = np.einsum("ab,lbr->lar", np.asarray(matrix, dtype=self.dtype), self.tensors[site])

    def _apply_block(self, matrix, first: int, k: int) -> None:
        """Apply a matrix to sites first..first+k-1; site ``first`` is its lowest bit."""
        self._move_centre(min(max(self.centre, first), first + k - 1))
        theta = self.tensors[first]
        for i in range(first + 1, first + k):
            theta = np.tensordot(theta, self.tensors[i], axes=(-1, 0))
        left, right = theta.shape[0], theta.shape[-1]
        if self.work is not None:
            self.work.append((f"block{k}", left, right))
        # The SVD needs about five arrays of this size.
        check_allocation(5 * theta.nbytes, f"an MPS update with bond dimensions {left} and {right}")
        # Axes 1..k are sites first.., so reversing them puts the highest site first.
        order = tuple(range(k, 0, -1))
        theta = np.transpose(theta, (0,) + order + (k + 1,)).reshape(left, 1 << k, right)
        theta = np.einsum("ab,lbr->lar", np.asarray(matrix, dtype=self.dtype), theta)
        theta = np.transpose(theta.reshape((left,) + (2,) * k + (right,)), (0,) + order + (k + 1,))
        # Split from the left; the centre ends on the last site of the block.
        for i in range(first, first + k - 1):
            left = theta.shape[0]
            rest = theta.shape[2:]
            u, s, vh = _svd(theta.reshape(left * 2, -1))
            keep = self._truncate(s)
            s = s[:keep] / np.linalg.norm(s[:keep])
            self.tensors[i] = u[:, :keep].reshape(left, 2, keep).astype(self.dtype, copy=False)
            theta = (s[:, None] * vh[:keep]).reshape((keep,) + rest)
        self.tensors[first + k - 1] = theta.astype(self.dtype, copy=False)
        self.centre = first + k - 1

    def _swap_sites(self, i: int) -> None:
        self._apply_block(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]), i, 2)

    def apply(self, matrix, qubits) -> None:
        """Apply a unitary to any qubits; ``qubits[j]`` is bit ``j`` of the matrix index.

        Distant qubits are brought together by SWAPs and returned afterwards.
        """
        qubits = [int(q) for q in qubits]
        k = len(qubits)
        if k == 1:
            self.apply_1q(matrix, qubits[0])
            return
        order = sorted(range(k), key=lambda j: qubits[j])
        ordered = [qubits[j] for j in order]
        if order != list(range(k)):
            matrix = permute_matrix(np.asarray(matrix), order)
        anchor = ordered[0]
        swaps = []
        for j in range(1, k):
            for site in range(ordered[j] - 1, anchor + j - 1, -1):
                self._swap_sites(site)
                swaps.append(site)
        self._apply_block(matrix, anchor, k)
        for site in reversed(swaps):
            self._swap_sites(site)

    # --- measurement and noise ----------------------------------------------

    def local_density(self, site: int) -> np.ndarray:
        """Reduced 2x2 density matrix of one qubit."""
        self._move_centre(site)
        a = self.tensors[site]
        return np.einsum("lar,lbr->ab", a, a.conj())

    def measure(self, site: int, u: float) -> int:
        """Measure one qubit using the uniform random number ``u``, and collapse."""
        rho = self.local_density(site)
        p1 = rho[1, 1].real / (rho[0, 0].real + rho[1, 1].real)
        bit = int(u < p1)
        a = self.tensors[site].copy()
        a[:, 1 - bit, :] = 0
        self.tensors[site] = a / np.linalg.norm(a)
        return bit

    def apply_kraus(self, kraus, site: int, u: float) -> int:
        """Sample one single-qubit Kraus operator and apply it at the centre."""
        rho = self.local_density(site)
        if self.work is not None:
            self.work.append(("kraus", self.tensors[site].shape[0], self.tensors[site].shape[2]))
        p = np.array([np.einsum("ab,bc,ac->", k, rho, k.conj()).real for k in kraus])
        i = min(int(np.searchsorted(np.cumsum(p), u * p.sum(), side="right")), len(kraus) - 1)
        if p[i] <= 0:
            i = int(np.argmax(p))
        a = np.einsum("ab,lbr->lar", kraus[i].astype(self.dtype), self.tensors[site])
        self.tensors[site] = a / np.linalg.norm(a)
        return i

    def sample(self, shots: int, rng) -> np.ndarray:
        """Independent samples as an array (shots, n) of bits, in O(n chi^2) per shot."""
        self._move_centre(0)
        bits = np.empty((shots, self.num_qubits), dtype=np.uint8)
        env = np.ones((shots, 1), dtype=self.dtype)
        for i, a in enumerate(self.tensors):
            candidates = np.tensordot(env, a, axes=(1, 0))  # (shots, 2, right)
            p = np.sum(np.abs(candidates) ** 2, axis=2).astype(np.float64)
            bit = (rng.random(shots) * p.sum(axis=1) < p[:, 1]).astype(np.uint8)
            chosen = candidates[np.arange(shots), bit]
            env = chosen / np.linalg.norm(chosen, axis=1, keepdims=True)
            bits[:, i] = bit
        return bits

    # --- values -----------------------------------------------------------

    def norm(self) -> float:
        return float(np.linalg.norm(self.tensors[self.centre]))

    def amplitude(self, label) -> complex:
        from ..state import index_of

        index = index_of(label, self.num_qubits)
        v = np.ones(1, dtype=np.complex128)
        for i, a in enumerate(self.tensors):
            v = v @ a[:, (index >> i) & 1, :]
        return complex(v[0])

    def to_statevector(self) -> StateVector:
        check_allocation(16 << self.num_qubits, f"a {self.num_qubits}-qubit state vector")
        t = self.tensors[0].reshape(2, -1)
        for a in self.tensors[1:]:  # new qubits become the most significant index bits
            t = np.einsum("xl,lar->axr", t, a).reshape(-1, a.shape[2])
        return StateVector(t.reshape(-1).astype(self.dtype), validate=False)

    def _transfer(self, operators: dict[int, np.ndarray]) -> complex:
        """<psi| product of single-site operators |psi>, using only the sites it must."""
        first, last = min(operators), max(operators)
        self._move_centre(min(max(self.centre, first), last))
        env = np.eye(self.tensors[first].shape[0], dtype=np.complex128)
        for i in range(first, last + 1):
            a = self.tensors[i]
            if self.work is not None:
                self.work.append(("transfer", a.shape[0], a.shape[2]))
            b = np.einsum("ab,lbr->lar", operators[i], a) if i in operators else a
            env = np.einsum("lm,lar->mar", env, b, optimize=True)
            env = np.einsum("mar,mas->rs", env, a.conj(), optimize=True)
        return complex(np.trace(env))

    def mps_expectation(self, observable) -> float:
        if isinstance(observable, PauliSum):
            return float(sum(c * self.mps_expectation(p) for p, c in observable.terms))
        if isinstance(observable, PauliString):
            if observable.num_qubits != self.num_qubits:
                raise ValidationError("observable and state have different numbers of qubits")
            if not observable.support:
                return 1.0
            return self._transfer({q: _PAULI[observable.letter(q)] for q in observable.support}).real
        if isinstance(observable, MatrixObservable) and len(observable.qubits) == 1:
            return self._transfer({observable.qubits[0]: observable.matrix_data}).real
        if isinstance(observable, MatrixObservable):
            # Expand in Pauli strings; fine for the few qubits such observables use.
            k, total = len(observable.qubits), 0.0
            for code in range(4**k):
                letters = ["IXYZ"[(code >> (2 * j)) & 3] for j in range(k)]
                m = np.eye(1)
                for letter in letters:
                    m = np.kron(_PAULI[letter], m)
                c = np.trace(m @ observable.matrix_data).real / (1 << k)
                if abs(c) > 1e-14:
                    active = {q: _PAULI[p] for q, p in zip(observable.qubits, letters) if p != "I"}
                    total += c * (self._transfer(active).real if active else 1.0)
            return float(total)
        raise ValidationError("unsupported observable for an MPS")

    def expectation(self, observable) -> float:
        from ..observables import as_observable

        return self.mps_expectation(as_observable(observable))

    def schmidt_values(self, cut: int) -> np.ndarray:
        """Schmidt coefficients between qubits 0..cut and the rest."""
        self._move_centre(cut)
        a = self.tensors[cut]
        return np.linalg.svd(a.reshape(-1, a.shape[2]), compute_uv=False)

    def entanglement_entropy(self, cut: int) -> float:
        return entropy_of_spectrum(self.schmidt_values(cut) ** 2)

    def canonical_error(self) -> float:
        """Largest violation of the isometry conditions, for tests."""
        worst = 0.0
        for i, a in enumerate(self.tensors):
            if i < self.centre:
                g = np.einsum("lar,las->rs", a.conj(), a)
            elif i > self.centre:
                g = np.einsum("lar,mar->lm", a, a.conj())
            else:
                continue
            worst = max(worst, float(np.max(np.abs(g - np.eye(len(g))))))
        return worst

    def __repr__(self):
        return (f"MatrixProductState({self.num_qubits} qubits, bond dimension {self.max_bond_dimension}, "
                f"truncation error {self.truncation_error:.2e})")


def permute_matrix(matrix: np.ndarray, order) -> np.ndarray:
    """Relabel index bits: new bit ``j`` is old bit ``order[j]``."""
    k = len(order)
    x = np.arange(1 << k)
    old = np.zeros_like(x)
    for new_bit, old_bit in enumerate(order):
        old |= ((x >> new_bit) & 1) << old_bit
    return matrix[np.ix_(old, old)]


class MPSBackend(Backend):
    """Matrix product state engine.

    Parameters
    ----------
    max_bond : largest bond dimension kept, or ``None`` for no cap.
    cutoff : discarded weight allowed at each splitting; ``0`` keeps everything.

    With ``max_bond=None`` and ``cutoff=0`` the simulation is exact. Noise is supported
    through trajectories, for single-qubit channels.
    """

    name = "mps"

    def __init__(self, max_bond: int | None = None, cutoff: float = 0.0, dtype=np.complex128):
        self.max_bond, self.cutoff = max_bond, float(cutoff)
        self.dtype = resolve_dtype(dtype)
        MatrixProductState(1, max_bond, cutoff, dtype)  # validates the options

    # --- contract ---------------------------------------------------------

    def supports(self, circuit, noise=None) -> Support:
        if circuit.num_qubits < 1:
            return Support(False, "the circuit has no qubits")
        for op in circuit.operations:
            if isinstance(op, (IfElse, WhileLoop)):
                return Support(False, "structured control flow is not implemented for MPS")
            if isinstance(op, GateOp) and len(op.qubits) > 6:
                return Support(False, f"gate '{op.name}' spans {len(op.qubits)} qubits; at most 6 are supported")
            if noise is not None and isinstance(op, GateOp):
                if any(c.num_qubits > 1 for c, _ in noise.channels_for(op)):
                    return Support(False, "only single-qubit noise channels are implemented for MPS")
        return Support(True)

    def estimate(self, circuit, noise=None, *, trajectories=None, **options) -> CostEstimate:
        from ..planner.cost import get_cost_model

        return get_cost_model().mps(circuit, noise, trajectories=trajectories,
                                    max_bond=self.max_bond, cutoff=self.cutoff)

    def run(self, circuit, noise=None, shots=None, seed=None, *, observables=None,
            trajectories=None, keep_state=True) -> Result:
        self._require_support(circuit, noise)
        n = circuit.num_qubits
        shots = None if shots is None else validate_shots(shots)
        observables = normalize_observables(observables)
        seed = resolve_seed(seed)
        noise = None if noise is None or noise.is_trivial else noise
        gate_noise = noise is not None and any(
            noise.channels_for(op) for op in circuit.operations if isinstance(op, GateOp))
        terminal = circuit.terminal_measurements()
        start = time.perf_counter()
        stochastic = gate_noise or terminal is None
        if stochastic:
            if shots is None:
                total = validate_shots(trajectories) if trajectories else (1000 if gate_noise else 1)
            else:
                total = shots
        else:
            total = 1

        rngs = np.random.SeedSequence(seed).spawn(total)
        counts: dict[int, int] = {}
        values = {name: [] for name in observables}
        mps = None
        peak_bond, peak_bytes, worst_infidelity, exact = 1, 0, 0.0, True
        infidelity_sum = 0.0
        for stream in rngs:
            rng = np.random.default_rng(stream)
            mps, creg = self._trajectory(circuit, noise, terminal, rng)
            peak_bond = max(peak_bond, mps.peak_bond)
            peak_bytes = max(peak_bytes, mps.nbytes)
            exact &= mps.is_exact
            infidelity_sum += mps.truncation_error
            worst_infidelity = max(worst_infidelity, mps.truncation_error)
            for name, o in observables.items():
                values[name].append(mps.mps_expectation(o))
            if shots is not None:
                self._collect(mps, creg, terminal, noise, rng, 1 if stochastic else shots, n, counts)

        width = n if terminal == {} else max(circuit.num_clbits, 1)
        means = {k: float(np.mean(v)) for k, v in values.items()}
        errors = {k: float(np.std(v, ddof=1) / math.sqrt(total)) for k, v in values.items()} if total > 1 else {}
        metadata = {
            "max_bond_dimension": peak_bond, "max_bond": self.max_bond, "cutoff": self.cutoff,
            "worst_truncation_error": worst_infidelity,
        }
        if not stochastic:
            metadata["fidelity_estimate"] = mps.fidelity_estimate
            metadata["state_error_bound"] = mps.state_error_bound
        if gate_noise:
            metadata["trajectories"] = total
            metadata["variance"] = {k: float(np.var(v, ddof=1)) if total > 1 else 0.0 for k, v in values.items()}
        elif stochastic:
            metadata["sampled_outcomes"] = True
        sampling = max(errors.values(), default=0.0)
        if shots is not None or (gate_noise and not errors):
            sampling = max(sampling, worst_case_sampling_error(shots or total))
        return Result(
            backend=self.name, num_qubits=n, precision=self.dtype.name, seed=seed, shots=shots,
            runtime_seconds=time.perf_counter() - start, memory_bytes=peak_bytes,
            state=mps if keep_state and total == 1 and not gate_noise else None,
            counts={register_string(k, width): v for k, v in sorted(counts.items())} if shots else None,
            expectations=means or None, expectation_errors=errors or None,
            sampling_error=sampling, truncation_error=infidelity_sum / total,
            numerical_error=rounding_estimate(self.dtype, len(circuit), mps.norm() - 1),
            state_exact=exact and not gate_noise, metadata=metadata,
        )

    # --- helpers ----------------------------------------------------------

    def _trajectory(self, circuit, noise, terminal, rng, work=None):
        mps = MatrixProductState(circuit.num_qubits, self.max_bond, self.cutoff, self.dtype)
        mps.work = work
        creg = 0
        for op in circuit.operations:
            if isinstance(op, Barrier) or (op.condition is not None and not op.condition.holds(creg)):
                continue
            if isinstance(op, GateOp):
                if op.gate.name != "id":
                    mps.apply(op.matrix(), op.qubits)
                if noise is not None:
                    for channel, qubits in noise.channels_for(op):
                        self._noise(mps, channel, qubits[0], rng.random())
            elif isinstance(op, Measure) and terminal is None:
                bit = self._record(mps.measure(op.qubit, rng.random()), op.qubit, noise, rng)
                creg = (creg & ~(1 << op.clbit)) | (bit << op.clbit)
            elif isinstance(op, Reset):
                if mps.measure(op.qubit, rng.random()):
                    mps.apply_1q(_PAULI["X"], op.qubit)
        return mps, creg

    @staticmethod
    def _noise(mps, channel, site, u):
        mixed = channel.mixed_unitary
        if mixed is None:
            mps.apply_kraus(channel.kraus, site, u)
            return
        probabilities, unitaries, identity = mixed
        i = min(int(np.searchsorted(np.cumsum(probabilities), u, side="right")), len(unitaries) - 1)
        if not identity[i]:
            mps.apply_1q(unitaries[i], site)

    @staticmethod
    def _record(bit, qubit, noise, rng) -> int:
        error = noise.readout_for(qubit) if noise is not None else None
        if error is None:
            return int(bit)
        return int(bit) ^ int(rng.random() < (error.p0_given_1 if bit else error.p1_given_0))

    def _collect(self, mps, creg, terminal, noise, rng, shots, n, counts):
        if terminal is None:
            counts[creg] = counts.get(creg, 0) + shots
            return
        bits = mps.sample(shots, rng)
        mapping = terminal if terminal else {q: q for q in range(n)}
        for row in bits:
            key = 0
            for clbit, qubit in mapping.items():
                bit = self._record(row[qubit], qubit, noise if terminal else None, rng)
                key |= bit << clbit
            counts[key] = counts.get(key, 0) + 1
