"""Exact simulation of mixed states and noise."""

from __future__ import annotations

import time

import numpy as np

from ..circuit import Barrier, GateOp, IfElse, Measure, Reset, WhileLoop
from ..errors import ValidationError
from ..kernels import apply_gate, get_kernels, numpy_kernels
from ..measurement import sample_indices, validate_shots, worst_case_sampling_error
from ..memory import check_allocation, density_matrix_bytes, format_bytes, get_memory_limit
from ..observables import expectation
from ..gates import Gate, controlled_matrix
from ..state import DensityMatrix, StateVector
from ..state.statevector import marginal, resolve_dtype
from .base import (
    Backend, CostEstimate, Result, Support, normalize_observables, register_string,
    resolve_seed, rounding_estimate,
)

_PRUNE = 1e-15


class DensityMatrixBackend(Backend):
    """Stores all ``4^n`` entries of the density matrix.

    ``rho`` is treated as a state on ``2n`` qubits: ``U rho U^dagger`` applies ``U``
    to the row bits and its complex conjugate to the column bits. Noise is applied
    as one superoperator per channel.

    Mid-circuit measurement is also exact. The backend keeps one unnormalized
    density matrix for every classical record that can occur.
    """

    name = "density_matrix"

    def __init__(self, dtype=np.complex128, kernels: str = "auto"):
        self.dtype = resolve_dtype(dtype)
        self.kernels = get_kernels(kernels)

    # --- contract ---------------------------------------------------------

    def supports(self, circuit, noise=None) -> Support:
        if circuit.num_qubits < 1:
            return Support(False, "the circuit has no qubits")
        needed = density_matrix_bytes(circuit.num_qubits, self.dtype.itemsize)
        if needed > get_memory_limit():
            return Support(False, f"needs {format_bytes(needed)}, above the limit of {format_bytes(get_memory_limit())}")
        return Support(True)

    def estimate(self, circuit, noise=None, **options) -> CostEstimate:
        from ..planner.cost import get_cost_model

        return get_cost_model().density_matrix(circuit, noise)

    def run(self, circuit, noise=None, shots=None, seed=None, *, observables=None,
            initial_state=None, keep_state=True) -> Result:
        self._require_support(circuit, noise)
        n = circuit.num_qubits
        check_allocation(density_matrix_bytes(n, self.dtype.itemsize), f"a {n}-qubit density matrix")
        shots = None if shots is None else validate_shots(shots)
        observables = normalize_observables(observables)
        seed = resolve_seed(seed)
        rng = np.random.default_rng(seed)
        start = time.perf_counter()
        self._gates = 0
        self._loop_limit = False
        self._superops = {}
        rho = self._initial(n, initial_state)
        terminal = circuit.terminal_measurements()

        if terminal is not None:
            unitary_part = [op for op in circuit.operations if not isinstance(op, Measure)]
            ensemble = self._run(unitary_part, {0: rho}, noise, n)
            rho = ensemble[0]
            qubits = [terminal[c] for c in sorted(terminal)] if terminal else list(range(n))
            clbits = sorted(terminal) if terminal else list(range(n))
            width = circuit.num_clbits if terminal else n
            diagonal = np.clip(rho[:: (1 << n) + 1].real.astype(np.float64), 0, None)
            p = marginal(diagonal, n, qubits)
            if terminal and noise is not None:
                p = self._apply_readout(p, qubits, noise)
            place = lambda i: sum(((int(i) >> j) & 1) << c for j, c in enumerate(clbits))
            distribution = {place(i): float(p[i]) for i in np.nonzero(p > _PRUNE)[0]} if p.size <= 1 << 20 else {}
        else:
            ensemble = self._run(circuit.operations, {0: rho}, noise, n)
            width = max(circuit.num_clbits, 1)
            distribution = {c: float(r[:: (1 << n) + 1].real.sum()) for c, r in ensemble.items()}
            rho = None
            for r in ensemble.values():
                rho = r if rho is None else np.add(rho, r, out=rho)

        final = DensityMatrix(rho, self.dtype, copy=False, validate=False)
        drift = abs(final.trace() - 1.0)
        counts = None
        if shots is not None:
            keys = sorted(distribution)
            weights = np.array([distribution[k] for k in keys])
            values, freq = np.unique(sample_indices(weights, shots, rng), return_counts=True)
            counts = {register_string(keys[v], width): int(f) for v, f in zip(values, freq)}
        probabilities = None
        if circuit.has_measurements and len(distribution) <= 1 << 16:
            probabilities = {register_string(k, width): v for k, v in sorted(distribution.items())}
        values = {name: expectation(final, o) for name, o in observables.items()}
        metadata = {"kernels": self.kernels.name, "classical_records": len(ensemble)}
        if terminal:
            metadata["state_is_before_final_measurement"] = True
        if self._loop_limit:
            metadata["loop_limit_reached"] = True
        return Result(
            backend=self.name, num_qubits=n, precision=self.dtype.name, seed=seed, shots=shots,
            runtime_seconds=time.perf_counter() - start,
            memory_bytes=density_matrix_bytes(n, self.dtype.itemsize) * max(1, len(ensemble)),
            state=final if keep_state else None, counts=counts, probabilities=probabilities,
            expectations=values or None,
            sampling_error=worst_case_sampling_error(shots) if shots else 0.0,
            numerical_error=rounding_estimate(self.dtype, 2 * self._gates, drift),
            metadata=metadata,
        )

    # --- evolution --------------------------------------------------------

    def _initial(self, n, initial_state):
        if initial_state is None:
            return DensityMatrix.zero(n, self.dtype).data
        if isinstance(initial_state, StateVector):
            initial_state = DensityMatrix.from_statevector(initial_state, self.dtype)
        elif not isinstance(initial_state, DensityMatrix):
            initial_state = DensityMatrix(initial_state)
        if initial_state.num_qubits != n:
            raise ValidationError("the initial state has the wrong number of qubits")
        return initial_state.data.astype(self.dtype, copy=True)

    def _run(self, ops, ensemble, noise, n):
        """Apply operations to ``{classical register: unnormalized rho}``."""
        for op in ops:
            if isinstance(op, Barrier) or not ensemble:
                continue
            if isinstance(op, IfElse):
                holds = {c: r for c, r in ensemble.items() if op.condition.holds(c)}
                rest = {c: r for c, r in ensemble.items() if c not in holds}
                ensemble = _merge(self._run(op.then_body, holds, noise, n), self._run(op.else_body, rest, noise, n))
                continue
            if isinstance(op, WhileLoop):
                active, done = ensemble, {}
                for iteration in range(op.max_iterations + 1):
                    done = _merge(done, {c: r for c, r in active.items() if not op.condition.holds(c)})
                    active = {c: r for c, r in active.items() if op.condition.holds(c)}
                    if not active or iteration == op.max_iterations:
                        break
                    active = self._run(op.body, active, noise, n)
                self._loop_limit |= bool(active)
                ensemble = _merge(done, active)
                continue
            selected = ensemble if op.condition is None else {
                c: r for c, r in ensemble.items() if op.condition.holds(c)
            }
            if isinstance(op, GateOp):
                for r in selected.values():
                    self._gate(r, op, noise, n)
            elif isinstance(op, Reset):
                for r in selected.values():
                    self._reset(r, op.qubit, n)
            elif isinstance(op, Measure):
                rest = {c: r for c, r in ensemble.items() if c not in selected}
                ensemble = _merge(rest, self._measure(selected, op, noise, n))
        return ensemble

    def _gate(self, rho, op, noise, n):
        gate = op.gate
        channels = noise.channels_for(op) if noise is not None else []
        if should_merge(op, channels, n):
            key = (gate, len(op.controls), tuple((id(c), tuple(op.qubits.index(q) for q in qs)) for c, qs in channels))
            if key not in self._superops:
                self._superops[key] = merged_superoperator(op, channels)
            self._apply_superoperator(rho, self._superops[key], op.qubits, n)
            return
        apply_gate(self.kernels, rho, gate, tuple(t + n for t in op.targets), tuple(c + n for c in op.controls))
        apply_gate(self.kernels, rho, _conjugate(gate), op.targets, op.controls)
        self._gates += 1
        for channel, qubits in channels:
            self.apply_channel(rho, channel, qubits, n)

    def apply_channel(self, rho, channel, qubits, n):
        """Apply a channel in place as a matrix on (column bits, row bits)."""
        superop = self._superops.get(id(channel))
        if superop is None:
            superop = self._superops[id(channel)] = channel.superoperator()
        self._apply_superoperator(rho, superop, qubits, n)

    def _apply_superoperator(self, rho, superop, qubits, n):
        targets = tuple(qubits) + tuple(q + n for q in qubits)
        if np.count_nonzero(superop - np.diag(np.diag(superop))) == 0:
            self.kernels.apply_diagonal(rho, np.diag(superop), targets)
        else:
            self.kernels.apply_matrix(rho, superop, targets)
        self._gates += 1

    def _reset(self, rho, q, n):
        """Move the |1><1| block onto |0><0| and clear everything else involving |1>."""
        blocks = _blocks(rho, q, n)
        blocks[0, 0] += blocks[1, 1]
        blocks[0, 1][...] = 0
        blocks[1, 0][...] = 0
        blocks[1, 1][...] = 0

    def _measure(self, ensemble, op, noise, n):
        readout = noise.readout_for(op.qubit) if noise is not None else None
        out: dict[int, np.ndarray] = {}
        check_allocation(2 * sum(r.nbytes for r in ensemble.values()), "the branches of a mid-circuit measurement")
        for creg, rho in ensemble.items():
            one = rho.copy()
            for data, keep in ((rho, 0), (one, 1)):
                blocks = _blocks(data, op.qubit, n)
                blocks[0, 1][...] = 0
                blocks[1, 0][...] = 0
                blocks[1 - keep, 1 - keep][...] = 0
                if data[:: (1 << n) + 1].real.sum() <= _PRUNE:
                    continue
                for record in (0, 1):
                    weight = float(record == keep) if readout is None else float(readout.matrix[record, keep])
                    if weight == 0:
                        continue
                    key = (creg & ~(1 << op.clbit)) | (record << op.clbit)
                    part = data * weight if readout is not None else data
                    out[key] = out[key] + part if key in out else part
        return out

    @staticmethod
    def _apply_readout(p, qubits, noise):
        for j, q in enumerate(qubits):
            error = noise.readout_for(q)
            if error is not None:
                t = p.reshape(-1, 2, 1 << j)
                p = np.einsum("rm,amb->arb", error.matrix, t).reshape(-1)
        return p


#: Below this size, building the merged superoperator costs more than it saves.
MERGE_FROM_QUBITS = 7


def should_merge(op, channels, num_qubits: int) -> bool:
    """Whether to apply a gate and its noise as one superoperator.

    One dense pass replaces several. It pays off for large states unless every channel is
    diagonal, and the superoperator stays small only for gates on one or two qubits.
    """
    return (num_qubits >= MERGE_FROM_QUBITS and len(op.qubits) <= 2
            and any(not c.is_diagonal for c, _ in channels))


def merged_superoperator(op, channels) -> np.ndarray:
    """Matrix of "gate, then channels" on (column bits, row bits) of the gate's qubits."""
    k = len(op.qubits)
    dim = 1 << (2 * k)
    u = controlled_matrix(op.gate.matrix, len(op.controls))
    # Column j of the product, stored contiguously, is the image of basis element j.
    columns = np.ascontiguousarray(np.kron(u, u.conj()).T).reshape(-1)
    for channel, qubits in channels:
        local = tuple(op.qubits.index(q) for q in qubits)
        numpy_kernels.apply_matrix(columns, channel.superoperator(), local + tuple(j + k for j in local))
    return columns.reshape(dim, dim).T


class _Blocks:
    """Views of rho indexed by the (row, column) value of one qubit."""

    def __init__(self, rho, q, n):
        self.t = rho.reshape(1 << (n - 1 - q), 2, 1 << (n - 1), 2, 1 << q)

    def __getitem__(self, key):
        return self.t[:, key[0], :, key[1], :]

    def __setitem__(self, key, value):
        self.t[:, key[0], :, key[1], :] = value


_blocks = _Blocks


def _merge(a, b):
    out = dict(a)
    for c, r in b.items():
        out[c] = out[c] + r if c in out else r
    return out


_CONJUGATES: dict = {}


def _conjugate(gate: Gate) -> Gate:
    """The gate with the complex-conjugate matrix, kept in a small cache."""
    if gate.name in ("id", "x", "z", "h", "swap", "ry"):
        return gate  # real matrices
    if gate.name in ("rx", "rz", "p", "rxx", "ryy", "rzz"):
        return Gate(gate.name, tuple(-p for p in gate.params))
    pairs = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx",
             "iswap": "iswapdg", "iswapdg": "iswap"}
    if gate.name in pairs:
        return Gate(pairs[gate.name])
    key = (gate.name, gate.params) if gate.name != "unitary" else gate.matrix.tobytes()
    if key not in _CONJUGATES:
        if len(_CONJUGATES) > 512:
            _CONJUGATES.clear()
        _CONJUGATES[key] = Gate("unitary", matrix=gate.matrix.conj())
    return _CONJUGATES[key]
