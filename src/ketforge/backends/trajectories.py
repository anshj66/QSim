"""Noisy simulation by averaging random pure-state trajectories.

Each trajectory starts in a pure state, applies the gates, and at every noisy step
picks one Kraus operator with probability ``||K_i psi||^2``. The average over
trajectories converges to the density matrix with error ``1/sqrt(R)``.

Trajectories run in batches stored back to back, so one kernel call advances the
whole batch. The noise logic here samples Kraus operators; the density-matrix
backend applies superoperators. The two therefore check each other.
"""

from __future__ import annotations

import time

import numpy as np

from ..circuit import Barrier, GateOp, IfElse, Measure, Reset, WhileLoop
from ..errors import ValidationError
from ..gates.library import I2, X
from ..kernels import apply_gate, get_kernels
from ..measurement import validate_shots, worst_case_sampling_error
from ..memory import check_allocation, density_matrix_bytes, format_bytes, get_memory_limit, statevector_bytes
from ..observables import PauliString, PauliSum, expectation
from ..state import DensityMatrix, StateVector
from ..state.statevector import resolve_dtype
from .base import (
    Backend, CostEstimate, Result, Support, normalize_observables, register_string,
    resolve_seed, rounding_estimate,
)

#: Amplitudes per batch. About 1 MiB in double precision, which fits in L2 cache.
BATCH_AMPLITUDES = 1 << 16
DEFAULT_TRAJECTORIES = 1000


class TrajectoryBackend(Backend):
    """Stochastic simulation with ``2^n`` memory per trajectory."""

    name = "trajectories"

    def __init__(self, dtype=np.complex128, kernels: str = "auto"):
        self.dtype = resolve_dtype(dtype)
        self.kernels = get_kernels(kernels)

    # --- contract ---------------------------------------------------------

    def supports(self, circuit, noise=None) -> Support:
        if circuit.num_qubits < 1:
            return Support(False, "the circuit has no qubits")
        needed = statevector_bytes(circuit.num_qubits, self.dtype.itemsize)
        if needed > get_memory_limit():
            return Support(False, f"needs {format_bytes(needed)}, above the limit of {format_bytes(get_memory_limit())}")
        return Support(True)

    def estimate(self, circuit, noise=None, *, trajectories: int = DEFAULT_TRAJECTORIES, **options) -> CostEstimate:
        from ..planner.cost import get_cost_model

        return get_cost_model().trajectories(circuit, noise, trajectories)

    def run(self, circuit, noise=None, shots=None, seed=None, *, observables=None,
            trajectories=None, initial_state=None, return_density=False) -> Result:
        """Run ``trajectories`` independent trajectories.

        With ``shots``, each shot is one trajectory sampled once, so the counts are
        independent samples. ``return_density`` also accumulates the average
        density matrix, which is meant for small cross-checks.
        """
        self._require_support(circuit, noise)
        n, dim = circuit.num_qubits, 1 << circuit.num_qubits
        if shots is not None:
            shots = validate_shots(shots)
            if trajectories not in (None, shots):
                raise ValidationError("each shot is one trajectory: give shots or trajectories, not both")
            total = shots
        else:
            total = validate_shots(trajectories or DEFAULT_TRAJECTORIES)
        observables = normalize_observables(observables)
        seed = resolve_seed(seed)
        initial = self._initial(n, initial_state)
        batch = max(1, min(total, BATCH_AMPLITUDES // dim))
        memory = batch * dim * self.dtype.itemsize
        if return_density:
            memory += check_allocation(density_matrix_bytes(n), f"the averaged {n}-qubit density matrix")
        check_allocation(memory, f"a batch of {batch} trajectories")

        start = time.perf_counter()
        self._loop_limit = False
        self._gate_count = 0
        terminal = circuit.terminal_measurements()
        ops = [op for op in circuit.operations if not isinstance(op, Barrier)]
        if terminal is not None:
            ops = [op for op in ops if not isinstance(op, Measure)]
        plan = {id(op): noise.channels_for(op) for op in _walk(ops) if isinstance(op, GateOp)} if noise else {}

        counts: dict[int, int] = {}
        sums = {name: np.zeros(2) for name in observables}
        density = np.zeros((dim, dim), dtype=np.complex128) if return_density else None
        num_batches = -(-total // batch)
        streams = np.random.SeedSequence(seed).spawn(num_batches)
        drift = 0.0
        for index, stream in enumerate(streams):
            size = min(batch, total - index * batch)
            rng = np.random.default_rng(stream)
            states = np.tile(initial, size)
            creg = np.zeros((size, max(circuit.num_clbits, 1)), dtype=np.uint8)
            self._run(ops, states, creg, dim, plan, noise, rng)
            if index == 0:
                drift = abs(self.kernels.norm_squared(states) / size - 1.0)
            if observables:
                for name, o in observables.items():
                    v = self._expectations(states, dim, o)
                    sums[name] += (v.sum(), (v * v).sum())
            if density is not None:
                psi = states.reshape(size, dim)
                density += psi.T @ psi.conj()
            if shots is not None:
                if terminal is not None:
                    self._sample_terminal(states, dim, n, creg, terminal, noise, rng)
                    if not terminal:
                        for v, f in zip(*np.unique(self._last_indices, return_counts=True)):
                            counts[int(v)] = counts.get(int(v), 0) + int(f)
                        continue
                for row, f in zip(*np.unique(creg, axis=0, return_counts=True)):
                    key = sum(int(b) << j for j, b in enumerate(row))
                    counts[key] = counts.get(key, 0) + int(f)

        means = {k: float(v[0] / total) for k, v in sums.items()}
        variance = {k: float(max(v[1] / total - means[k] ** 2, 0.0) * total / max(total - 1, 1)) for k, v in sums.items()}
        errors = {k: float(np.sqrt(v / total)) for k, v in variance.items()}
        width = max(circuit.num_clbits, 1) if terminal != {} else n
        metadata = {"kernels": self.kernels.name, "trajectories": total, "batch_size": batch,
                    "variance": variance}
        if self._loop_limit:
            metadata["loop_limit_reached"] = True
        sampling = max(errors.values(), default=0.0)
        if shots is not None or not errors:
            sampling = max(sampling, worst_case_sampling_error(total))
        return Result(
            backend=self.name, num_qubits=n, precision=self.dtype.name, seed=seed, shots=shots,
            runtime_seconds=time.perf_counter() - start, memory_bytes=memory,
            state=DensityMatrix(density / total, copy=False, validate=False) if density is not None else None,
            counts={register_string(k, width): v for k, v in sorted(counts.items())} if shots else None,
            expectations=means or None, expectation_errors=errors or None, sampling_error=sampling,
            numerical_error=rounding_estimate(self.dtype, self._gate_count // max(num_batches, 1), drift),
            state_exact=False, metadata=metadata,
        )

    # --- evolution --------------------------------------------------------

    def _initial(self, n, initial_state):
        if initial_state is None:
            return StateVector.zero(n, self.dtype).data
        if not isinstance(initial_state, StateVector):
            initial_state = StateVector(initial_state)
        if initial_state.num_qubits != n:
            raise ValidationError("the initial state has the wrong number of qubits")
        return initial_state.data.astype(self.dtype)

    def _run(self, ops, states, creg, dim, plan, noise, rng):
        for op in ops:
            if isinstance(op, WhileLoop):
                for iteration in range(op.max_iterations + 1):
                    active = _holds(op.condition, creg)
                    if not active.any():
                        break
                    if iteration == op.max_iterations:
                        self._loop_limit = True
                        break
                    self._on_subset(active, op.body, states, creg, dim, plan, noise, rng)
            elif isinstance(op, IfElse):
                active = _holds(op.condition, creg)
                self._on_subset(active, op.then_body, states, creg, dim, plan, noise, rng)
                self._on_subset(~active, op.else_body, states, creg, dim, plan, noise, rng)
            elif isinstance(op, Barrier):
                continue
            elif op.condition is not None:
                self._on_subset(_holds(op.condition, creg), [op], states, creg, dim, plan, noise, rng, strip=True)
            else:
                self._apply(op, states, creg, dim, plan, noise, rng)

    def _on_subset(self, active, ops, states, creg, dim, plan, noise, rng, strip=False):
        """Run ``ops`` on the trajectories selected by a mask."""
        if not ops or not active.any():
            return
        runner = (lambda s, c: self._apply(ops[0], s, c, dim, plan, noise, rng)) if strip else (
            lambda s, c: self._run(ops, s, c, dim, plan, noise, rng))
        if active.all():
            runner(states, creg)
            return
        rows = states.reshape(-1, dim)
        subset, sub_creg = rows[active].reshape(-1), creg[active]
        runner(subset, sub_creg)
        rows[active] = subset.reshape(-1, dim)
        creg[active] = sub_creg

    def _apply(self, op, states, creg, dim, plan, noise, rng):
        size = states.size // dim
        if isinstance(op, GateOp):
            apply_gate(self.kernels, states, op.gate, op.targets, op.controls)
            self._gate_count += 1
            for channel, qubits in plan.get(id(op), ()):
                self._sample_channel(states, dim, channel, qubits, rng.random(size))
                self._gate_count += 1
        elif isinstance(op, Measure):
            outcome = self.kernels.batched_measure(states, dim, op.qubit, rng.random(size))
            creg[:, op.clbit] = self._record(outcome, op.qubit, noise, rng)
        elif isinstance(op, Reset):
            outcome = self.kernels.batched_measure(states, dim, op.qubit, rng.random(size))
            self.kernels.batched_unitary_choice(states, dim, (op.qubit,), [I2, X], [True, False], outcome)

    def _sample_channel(self, states, dim, channel, qubits, uniforms):
        mixed = channel.mixed_unitary
        if mixed is None:
            self.kernels.batched_kraus(states, dim, qubits, channel.kraus, uniforms)
            return
        probabilities, unitaries, identity = mixed  # state-independent probabilities
        choices = np.minimum(np.searchsorted(np.cumsum(probabilities), uniforms, side="right"), len(unitaries) - 1)
        if not identity[choices].all():
            self.kernels.batched_unitary_choice(states, dim, qubits, unitaries, identity, choices)

    @staticmethod
    def _record(outcome, qubit, noise, rng):
        error = noise.readout_for(qubit) if noise is not None else None
        if error is None:
            return outcome
        flip = np.where(outcome == 1, error.p0_given_1, error.p1_given_0)
        return outcome ^ (rng.random(len(outcome)) < flip)

    def _sample_terminal(self, states, dim, n, creg, terminal, noise, rng):
        """One sample per trajectory from its final distribution."""
        psi = states.reshape(-1, dim)
        cumulative = np.cumsum(psi.real.astype(np.float64) ** 2 + psi.imag.astype(np.float64) ** 2, axis=1)
        u = rng.random(len(psi)) * cumulative[:, -1]
        indices = np.minimum((cumulative <= u[:, None]).sum(axis=1), dim - 1)
        self._last_indices = indices
        for clbit, qubit in terminal.items():
            creg[:, clbit] = self._record((indices >> qubit) & 1, qubit, noise, rng)

    def _expectations(self, states, dim, observable):
        if isinstance(observable, PauliString):
            if 1 << observable.num_qubits != dim:
                raise ValidationError("observable and circuit have different numbers of qubits")
            return self.kernels.batched_pauli_expectation(
                states, dim, observable.x_mask, observable.z_mask, observable.num_y)
        if isinstance(observable, PauliSum):
            return sum(c * self._expectations(states, dim, p) for p, c in observable.terms)
        return np.array([expectation(StateVector(s, validate=False), observable) for s in states.reshape(-1, dim)])


def _holds(condition, creg) -> np.ndarray:
    active = np.ones(len(creg), dtype=bool)
    for j, b in enumerate(condition.bits):
        active &= creg[:, b] == ((condition.value >> j) & 1)
    return active


def _walk(ops):
    for op in ops:
        yield op
        for body in ("then_body", "else_body", "body"):
            yield from _walk(getattr(op, body, ()))
