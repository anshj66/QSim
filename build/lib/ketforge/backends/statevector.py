"""Exact simulation of pure states."""

from __future__ import annotations

import time

import numpy as np

from ..circuit import Barrier, GateOp, IfElse, Measure, WhileLoop
from ..errors import UnsupportedError, ValidationError
from ..kernels import apply_gate, get_kernels
from ..measurement import sample_indices, validate_shots, worst_case_sampling_error
from ..memory import check_allocation, get_memory_limit, statevector_bytes
from ..observables import expectation
from ..state import StateVector
from ..state.statevector import marginal, resolve_dtype
from .base import (
    Backend, CostEstimate, Result, Support, normalize_observables, register_string,
    resolve_seed, rounding_estimate,
)


class _Loop:
    """A while loop in progress, with the number of iterations it may still run."""

    __slots__ = ("op", "remaining")

    def __init__(self, op, remaining):
        self.op, self.remaining = op, remaining


class StateVectorBackend(Backend):
    """Stores all ``2^n`` amplitudes.

    Parameters
    ----------
    dtype : ``complex128`` (default) or ``complex64``.
    kernels : ``'auto'``, ``'numba'``, ``'numpy'``, or ``'cupy'`` for a GPU.
    fusion : merge gates into blocks of at most this many qubits before running.
        ``0`` disables fusion.
    device : ``'cpu'`` or ``'gpu'``. ``'gpu'`` falls back to the CPU, and says so in
        the result, when no CUDA device is available.
    """

    name = "statevector"

    def __init__(self, dtype=np.complex128, kernels: str = "auto", fusion: int = 0, device: str = "cpu"):
        self.dtype = resolve_dtype(dtype)
        self.fusion = int(fusion)
        self.fallback_reason = None
        if device not in ("cpu", "gpu"):
            raise ValidationError("device must be 'cpu' or 'gpu'")
        if device == "gpu":
            try:
                self.kernels = get_kernels("cupy")
            except UnsupportedError as exc:
                self.fallback_reason = f"GPU requested but {exc}; ran on the CPU"
                self.kernels = get_kernels("auto")
        else:
            self.kernels = get_kernels(kernels)

    # --- contract ---------------------------------------------------------

    def supports(self, circuit, noise=None) -> Support:
        if noise is not None and not noise.is_trivial:
            return Support(False, "pure-state evolution cannot represent noise")
        if circuit.num_qubits < 1:
            return Support(False, "the circuit has no qubits")
        needed = statevector_bytes(circuit.num_qubits, self.dtype.itemsize)
        if needed > get_memory_limit():
            return Support(False, f"needs {needed} bytes, above the memory limit")
        return Support(True)

    def estimate(self, circuit, noise=None, **options) -> CostEstimate:
        from ..planner.cost import get_cost_model

        return get_cost_model().statevector(circuit)

    def run(self, circuit, noise=None, shots=None, seed=None, *, observables=None,
            initial_state=None, keep_state=True) -> Result:
        self._require_support(circuit, noise)
        n = circuit.num_qubits
        check_allocation(statevector_bytes(n, self.dtype.itemsize), f"a {n}-qubit state vector")
        shots = None if shots is None else validate_shots(shots)
        observables = normalize_observables(observables)
        seed = resolve_seed(seed)
        rng = np.random.default_rng(seed)
        if self.fusion > 1:
            from ..optimization import fuse_blocks

            circuit = fuse_blocks(circuit, self.fusion)

        start = time.perf_counter()
        state = self._initial(n, initial_state)
        terminal = circuit.terminal_measurements()
        metadata = {"kernels": self.kernels.name, "fusion": self.fusion}
        if self.fallback_reason:
            metadata["fallback"] = self.fallback_reason
        common = dict(
            backend=self.name, num_qubits=n, precision=self.dtype.name, seed=seed, shots=shots,
            memory_bytes=statevector_bytes(n, self.dtype.itemsize), metadata=metadata,
        )

        if terminal is None:
            return self._run_dynamic(circuit, state, shots, rng, observables, start, common)

        if terminal:
            metadata["state_is_before_final_measurement"] = True
        for op in circuit.operations:
            if isinstance(op, GateOp):
                apply_gate(self.kernels, state, op.gate, op.targets, op.controls)
        drift = self.kernels.norm_squared(state) - 1.0
        final = StateVector(_to_numpy(state), self.dtype, copy=False, validate=False)

        counts = probabilities = None
        qubits = [terminal[c] for c in sorted(terminal)] if terminal else list(range(n))
        clbits = sorted(terminal) if terminal else list(range(n))
        width = circuit.num_clbits if terminal else n
        if shots is not None or terminal:
            p = marginal(final.probabilities(), n, qubits)
            place = lambda i: sum(((int(i) >> j) & 1) << c for j, c in enumerate(clbits))
            if shots is not None:
                values, freq = np.unique(sample_indices(p, shots, rng), return_counts=True)
                counts = {register_string(place(v), width): int(f) for v, f in zip(values, freq)}
            if terminal and p.size <= 1 << 16:
                probabilities = {register_string(place(i), width): float(p[i]) for i in np.nonzero(p > 1e-14)[0]}
        values = {name: expectation(final, o) for name, o in observables.items()}
        return Result(
            runtime_seconds=time.perf_counter() - start, counts=counts, probabilities=probabilities,
            state=final if keep_state else None, expectations=values or None,
            sampling_error=worst_case_sampling_error(shots) if shots else 0.0,
            numerical_error=rounding_estimate(self.dtype, len(circuit), drift), **common,
        )

    # --- helpers ----------------------------------------------------------

    def _initial(self, n, initial_state):
        if initial_state is None:
            data = StateVector.zero(n, self.dtype).data
        else:
            if not isinstance(initial_state, StateVector):
                initial_state = StateVector(initial_state)
            if initial_state.num_qubits != n:
                raise ValidationError("the initial state has the wrong number of qubits")
            data = initial_state.data.astype(self.dtype, copy=True)
        return self.kernels.xp.asarray(data) if self.kernels.name == "cupy" else data

    def _run_dynamic(self, circuit, state, shots, rng, observables, start, common) -> Result:
        """Mid-circuit measurement and classical control.

        Shots that share a measurement record share one state. At a measurement the
        shots are split binomially between the outcomes, so each distinct record is
        simulated once no matter how many shots follow it.
        """
        budget = shots or 1
        counts: dict[int, int] = {}
        sums = {name: [0.0, 0.0] for name in observables}
        branches = gates = 0
        worst_drift = 0.0
        loop_limit = False
        stack = [(state, 0, (tuple(circuit.operations), 0, None), budget)]
        final_state = None
        while stack:
            psi, creg, frame, k = stack.pop()
            while True:
                ops, i, parent = frame
                if i == len(ops):
                    if parent is None:
                        break
                    frame = parent
                    continue
                op = ops[i]
                frame = (ops, i + 1, parent)
                if isinstance(op, _Loop) or isinstance(op, WhileLoop):
                    loop, remaining = (op.op, op.remaining) if isinstance(op, _Loop) else (op, op.max_iterations)
                    if loop.condition.holds(creg):
                        if remaining > 0:
                            frame = (loop.body, 0, ((_Loop(loop, remaining - 1),), 0, frame))
                        else:
                            loop_limit = True
                    continue
                if isinstance(op, IfElse):
                    frame = (op.then_body if op.condition.holds(creg) else op.else_body, 0, frame)
                    continue
                if isinstance(op, Barrier) or (op.condition is not None and not op.condition.holds(creg)):
                    continue
                if isinstance(op, GateOp):
                    apply_gate(self.kernels, psi, op.gate, op.targets, op.controls)
                    gates += 1
                    continue
                # Measure or Reset
                total = self.kernels.norm_squared(psi)
                worst_drift = max(worst_drift, abs(total - 1.0))
                p1 = min(1.0, self.kernels.probability_one(psi, op.qubit) / total)
                ones = int(rng.binomial(k, p1))
                outcomes = [(b, s) for b, s in ((0, k - ones), (1, ones)) if s > 0]
                if len(outcomes) == 2:
                    self._guard_branches(len(stack) + 2, psi)
                copies = [psi.copy(), psi] if len(outcomes) == 2 else [psi]
                continued = None
                for (bit, s), branch in zip(outcomes, copies):
                    p = p1 if bit else 1 - p1
                    self.kernels.collapse(branch, op.qubit, bit, 1.0 / np.sqrt(p * total))
                    new_creg = creg
                    if isinstance(op, Measure):
                        new_creg = (creg & ~(1 << op.clbit)) | (bit << op.clbit)
                    elif bit:
                        self.kernels.apply_x(branch, op.qubit)
                    if continued is None:
                        continued = (branch, new_creg, s)
                    else:
                        stack.append((branch, new_creg, frame, s))
                psi, creg, k = continued
            branches += 1
            counts[creg] = counts.get(creg, 0) + k
            worst_drift = max(worst_drift, abs(self.kernels.norm_squared(psi) - 1.0))
            if observables or shots is None:
                final_state = StateVector(_to_numpy(psi), self.dtype, copy=False, validate=False)
                for name, o in observables.items():
                    v = expectation(final_state, o)
                    sums[name][0] += k * v
                    sums[name][1] += k * v * v
        metadata = common["metadata"] | {"branches": branches, "sampled_outcomes": True}
        if loop_limit:
            metadata["loop_limit_reached"] = True
        width = max(circuit.num_clbits, 1)
        means = {name: s[0] / budget for name, s in sums.items()}
        errors = {
            name: float(np.sqrt(max(s[1] / budget - means[name] ** 2, 0.0) / max(budget - 1, 1)))
            for name, s in sums.items()
        } if shots else None
        if shots is None:
            metadata["classical_bits"] = register_string(next(iter(counts)), width)
        common = common | {"metadata": metadata}
        return Result(
            runtime_seconds=time.perf_counter() - start,
            counts={register_string(c, width): v for c, v in sorted(counts.items())} if shots else None,
            state=final_state if shots is None else None,
            expectations=means or None, expectation_errors=errors or None,
            sampling_error=worst_case_sampling_error(shots) if shots else 0.0,
            numerical_error=rounding_estimate(self.dtype, gates, worst_drift), **common,
        )

    def _guard_branches(self, count, psi):
        check_allocation(count * psi.nbytes, f"{count} branches of a dynamic circuit")


def _to_numpy(array) -> np.ndarray:
    return array if isinstance(array, np.ndarray) else array.get()
