"""Small general tensor contractions with a greedy ordering.

A circuit becomes a network with one tensor per gate. Summing over all internal
indices gives an amplitude or an expectation value. The cost depends on the
contraction order, not directly on the number of qubits, so shallow circuits with
many qubits can be cheap. Finding the best order is hard; this module uses a simple
greedy rule and is meant for small networks.
"""

from __future__ import annotations

import time

import numpy as np

from ..circuit import GateOp
from ..errors import ValidationError
from ..memory import check_allocation, statevector_bytes
from ..measurement import sample_indices, validate_shots, worst_case_sampling_error
from ..observables import PauliString, expectation
from ..observables.pauli import _PAULI
from ..state import StateVector, index_of
from .base import (
    Backend, CostEstimate, Result, Support, normalize_observables, register_string,
    resolve_seed, rounding_estimate,
)


class TensorNetwork:
    """Tensors with named indices. An index shared by two tensors is summed over."""

    def __init__(self):
        self.arrays: list[np.ndarray] = []
        self.indices: list[tuple[int, ...]] = []
        self.sizes: dict[int, int] = {}
        self._next = 0

    def new_index(self, size: int = 2) -> int:
        self.sizes[self._next] = size
        self._next += 1
        return self._next - 1

    def add(self, array, indices) -> None:
        array = np.asarray(array, dtype=np.complex128)
        if array.ndim != len(indices):
            raise ValidationError("one index per tensor axis is required")
        self.arrays.append(array)
        self.indices.append(tuple(indices))

    @classmethod
    def from_circuit(cls, circuit) -> tuple["TensorNetwork", list[int]]:
        """Network of ``circuit|0...0>`` and the open output index of each qubit."""
        network = cls()
        wires = []
        for _ in range(circuit.num_qubits):
            i = network.new_index()
            network.add([1, 0], (i,))
            wires.append(i)
        network._add_gates(circuit, wires)
        return network, wires

    def _add_gates(self, circuit, wires, adjoint=False) -> None:
        operations = [op for op in circuit.operations if isinstance(op, GateOp)]
        for op in reversed(operations) if adjoint else operations:
            matrix = op.matrix()
            if adjoint:
                matrix = matrix.conj().T
            k = len(op.qubits)
            outputs = [self.new_index() for _ in range(k)]
            inputs = [wires[q] for q in op.qubits]
            # Matrix bits run from most to least significant along the reshaped axes.
            self.add(matrix.reshape((2,) * (2 * k)), tuple(reversed(outputs)) + tuple(reversed(inputs)))
            for q, i in zip(op.qubits, outputs):
                wires[q] = i

    def greedy_path(self, output) -> tuple[list[tuple[int, int]], dict]:
        """Pairwise order that always takes the step adding the least memory.

        Returns the path in single-assignment form (tensor ids, the result gets the
        next id) and its cost: scalar multiplications and largest intermediate size.
        """
        output = set(output)
        live = {t: frozenset(ix) for t, ix in enumerate(self.indices)}
        owners: dict[int, set[int]] = {}
        for t, ix in live.items():
            for i in ix:
                owners.setdefault(i, set()).add(t)
        size = lambda ix: float(np.prod([self.sizes[i] for i in ix])) if ix else 1.0

        def combine(a, b):
            shared = live[a] & live[b]
            gone = {i for i in shared if i not in output and owners[i] <= {a, b}}
            return (live[a] | live[b]) - gone

        path, flops, largest, next_id = [], 0.0, max(size(ix) for ix in live.values()), len(live)
        while len(live) > 1:
            best = None
            seen = set()
            for i, ts in owners.items():
                ts = sorted(ts)
                for x in range(len(ts)):
                    for y in range(x + 1, len(ts)):
                        pair = (ts[x], ts[y])
                        if pair in seen:
                            continue
                        seen.add(pair)
                        result = combine(*pair)
                        score = (size(result) - size(live[pair[0]]) - size(live[pair[1]]), pair)
                        if best is None or score < best[0]:
                            best = (score, pair, result)
            if best is None:  # only disconnected pieces are left
                a, b = sorted(live, key=lambda t: (size(live[t]), t))[:2]
                best = (None, (a, b), combine(a, b))
            _, (a, b), result = best
            flops += size(live[a] | live[b])
            largest = max(largest, size(result))
            for t in (a, b):
                for i in live.pop(t):
                    owners[i].discard(t)
                    if not owners[i]:
                        del owners[i]
            live[next_id] = result
            for i in result:
                owners.setdefault(i, set()).add(next_id)
            path.append((a, b))
            next_id += 1
        return path, {"flops": flops, "largest_intermediate": largest}

    def contract(self, output=(), path=None) -> np.ndarray:
        """Contract everything, leaving the ``output`` indices as axes in that order."""
        output = tuple(output)
        if path is None:
            path, cost = self.greedy_path(output)
            check_allocation(int(16 * cost["largest_intermediate"]), "the largest tensor of this contraction")
        tensors = {t: (a, ix) for t, (a, ix) in enumerate(zip(self.arrays, self.indices))}
        next_id = len(tensors)
        for a, b in path:
            x, ix = tensors.pop(a)
            y, iy = tensors.pop(b)
            still_needed = set(output).union(*(i for _, i in tensors.values()))
            shared = [i for i in ix if i in iy]
            batch = [i for i in shared if i in still_needed]
            if batch:  # an index used by more than two tensors
                labels = {i: n for n, i in enumerate(dict.fromkeys(ix + iy))}
                out = tuple(i for i in labels if i in still_needed or (i in ix) != (i in iy))
                z = np.einsum(x, [labels[i] for i in ix], y, [labels[i] for i in iy], [labels[i] for i in out])
            else:
                z = np.tensordot(x, y, axes=([ix.index(i) for i in shared], [iy.index(i) for i in shared]))
                out = tuple(i for i in ix if i not in shared) + tuple(i for i in iy if i not in shared)
            tensors[next_id] = (z, out)
            next_id += 1
        (array, ix), = tensors.values()
        return np.transpose(array, [ix.index(i) for i in output]) if output else array.reshape(())


def amplitude(circuit, label) -> complex:
    """<label| circuit |0...0> by contracting a closed network."""
    network, wires = TensorNetwork.from_circuit(circuit)
    index = index_of(label, circuit.num_qubits)
    for q, w in enumerate(wires):
        network.add([1 - ((index >> q) & 1), (index >> q) & 1], (w,))
    return complex(network.contract())


def pauli_expectation(circuit, pauli) -> float:
    """<0|C^dagger P C|0>, keeping only gates inside the backward light cone of P."""
    pauli = PauliString(pauli) if isinstance(pauli, str) else pauli
    if pauli.num_qubits != circuit.num_qubits:
        raise ValidationError("observable and circuit have different numbers of qubits")
    cone, _ = light_cone(circuit, pauli.support)
    network, wires = TensorNetwork.from_circuit(cone)
    for q in pauli.support:
        out = network.new_index()
        network.add(_PAULI[pauli.letter(q)], (out, wires[q]))
        wires[q] = out
    network._add_gates(cone, wires, adjoint=True)
    for w in wires:
        network.add([1, 0], (w,))
    return float(network.contract().real)


def light_cone(circuit, qubits):
    """Gates that can influence ``qubits``, as a circuit on the same register.

    Returns ``(circuit, active qubits)``. Everything outside the cone cancels in an
    expectation value, and trace-preserving noise after a dropped gate cancels too.
    """
    if not circuit.is_unitary and circuit.terminal_measurements() is None:
        raise ValidationError("light cones are computed for circuits without classical control")
    active = set(qubits)
    kept = []
    for op in reversed(circuit.operations):
        if isinstance(op, GateOp) and active & set(op.qubits):
            active |= set(op.qubits)
            kept.append(op)
    cone = circuit.empty_like(f"{circuit.name}_cone")
    cone.operations = kept[::-1]
    return cone, sorted(active)


class TensorNetworkBackend(Backend):
    """Contracts the whole circuit at once. Exact, noiseless, for small circuits.

    For single amplitudes or Pauli expectation values of wide, shallow circuits, call
    :func:`amplitude` or :func:`pauli_expectation`, which never build the full state.
    """

    name = "tensor_network"

    def supports(self, circuit, noise=None) -> Support:
        if noise is not None and not noise.is_trivial:
            return Support(False, "noise is not implemented for general contractions")
        if circuit.num_qubits < 1:
            return Support(False, "the circuit has no qubits")
        if circuit.terminal_measurements() is None:
            return Support(False, "mid-circuit measurement and classical control are not supported")
        if circuit.num_qubits > 20:
            return Support(False, "the full output state is limited to 20 qubits here")
        return Support(True)

    def estimate(self, circuit, noise=None, **options) -> CostEstimate:
        network, wires = TensorNetwork.from_circuit(circuit)
        _, cost = network.greedy_path(wires)
        # Roughly 1e8 complex multiply-adds per second through BLAS, plus call overhead.
        return CostEstimate(self.name, 8e-9 * cost["flops"] + 2e-5 * len(network.arrays),
                            int(16 * cost["largest_intermediate"]),
                            complexity=f"{cost['flops']:.3g} multiplications with a greedy order", details=cost)

    def run(self, circuit, noise=None, shots=None, seed=None, *, observables=None) -> Result:
        self._require_support(circuit, noise)
        n = circuit.num_qubits
        shots = None if shots is None else validate_shots(shots)
        observables = normalize_observables(observables)
        seed = resolve_seed(seed)
        check_allocation(statevector_bytes(n), f"a {n}-qubit state vector")
        start = time.perf_counter()
        network, wires = TensorNetwork.from_circuit(circuit)
        path, cost = network.greedy_path(wires)
        memory = check_allocation(int(16 * cost["largest_intermediate"]), "the largest tensor of this contraction")
        data = network.contract(tuple(reversed(wires)), path).reshape(-1)
        state = StateVector(data, validate=False)
        counts = None
        if shots is not None:
            terminal = circuit.terminal_measurements() or {q: q for q in range(n)}
            width = circuit.num_clbits if circuit.has_measurements else n
            counts = {}
            for i in sample_indices(state.probabilities(), shots, np.random.default_rng(seed)):
                key = register_string(sum(((int(i) >> q) & 1) << c for c, q in terminal.items()), width)
                counts[key] = counts.get(key, 0) + 1
        return Result(
            backend=self.name, num_qubits=n, precision="complex128", seed=seed, shots=shots,
            runtime_seconds=time.perf_counter() - start, memory_bytes=memory, state=state, counts=counts,
            expectations={k: expectation(state, o) for k, o in observables.items()} or None,
            sampling_error=worst_case_sampling_error(shots) if shots else 0.0,
            numerical_error=rounding_estimate(np.complex128, len(circuit), state.norm() - 1), metadata=cost,
        )

