"""What the planner reads from a circuit before running anything."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..backends.density_matrix import should_merge
from ..circuit import Barrier, GateOp, IfElse, Measure, Reset, WhileLoop
from ..gates import controlled_matrix


@dataclass(frozen=True)
class ChannelKind:
    """How one noise channel is executed."""

    width: int
    kraus: bool  # True if probabilities depend on the state
    probability: float  # chance of a non-identity term, for mixed-unitary channels
    density_kind: tuple  # kernel key for the density-matrix backend


@dataclass(frozen=True)
class CircuitFeatures:
    num_qubits: int
    num_gates: int
    num_multi_qubit_gates: int
    neighbour_fraction: float  # share of multi-qubit gates that act on adjacent qubits
    gates: Counter  # kernel key -> count, for one application to a state vector
    density: Counter  # kernel key -> count, for the density matrix with its noise
    merges: Counter  # gate width -> number of distinct merged superoperators to build
    channels: Counter  # ChannelKind -> count
    num_channels: int
    expected_noise_events: float
    dynamic: bool


def gate_kind(op: GateOp) -> tuple:
    """(kernel, qubits by which controls shrink the work, number of passes)."""
    name, c, k = op.gate.name, len(op.controls), len(op.targets)
    if name == "x":
        return ("cx", c - 1, 1.0) if c else ("x", 0, 1.0)
    if name == "swap":
        return ("swap", c, 1.0)
    if op.gate.is_diagonal:
        passes = float(np.count_nonzero(op.gate.diagonal != 1))
        fixed = k + c
        return (f"scale{min(fixed, 3)}", max(fixed - 3, 0), passes)
    if k == 1:
        return ("cmat1", c - 1, 1.0) if c else ("mat1", 0, 1.0)
    return (f"mat{min(k, 4)}", c, 2.0 ** max(k - 4, 0))


def _channel_kind(channel) -> ChannelKind:
    superop = channel.superoperator()
    k = 2 * channel.num_qubits
    diagonal = np.count_nonzero(superop - np.diag(np.diag(superop))) == 0
    if diagonal:
        kind = (f"scale{min(k, 3)}", max(k - 3, 0), float(np.count_nonzero(np.diag(superop) != 1)))
    else:
        kind = (f"mat{min(k, 4)}", 0, 2.0 ** max(k - 4, 0))
    mixed = channel.mixed_unitary
    if mixed is None:
        return ChannelKind(channel.num_qubits, True, 1.0, kind)
    probabilities, _, identity = mixed
    p = float(np.sum(np.asarray(probabilities)[~np.asarray(identity, dtype=bool)]))
    return ChannelKind(channel.num_qubits, False, p, kind)


def _walk(operations):
    """Every operation, with both branches of conditionals and one pass of each loop."""
    for op in operations:
        yield op
        if isinstance(op, IfElse):
            yield from _walk(op.then_body)
            yield from _walk(op.else_body)
        elif isinstance(op, WhileLoop):
            yield from _walk(op.body)


def extract(circuit, noise=None) -> CircuitFeatures:
    gates, density, channels, kinds, by_gate = Counter(), Counter(), Counter(), {}, {}
    merged: set = set()
    multi = adjacent = total = 0
    events = 0.0
    for op in _walk(circuit.operations):
        if not isinstance(op, GateOp) or op.gate.name == "id" and noise is None:
            continue
        total += 1
        found = noise.channels_for(op) if noise is not None else []
        if op.gate.name != "id":
            key = (id(op.gate), len(op.controls))
            if key not in by_gate:
                by_gate[key] = gate_kind(op)
            gates[by_gate[key]] += 1
        if len(op.qubits) > 1:
            multi += 1
            adjacent += max(op.qubits) - min(op.qubits) == len(op.qubits) - 1
        merge = should_merge(op, found, circuit.num_qubits)
        if merge:
            density[(f"mat{2 * len(op.qubits)}", 0, 1.0)] += 1
            merged.add((op.gate, len(op.controls), len(op.qubits)))
        elif op.gate.name != "id":
            density[by_gate[key]] += 2
        for channel, _ in found:
            if id(channel) not in kinds:
                kinds[id(channel)] = _channel_kind(channel)
            channels[kinds[id(channel)]] += 1
            if not merge:
                density[kinds[id(channel)].density_kind] += 1
    for kind, count in channels.items():
        events += count * kind.probability
    return CircuitFeatures(
        circuit.num_qubits, total, multi, adjacent / multi if multi else 1.0,
        gates, density, Counter(width for _, _, width in merged), channels, sum(channels.values()), events, circuit.terminal_measurements() is None,
    )


_RANKS: dict = {}


def schmidt_ranks(op: GateOp) -> list[int]:
    """Operator Schmidt rank of a gate across each cut between its sorted qubits."""
    order = sorted(range(len(op.qubits)), key=lambda j: op.qubits[j])
    key = (op.gate, len(op.controls), tuple(order))
    if key not in _RANKS:
        k = len(op.qubits)
        m = controlled_matrix(op.gate.matrix, len(op.controls)).reshape((2,) * (2 * k))
        # Axis k-1-j is the row bit of qubit slot j, and axis 2k-1-j its column bit.
        ranks = []
        for cut in range(1, k):
            low, high = order[:cut], order[cut:]
            axes = [k - 1 - j for j in low] + [2 * k - 1 - j for j in low]
            axes += [k - 1 - j for j in high] + [2 * k - 1 - j for j in high]
            s = np.linalg.svd(np.transpose(m, axes).reshape(4**cut, -1), compute_uv=False)
            ranks.append(int(np.count_nonzero(s > 1e-10 * s[0])))
        if len(_RANKS) > 4096:
            _RANKS.clear()
        _RANKS[key] = ranks
    return _RANKS[key]


def mps_work(circuit, noise=None, max_bond=None, assume: str = "structure"):
    """Steps an MPS run would take, with an a-priori bound on every bond dimension.

    Returns ``(work, peak bond, memory in bytes)``, where ``work`` lists
    ``(kind, left, right)`` as :class:`MatrixProductState` logs them. A gate multiplies
    the Schmidt rank across a cut by at most its operator Schmidt rank, and a cut never
    exceeds the dimension of its smaller side.
    """
    n = circuit.num_qubits
    limit = math.log2(max_bond) if max_bond else math.inf
    cap = [min(j + 1, n - 1 - j, limit) for j in range(n - 1)]
    if assume == "product":
        cap = [0.0] * (n - 1)
    bonds = list(cap) if assume == "volume" else [0.0] * (n - 1)
    peak = list(bonds)
    at = lambda j: 2.0 ** bonds[j] if 0 <= j < n - 1 else 1.0
    exponent = lambda j: bonds[j] if 0 <= j < n - 1 else 0.0
    work: list = []
    centre = 0

    def move(site):
        nonlocal centre
        while centre != site:
            work.append(("move", at(centre - 1), at(centre)))
            centre += 1 if centre < site else -1

    def block(first, k, inner):
        """A k-site update; ``inner`` gives the new exponents of its k - 1 cuts."""
        nonlocal centre
        move(min(max(centre, first), first + k - 1))
        work.append((f"block{k}", at(first - 1), at(first + k - 1)))
        for j, e in enumerate(inner):
            bonds[first + j] = min(e, cap[first + j])
            peak[first + j] = max(peak[first + j], bonds[first + j])
        centre = first + k - 1

    for op in circuit.operations:
        if isinstance(op, GateOp) and op.gate.name != "id":
            sites = sorted(op.qubits)
            k = len(sites)
            if k == 1:
                work.append(("local", at(sites[0] - 1), at(sites[0])))
            else:
                ranks = schmidt_ranks(op)
                first = sites[0]
                # Bonds after the gate, once every qubit is back in its place.
                final = dict((j, exponent(j)) for j in range(first, sites[-1]))
                for i, r in enumerate(ranks):
                    for j in range(sites[i], sites[i + 1]):
                        final[j] = min(final[j] + math.log2(r), cap[j])
                swaps = [s for j in range(1, k) for s in range(sites[j] - 1, first + j - 1, -1)]
                through = lambda s: min(exponent(s - 1), exponent(s + 1)) + 1  # any two-site update
                for s in swaps:
                    block(s, 2, [through(s)])
                block(first, k, [min(final[first + j] + (2 if swaps else 0), cap[first + j]) for j in range(k - 1)])
                for s in reversed(swaps):
                    block(s, 2, [min(through(s), final[s] + 2)])
                for j, e in final.items():
                    bonds[j] = e
        if isinstance(op, (Measure, Reset)):
            if circuit.terminal_measurements() is None:
                move(op.qubit)
                work.append(("kraus", at(op.qubit - 1), at(op.qubit)))
        elif isinstance(op, GateOp) and noise is not None:
            for channel, qubits in noise.channels_for(op):
                if channel.mixed_unitary is None:
                    move(qubits[0])
                    work.append(("kraus", at(qubits[0] - 1), at(qubits[0])))
                else:
                    work.append(("local", at(qubits[0] - 1), at(qubits[0])))
        elif isinstance(op, Barrier):
            continue
    memory = sum(32 * 2.0 ** ((peak[j - 1] if j else 0) + (peak[j] if j < n - 1 else 0)) for j in range(n))
    return work, 2.0 ** max(peak, default=0.0), memory
