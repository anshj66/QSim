"""SABRE-style qubit routing: insert SWAPs so that every gate acts on connected qubits.

The heuristic follows Li, Ding and Xie (ASPLOS 2019). Gates whose qubits are adjacent
run at once. Otherwise the SWAP that most reduces the distance of the blocked gates is
inserted, with a smaller weight on upcoming gates and a decay that spreads SWAPs over
different qubits. Routing the reversed circuit first yields a good initial placement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..circuit import Barrier, Circuit, GateOp
from ..circuit.operations import remap
from ..errors import UnsupportedError, ValidationError
from ..gates import Gate
from .coupling import CouplingMap

_EXTENDED_SIZE = 20
_EXTENDED_WEIGHT = 0.5
_DECAY = 0.001
_DECAY_RESET = 5


@dataclass(frozen=True)
class RoutedCircuit:
    """``initial_layout[q]`` and ``final_layout[q]`` are physical positions of logical qubit q."""

    circuit: Circuit
    initial_layout: tuple[int, ...]
    final_layout: tuple[int, ...]
    swaps_added: int


def decompose_wide_gates(circuit: Circuit) -> Circuit:
    """Rewrite ccx, ccz and cswap with one- and two-qubit gates.

    Needed only before routing. This is the one step that adds gates.
    """
    out = circuit.empty_like(circuit.name)
    for op in circuit.operations:
        if not isinstance(op, GateOp) or len(op.qubits) <= 2:
            out.operations.append(op)
            continue
        kind = (len(op.controls), op.gate.name)
        piece = Circuit(circuit.num_qubits)
        if kind == (2, "x"):
            _toffoli(piece, *op.qubits)
        elif kind == (2, "z"):
            t = op.targets[0]
            piece.h(t)
            _toffoli(piece, *op.qubits)
            piece.h(t)
        elif kind == (1, "swap"):
            c, (a, b) = op.controls[0], op.targets
            piece.cx(b, a)
            _toffoli(piece, c, a, b)
            piece.cx(b, a)
        else:
            raise UnsupportedError(f"cannot route '{op.name}' on {len(op.qubits)} qubits; decompose it first")
        for p in piece.operations:
            out.operations.append(GateOp(p.gate, p.targets, p.controls, condition=op.condition))
    return out


def _toffoli(c: Circuit, a: int, b: int, t: int) -> None:
    c.h(t).cx(b, t).tdg(t).cx(a, t).t(t).cx(b, t).tdg(t).cx(a, t).t(b).t(t).h(t)
    c.cx(a, b).t(a).tdg(b).cx(a, b)


class _Dependencies:
    """Which operations must finish before each operation may start."""

    def __init__(self, operations):
        self.ops = operations
        self.successors = [[] for _ in operations]
        self.blockers = [0] * len(operations)
        last: dict = {}
        for i, op in enumerate(operations):
            wires = [("q", q) for q in op.qubits] + [("c", b) for b in {*op.clbits_read, *op.clbits_written}]
            for j in {last[w] for w in wires if w in last}:
                self.successors[j].append(i)
                self.blockers[i] += 1
            for w in wires:
                last[w] = i


def _pair(op):
    return op.qubits if isinstance(op, GateOp) and len(op.qubits) == 2 else None


def _route_once(operations, coupling, layout, rng, emit=None):
    """Route one pass. ``layout[logical]`` is updated in place. Returns the SWAP count."""
    deps = _Dependencies(operations)
    blockers = list(deps.blockers)
    front = [i for i, b in enumerate(blockers) if b == 0]
    decay = np.ones(coupling.num_qubits)
    swaps = stalled = 0
    distance = coupling.distance
    patience = 10 * coupling.num_qubits + 20

    def apply_swap(a, b):
        nonlocal swaps
        where = {p: l for l, p in enumerate(layout)}
        layout[where[a]], layout[where[b]] = b, a
        swaps += 1
        if emit:
            emit(GateOp(Gate("swap"), (a, b)))

    while front:
        runnable = [i for i in front if (pair := _pair(operations[i])) is None
                    or distance[layout[pair[0]], layout[pair[1]]] == 1]
        if runnable:
            for i in runnable:
                front.remove(i)
                if emit:
                    emit(remap(operations[i], layout, range(1 << 20)))
                for j in deps.successors[i]:
                    blockers[j] -= 1
                    if blockers[j] == 0:
                        front.append(j)
            decay[:] = 1
            stalled = 0
            continue
        blocked = [_pair(operations[i]) for i in front]
        if stalled > patience:  # guarantee progress: walk the first gate together
            a, b = blocked[0]
            path = coupling.shortest_path(layout[a], layout[b])
            for u, v in zip(path[:-2], path[1:-1]):
                apply_swap(u, v)
            stalled = 0
            continue
        upcoming, queue, seen = [], list(front), set(front)
        while queue and len(upcoming) < _EXTENDED_SIZE:
            for j in deps.successors[queue.pop(0)]:
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
                    if _pair(operations[j]):
                        upcoming.append(_pair(operations[j]))
        active = {layout[q] for pair in blocked for q in pair}
        candidates = sorted({tuple(sorted((p, v))) for p in active for v in coupling.neighbours[p]})
        best_score, best = math.inf, []
        for a, b in candidates:
            move = {a: b, b: a}
            position = lambda q: move.get(layout[q], layout[q])
            score = sum(distance[position(x), position(y)] for x, y in blocked) / len(blocked)
            if upcoming:
                score += _EXTENDED_WEIGHT * sum(distance[position(x), position(y)] for x, y in upcoming) / len(upcoming)
            score *= max(decay[a], decay[b])
            if score < best_score - 1e-12:
                best_score, best = score, [(a, b)]
            elif score < best_score + 1e-12:
                best.append((a, b))
        a, b = best[int(rng.integers(len(best)))]
        apply_swap(a, b)
        decay[[a, b]] += _DECAY
        stalled += 1
        if stalled % _DECAY_RESET == 0:
            decay[:] = 1
    return swaps


def route(circuit: Circuit, coupling: CouplingMap, initial_layout=None, seed: int = 0, trials: int = 5) -> RoutedCircuit:
    """Map a circuit onto a device and return the best of several seeded attempts.

    The result acts on the device's physical qubits. Classical bits are unchanged.
    """
    n, size = circuit.num_qubits, coupling.num_qubits
    if n > size:
        raise ValidationError(f"the circuit needs {n} qubits but the device has {size}")
    operations = [op for op in decompose_wide_gates(circuit).operations]
    if any(len(op.qubits) > 2 and not isinstance(op, Barrier) for op in operations):
        raise UnsupportedError("control-flow bodies that span more than two qubits cannot be routed")
    for op in operations:
        if hasattr(op, "then_body") or hasattr(op, "body"):
            raise UnsupportedError("structured control flow cannot be routed; use conditioned gates")
    if initial_layout is not None:
        fixed = [int(p) for p in initial_layout]
        if len(fixed) != n or len(set(fixed)) != n or any(not 0 <= p < size for p in fixed):
            raise ValidationError("the initial layout must assign distinct physical qubits")
        fixed += [p for p in range(size) if p not in fixed]
    rng = np.random.default_rng(seed)
    best = None
    for trial in range(1 if initial_layout is not None else max(1, trials)):
        if initial_layout is not None:
            layout = list(fixed)
        else:
            layout = list(range(size)) if trial == 0 else [int(p) for p in rng.permutation(size)]
            for _ in range(2):  # forward and backward passes refine the placement
                _route_once(operations, coupling, layout, rng)
                _route_once(operations[::-1], coupling, layout, rng)
        start = tuple(layout)
        emitted: list = []
        swaps = _route_once(operations, coupling, layout, rng, emitted.append)
        if best is None or swaps < best[0]:
            best = (swaps, emitted, start, tuple(layout))
    swaps, emitted, start, final = best
    out = Circuit(size, name=f"{circuit.name}_routed")
    out.num_clbits = circuit.num_clbits
    out.registers |= {k: r for k, r in circuit.registers.items() if r.kind == "classical"}
    out.operations = emitted
    return RoutedCircuit(out, start, final, swaps)


def respects(circuit: Circuit, coupling: CouplingMap) -> bool:
    """Whether every multi-qubit gate acts on a connected pair."""
    return all(
        len(op.qubits) <= 1 or isinstance(op, Barrier)
        or (len(op.qubits) == 2 and coupling.connected(*op.qubits))
        for op in circuit.operations
    )


def swaps_to_cx(circuit: Circuit) -> Circuit:
    """Replace every SWAP by three CX gates, for devices without a native SWAP."""
    out = circuit.empty_like(circuit.name)
    for op in circuit.operations:
        if isinstance(op, GateOp) and op.gate.name == "swap" and not op.controls:
            a, b = op.targets
            for c, t in ((a, b), (b, a), (a, b)):
                out.operations.append(GateOp(Gate("x"), (t,), (c,), condition=op.condition))
        else:
            out.operations.append(op)
    return out
