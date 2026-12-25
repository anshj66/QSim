"""Rewrites that shorten a circuit while keeping its unitary up to a global phase.

Only plain gates are touched. Measurements, resets, barriers and classically
controlled operations stay where they are, and nothing moves across them on shared
qubits. No pass ever increases the number of gates.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..circuit import GateOp
from ..gates import Gate, controlled_matrix

ANGLE_TOLERANCE = 1e-12
#: How many earlier operations a gate may be compared with. Bounds the run time.
LOOKBACK = 200

_PHASE = {"z": math.pi, "s": math.pi / 2, "sdg": -math.pi / 2, "t": math.pi / 4, "tdg": -math.pi / 4}
_NAMED_PHASE = {4: "z", 2: "s", 6: "sdg", 1: "t", 7: "tdg"}  # multiples of pi/4
_ROTATIONS = {"rx", "ry", "rz", "rxx", "ryy", "rzz"}
_SYMMETRIC = {"swap", "iswap", "iswapdg", "rxx", "ryy", "rzz"}


def is_plain(op) -> bool:
    """A gate with no classical condition."""
    return isinstance(op, GateOp) and op.condition is None


def _phase_angle(gate: Gate) -> float | None:
    if gate.name == "p":
        return gate.params[0]
    return _PHASE.get(gate.name)


def _phase_gate(angle: float) -> Gate | None:
    """diag(1, e^(i angle)) under its shortest name, or ``None`` for the identity."""
    angle = math.remainder(angle, 2 * math.pi)
    if abs(angle) < ANGLE_TOLERANCE:
        return None
    steps = angle / (math.pi / 4)
    if abs(steps - round(steps)) < ANGLE_TOLERANCE and round(steps) % 8 in _NAMED_PHASE:
        return Gate(_NAMED_PHASE[round(steps) % 8])
    return Gate("p", (angle,))


def canonical(op: GateOp) -> GateOp:
    """One representative for gates that are the same up to qubit order, such as cz."""
    controls, targets = tuple(sorted(op.controls)), op.targets
    if _phase_angle(op.gate) is not None and controls:
        qubits = sorted(op.qubits)
        controls, targets = tuple(qubits[:-1]), (qubits[-1],)
    elif op.gate.name in _SYMMETRIC:
        targets = tuple(sorted(targets))
    if controls == op.controls and targets == op.targets:
        return op
    return GateOp(op.gate, targets, controls)


def _is_identity(op: GateOp) -> bool:
    g = op.gate
    if g.name == "id":
        return True
    if _phase_angle(g) is not None:
        return _phase_gate(_phase_angle(g)) is None
    if g.name in _ROTATIONS:
        # A 2 pi rotation is -1: a global phase alone, but physical under a control.
        period = 4 * math.pi if op.controls else 2 * math.pi
        return abs(math.remainder(g.params[0], period)) < ANGLE_TOLERANCE
    m = g.matrix
    phase = 1.0 if op.controls else m[0, 0]
    return bool(np.max(np.abs(m - phase * np.eye(len(m)))) < 1e-12)


def _combine(first: GateOp, second: GateOp):
    """Product of two gates on identical qubits: a gate, ``None`` for identity, or ``False``."""
    if first.targets != second.targets or first.controls != second.controls:
        return False
    a, b = _phase_angle(first.gate), _phase_angle(second.gate)
    if a is not None and b is not None:
        gate = _phase_gate(a + b)
        return None if gate is None else GateOp(gate, first.targets, first.controls)
    if first.gate.name == second.gate.name and first.gate.name in _ROTATIONS:
        merged = GateOp(Gate(first.gate.name, (first.gate.params[0] + second.gate.params[0],)),
                        first.targets, first.controls)
        return None if _is_identity(merged) else merged
    product = second.gate.matrix @ first.gate.matrix
    phase = 1.0 if first.controls else product[0, 0]
    if np.max(np.abs(product - phase * np.eye(len(product)))) < 1e-12:
        return None
    return False


def _embed(op: GateOp, qubits) -> np.ndarray:
    """Matrix of ``op`` on the ordered set ``qubits``."""
    small = controlled_matrix(op.gate.matrix, len(op.controls))
    where = [qubits.index(q) for q in op.qubits]
    k, dim = len(where), 1 << len(qubits)
    x = np.arange(dim)
    local = sum(((x >> w) & 1) << j for j, w in enumerate(where))
    rest = x & ~sum(1 << w for w in where)
    out = np.zeros((dim, dim), dtype=np.complex128)
    for r in range(1 << k):
        row = rest | sum(((r >> j) & 1) << w for j, w in enumerate(where))
        out[row, x] += small[r, local]
    return out


@lru_cache(maxsize=4096)
def _commute_cached(a_gate, a_targets, a_controls, b_gate, b_targets, b_controls) -> bool:
    a, b = GateOp(a_gate, a_targets, a_controls), GateOp(b_gate, b_targets, b_controls)
    qubits = sorted(set(a.qubits) | set(b.qubits))
    if len(qubits) > 6:
        return False
    ma, mb = _embed(a, qubits), _embed(b, qubits)
    return bool(np.max(np.abs(ma @ mb - mb @ ma)) < 1e-12)


def commutes(a: GateOp, b: GateOp) -> bool:
    """Whether two gates commute, decided by multiplying their matrices."""
    shared = set(a.qubits) & set(b.qubits)
    if not shared or (a.gate.is_diagonal and b.gate.is_diagonal):
        return True
    # Relabel the qubits so that the cache is shared between positions.
    order = {q: i for i, q in enumerate(sorted(set(a.qubits) | set(b.qubits)))}
    relabel = lambda qs: tuple(order[q] for q in qs)
    return _commute_cached(a.gate, relabel(a.targets), relabel(a.controls),
                           b.gate, relabel(b.targets), relabel(b.controls))


def _with(circuit, operations):
    out = circuit.empty_like(circuit.name)
    out.operations = [op for op in operations if op is not None]
    return out


def remove_identities(circuit):
    """Drop gates that act as the identity."""
    return _with(circuit, [op for op in circuit.operations if not (is_plain(op) and _is_identity(op))])


def cancel_and_merge(circuit):
    """Cancel inverse pairs and merge rotations, looking past gates that commute."""
    out: list = []
    for op in circuit.operations:
        if not is_plain(op):
            out.append(op)
            continue
        op = canonical(op)
        if _is_identity(op):
            continue
        qubits, placed = set(op.qubits), False
        for i in range(len(out) - 1, max(-1, len(out) - 1 - LOOKBACK), -1):
            previous = out[i]
            if previous is None or not qubits & set(previous.qubits):
                continue
            if not is_plain(previous):
                break
            combined = _combine(previous, op)
            if combined is not False:
                out[i] = combined
                placed = True
                break
            if not commutes(previous, op):
                break
        if not placed:
            out.append(op)
    return _with(circuit, out)


def simplify_conjugations(circuit):
    """H(t) CX(c,t) H(t) -> CZ(c,t) and H(t) CZ(c,t) H(t) -> CX(c,t), saving two gates."""
    ops = list(circuit.operations)

    def neighbour(i, q, step):
        j = i + step
        while 0 <= j < len(ops):
            if ops[j] is not None and q in ops[j].qubits:
                return j
            j += step
        return None

    is_h = lambda j, q: (j is not None and is_plain(ops[j]) and ops[j].gate.name == "h"
                         and ops[j].targets == (q,) and not ops[j].controls)
    for i, op in enumerate(ops):
        if op is None or not is_plain(op) or not op.controls or op.gate.name not in ("x", "z"):
            continue
        # A controlled Z may take any of its qubits as the target.
        for t in op.targets if op.gate.name == "x" else op.qubits:
            before, after = neighbour(i, t, -1), neighbour(i, t, 1)
            if is_h(before, t) and is_h(after, t):
                controls = tuple(q for q in op.qubits if q != t)
                ops[i] = GateOp(Gate("z" if op.gate.name == "x" else "x"), (t,), controls)
                ops[before] = ops[after] = None
                break
    return _with(circuit, ops)


def euler_angles(matrix: np.ndarray) -> tuple[float, float, float]:
    """(theta, phi, lambda) with ``matrix`` = phase * U(theta, phi, lambda)."""
    a, b, c, d = matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1]
    theta = 2 * math.atan2(abs(c), abs(a))
    if abs(c) < 1e-14:
        return 0.0, 0.0, float(np.angle(d) - np.angle(a))
    if abs(a) < 1e-14:
        return math.pi, 0.0, float(np.angle(-b) - np.angle(c))
    return theta, float(np.angle(c) - np.angle(a)), float(np.angle(-b) - np.angle(a))


def merge_single_qubit_runs(circuit):
    """Replace each run of two or more single-qubit gates by one gate."""
    out: list = []
    runs: dict[int, list[int]] = {}  # qubit -> positions of its open run in ``out``

    def close(q):
        run = runs.pop(q, [])
        if len(run) < 2:
            return
        m = np.eye(2, dtype=np.complex128)
        for i in run:
            m = out[i].gate.matrix @ m
        for i in run[:-1]:
            out[i] = None
        if abs(m[0, 1]) < 1e-14 and abs(m[1, 0]) < 1e-14:
            gate = _phase_gate(float(np.angle(m[1, 1]) - np.angle(m[0, 0])))
        else:
            gate = Gate("u", euler_angles(m))
        out[run[-1]] = None if gate is None else GateOp(gate, (q,))

    for op in circuit.operations:
        if is_plain(op) and len(op.qubits) == 1:
            runs.setdefault(op.qubits[0], []).append(len(out))
        else:
            for q in op.qubits:
                close(q)
        out.append(op)
    for q in list(runs):
        close(q)
    return _with(circuit, out)


def optimize(circuit, level: int = 2, max_rounds: int = 20):
    """Apply the passes until nothing changes.

    level 0 : return a copy.
    level 1 : identity removal, cancellation and rotation merging.
    level 2 : also Hadamard conjugations.
    level 3 : also merge runs of single-qubit gates into ``u`` gates. This hides the named
        gates that later passes recognize, so it runs once, at the end.
    """
    if level not in (0, 1, 2, 3):
        raise ValueError("level must be 0, 1, 2 or 3")
    current = circuit.copy()
    if level == 0:
        return current
    for _ in range(max_rounds):
        before = len(current.operations)
        current = cancel_and_merge(remove_identities(current))
        if level >= 2:
            current = simplify_conjugations(current)
        if len(current.operations) == before:
            break
    if level == 3:
        current = remove_identities(merge_single_qubit_runs(current))
    return current
