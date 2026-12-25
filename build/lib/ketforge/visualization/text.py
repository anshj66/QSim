"""Plain-text circuit diagrams."""

from __future__ import annotations

from ..circuit.operations import Barrier, GateOp, IfElse, Measure, Reset, WhileLoop


def _label(op) -> str:
    if isinstance(op, GateOp):
        name = op.gate.label or {"unitary": "U"}.get(op.gate.name, op.gate.name.upper())
        if op.gate.params:
            name += "(" + ",".join(f"{p:.3g}" for p in op.gate.params) + ")"
        return name
    if isinstance(op, Measure):
        return f"M{op.clbit}"
    if isinstance(op, Reset):
        return "|0>"
    if isinstance(op, IfElse):
        return "IF"
    if isinstance(op, WhileLoop):
        return "WHILE"
    return "?"


def draw(circuit, max_width: int = 110) -> str:
    """One row per qubit, time running to the right. ``*`` marks a control."""
    n = circuit.num_qubits
    if n == 0:
        return "(no qubits)"
    columns: list[dict[int, str]] = []
    level = [0] * n
    for op in circuit.operations:
        qubits = op.qubits
        if not qubits:
            continue
        lo, hi = min(qubits), max(qubits)
        start = max(level[lo:hi + 1])
        while len(columns) <= start:
            columns.append({})
        cell = columns[start]
        label = _label(op) if not isinstance(op, Barrier) else "|"
        if op.condition is not None and not isinstance(op, (IfElse, WhileLoop)):
            label += "?" + ",".join(f"c{b}" for b in op.condition.bits)
        for q in range(lo, hi + 1):
            if isinstance(op, GateOp) and q in op.controls:
                cell[q] = "*"
            elif q in qubits:
                cell[q] = label
            else:
                cell[q] = "|" if isinstance(op, Barrier) else "+"
            level[q] = start + 1
    names = [f"q{q}: " for q in range(n)]
    pad = max(map(len, names))
    rows = [name.ljust(pad) for name in names]
    blocks, used = [], pad
    for cell in columns:
        width = max((len(s) for s in cell.values()), default=1) + 2
        if used + width > max_width:
            blocks.append("\n".join(rows))
            rows = [name.ljust(pad) for name in names]
            used = pad
        for q in range(n):
            rows[q] += cell.get(q, "").center(width, "-") if q in cell else "-" * width
        used += width
    blocks.append("\n".join(rows))
    return "\n\n".join(blocks)
