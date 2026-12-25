"""Gate fusion: replace runs of gates by one unitary on a few qubits."""

from __future__ import annotations

import numpy as np

from ..circuit import GateOp
from ..errors import ValidationError
from ..gates import Gate
from ..kernels import apply_gate, numpy_kernels


def _block_matrix(ops, qubits) -> np.ndarray:
    """Product of ``ops`` as a matrix on ``qubits`` (``qubits[0]`` is the lowest bit)."""
    where = {q: j for j, q in enumerate(qubits)}
    dim = 1 << len(qubits)
    rows = np.eye(dim, dtype=np.complex128).reshape(-1)  # row i starts as |i>
    for op in ops:
        apply_gate(numpy_kernels, rows, op.gate, tuple(where[q] for q in op.targets),
                   tuple(where[q] for q in op.controls))
    return rows.reshape(dim, dim).T


def fuse_blocks(circuit, max_qubits: int = 4):
    """Greedy fusion into unitaries on at most ``max_qubits`` qubits.

    Each gate joins the latest open block that touches its qubits if the union stays
    small enough. Only gates on disjoint qubits are ever reordered, so the product is
    unchanged. Blocks holding a single gate keep the original gate, which lets the
    simulator use its special-case kernels.
    """
    if not 1 <= max_qubits <= 10:
        raise ValidationError("max_qubits must be between 1 and 10")
    items: list = []  # [qubit set, ops] for blocks, or a bare operation
    last: dict[int, int] = {}  # qubit -> index of the latest item touching it

    for op in circuit.operations:
        fusible = isinstance(op, GateOp) and op.condition is None and len(op.qubits) <= max_qubits
        if not fusible:
            items.append(op)
            touched = op.qubits if op.condition is None and not op.clbits_read and not op.clbits_written else range(circuit.num_qubits)
            for q in touched:
                last[q] = len(items) - 1
            continue
        qubits = set(op.qubits)
        previous = {last[q] for q in qubits if q in last}
        home = max(previous, default=None)
        target = None
        if home is not None and isinstance(items[home], list) and len(items[home][0] | qubits) <= max_qubits:
            # Joining is safe because no later item touches this gate's qubits. The block's
            # new qubits must not have been used after the block either.
            if all(last.get(q, -1) <= home for q in qubits):
                target = home
        if target is None:
            items.append([set(qubits), [op]])
            target = len(items) - 1
        else:
            items[target][0] |= qubits
            items[target][1].append(op)
        for q in qubits:
            last[q] = target

    out = circuit.empty_like(circuit.name)
    for item in items:
        if not isinstance(item, list):
            out.operations.append(item)
        elif len(item[1]) == 1:
            out.operations.append(item[1][0])
        else:
            qubits = tuple(sorted(item[0]))
            gate = Gate("unitary", matrix=_block_matrix(item[1], qubits), label=f"block{len(item[1])}")
            out.operations.append(GateOp(gate, qubits))
    return out
