"""Oracle circuits built from arbitrary classical functions."""

from __future__ import annotations

from ..circuit import Circuit
from ..errors import ValidationError


def _flip_zeros(c: Circuit, x: int, qubits) -> None:
    zeros = [q for j, q in enumerate(qubits) if not (x >> j) & 1]
    if zeros:
        c.x(zeros)


def bit_oracle(table) -> Circuit:
    """|x>|y> -> |x>|y xor f(x)> for any truth table ``table[x]`` of length 2^n.

    Uses one multi-controlled X per input with f(x) = 1. That works for every
    function but needs up to 2^n gates; the query count is what algorithms compare.
    The target is qubit n.
    """
    table = [int(v) for v in table]
    n = len(table).bit_length() - 1
    if len(table) < 2 or 1 << n != len(table) or set(table) - {0, 1}:
        raise ValidationError("a truth table needs 2^n entries, each 0 or 1")
    c = Circuit(n + 1, name="bit_oracle")
    for x, value in enumerate(table):
        if value:
            _flip_zeros(c, x, range(n))
            c.mcx(range(n), n)
            _flip_zeros(c, x, range(n))
    return c


def phase_oracle(num_qubits: int, marked) -> Circuit:
    """|x> -> -|x> for every marked x."""
    marked = sorted({int(m) for m in marked})
    if any(not 0 <= m < 1 << num_qubits for m in marked):
        raise ValidationError("a marked item is outside the search space")
    c = Circuit(num_qubits, name="phase_oracle")
    for x in marked:
        _flip_zeros(c, x, range(num_qubits))
        c.mcz(range(num_qubits - 1), num_qubits - 1)
        _flip_zeros(c, x, range(num_qubits))
    return c
