"""Query counts, the fair way to compare these algorithms with classical ones.

A simulator pays 2^n per gate, so its run time says nothing about quantum speedups.
"""

from __future__ import annotations

import math


def query_counts(num_qubits: int) -> list[dict]:
    """Oracle queries for a problem on ``num_qubits`` input bits."""
    n, size = num_qubits, 1 << num_qubits
    return [
        {"algorithm": "Deutsch-Jozsa", "quantum": 1, "classical": size // 2 + 1,
         "note": "classical count is for zero error; a few random queries suffice with small error"},
        {"algorithm": "Bernstein-Vazirani", "quantum": 1, "classical": n, "note": "linear advantage"},
        {"algorithm": "Simon", "quantum": n + 1, "classical": math.ceil(2 ** (n / 2)),
         "note": "orders of magnitude; both counts have constant factors"},
        {"algorithm": "Grover, one marked item", "quantum": math.ceil(math.pi / 4 * math.sqrt(size)),
         "classical": (size + 1) / 2, "note": "classical count is the average"},
    ]
