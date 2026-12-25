"""Grover search for M marked items among N = 2^n.

The state stays in the plane spanned by the marked and unmarked superpositions. With
sin(theta) = sqrt(M/N), each iteration rotates it by 2 theta, so after k iterations the
success probability is sin^2((2k+1) theta), largest near k = pi/(4 theta).

Limitation: the speedup is quadratic, about (pi/4) sqrt(N/M) queries against N/M on
average classically. The number of marked items must be known, or estimated with
quantum counting. A simulator still pays 2^n per gate, so its run time shows no speedup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..backends import StateVectorBackend
from ..circuit import Circuit
from ..errors import ValidationError
from ..state import bitstring
from .oracles import phase_oracle


@dataclass(frozen=True)
class GroverResult:
    top_outcomes: tuple[str, ...]  # the M most likely bitstrings
    success_probability: float
    predicted_probability: float
    iterations: int  # equals the number of oracle queries
    classical_queries_average: float


def diffusion_circuit(num_qubits: int) -> Circuit:
    """H^n X^n (multi-controlled Z) X^n H^n = -(2|s><s| - I), the reflection up to a sign."""
    c = Circuit(num_qubits, name="diffusion").h(range(num_qubits)).x(range(num_qubits))
    c.mcz(range(num_qubits - 1), num_qubits - 1)
    return c.x(range(num_qubits)).h(range(num_qubits))


def grover_operator(num_qubits: int, marked) -> Circuit:
    """One iteration. As a matrix it is minus the textbook Grover operator."""
    return phase_oracle(num_qubits, marked).compose(diffusion_circuit(num_qubits))


def optimal_iterations(num_items: int, num_marked: int) -> int:
    if not 0 < num_marked <= num_items:
        raise ValidationError("the number of marked items must be between 1 and N")
    theta = math.asin(math.sqrt(num_marked / num_items))
    k = max(0, round(math.pi / (4 * theta) - 0.5))
    return min((k, max(k - 1, 0), k + 1), key=lambda j: (-round(math.sin((2 * j + 1) * theta) ** 2, 12), j))


def success_probability(num_items: int, num_marked: int, iterations: int) -> float:
    return math.sin((2 * iterations + 1) * math.asin(math.sqrt(num_marked / num_items))) ** 2


def grover_circuit(num_qubits: int, marked, iterations: int) -> Circuit:
    c = Circuit(num_qubits, name="grover").h(range(num_qubits))
    return c.compose(grover_operator(num_qubits, marked).repeat(iterations))


def grover_search(num_qubits: int, marked, iterations: int | None = None) -> GroverResult:
    """Search for ``marked`` indices. The oracle is the only place that uses them."""
    if num_qubits < 2:
        raise ValidationError("Grover search needs at least two qubits here")
    marked = sorted({int(m) for m in marked})
    n_items, m = 1 << num_qubits, len(marked)
    k = optimal_iterations(n_items, m) if iterations is None else int(iterations)
    p = StateVectorBackend().run(grover_circuit(num_qubits, marked, k)).state.probabilities()
    order = sorted(range(n_items), key=lambda i: (-p[i], i))[:m]
    return GroverResult(tuple(bitstring(i, num_qubits) for i in sorted(order)), float(p[marked].sum()),
                        success_probability(n_items, m, k), k, (n_items + 1) / (m + 1))
