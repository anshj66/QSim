"""Deutsch-Jozsa: is a function constant or balanced?

With the target in |->, one oracle call multiplies |x> by (-1)^f(x). After a final
layer of Hadamards the amplitude of |0...0> is the average of those signs: +-1 for a
constant function and 0 for a balanced one. One query decides with certainty.

Limitation: a randomized classical algorithm errs with probability 2^(1-k) after k
queries, so the exponential gap exists only for zero-error classical algorithms. The
promise (constant or balanced) must hold.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..backends import StateVectorBackend
from ..circuit import Circuit
from ..errors import ValidationError
from .oracles import bit_oracle


@dataclass(frozen=True)
class DeutschJozsaResult:
    verdict: str  # 'constant' or 'balanced'
    zero_probability: float
    quantum_queries: int
    classical_queries_worst_case: int


def deutsch_jozsa_circuit(oracle: Circuit) -> Circuit:
    """``oracle`` acts on n inputs followed by one target qubit."""
    n = oracle.num_qubits - 1
    c = Circuit(n + 1, n, name="deutsch_jozsa")
    c.x(n).h(range(n + 1)).compose(oracle).h(range(n))
    return c.measure(range(n), range(n))


def deutsch_jozsa(table) -> DeutschJozsaResult:
    """Decide for a truth table of length 2^n that is constant or balanced."""
    table = [int(v) for v in table]
    if sum(table) not in (0, len(table), len(table) // 2):
        raise ValidationError("the function is neither constant nor balanced")
    oracle = bit_oracle(table)
    n = oracle.num_qubits - 1
    r = StateVectorBackend().run(deutsch_jozsa_circuit(oracle))
    p0 = r.probabilities.get("0" * n, 0.0)
    return DeutschJozsaResult("constant" if p0 > 0.5 else "balanced", p0, 1, len(table) // 2 + 1)
