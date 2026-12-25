"""Bernstein-Vazirani: find the secret s in f(x) = s.x mod 2.

Phase kickback produces sum_x (-1)^(s.x) |x>, which is the Hadamard transform of |s>.
A second layer of Hadamards therefore returns |s> exactly, after one query.

Limitation: the classical algorithm needs n queries, so the advantage in this form is
a factor of n, not exponential.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..backends import StateVectorBackend
from ..circuit import Circuit
from ..errors import ValidationError


@dataclass(frozen=True)
class BernsteinVaziraniResult:
    secret: str
    probability: float
    quantum_queries: int
    classical_queries: int


def secret_oracle(secret: str) -> Circuit:
    """|x>|y> -> |x>|y xor s.x>. The rightmost character of ``secret`` is qubit 0."""
    if not secret or set(secret) - {"0", "1"}:
        raise ValidationError("the secret must be a non-empty bitstring")
    n = len(secret)
    c = Circuit(n + 1, name="bv_oracle")
    for q, bit in enumerate(reversed(secret)):
        if bit == "1":
            c.cx(q, n)
    return c


def bernstein_vazirani(oracle: Circuit) -> BernsteinVaziraniResult:
    """Recover the secret of any oracle of the form s.x. Only the oracle is used."""
    n = oracle.num_qubits - 1
    c = Circuit(n + 1, n, name="bernstein_vazirani")
    c.x(n).h(range(n + 1)).compose(oracle).h(range(n)).measure(range(n), range(n))
    p = StateVectorBackend().run(c).probabilities
    best = max(p, key=p.get)
    return BernsteinVaziraniResult(best, p[best], 1, n)
