"""Simon's algorithm: find s with f(x) = f(x xor s).

One query followed by Hadamards yields a uniformly random y with y.s = 0 mod 2. After
about n queries the equations have rank n - 1, and linear algebra over GF(2) gives s.
Any classical algorithm needs on the order of 2^(n/2) queries.

Limitation: the exponential gap is relative to an oracle with a promised structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backends import StateVectorBackend
from ..circuit import Circuit
from ..errors import KetforgeError, ValidationError


@dataclass(frozen=True)
class SimonResult:
    secret: str
    quantum_queries: int
    equations: tuple[str, ...]


def simon_oracle(secret: str, mask: int = 0) -> Circuit:
    """A two-to-one function with period ``secret``: |x>|0> -> |x>|f(x)>.

    f(x) = x if the pivot bit of x is 0, else x xor s, optionally xored with ``mask``.
    An all-zero secret gives a one-to-one function.
    """
    n = len(secret)
    if n == 0 or set(secret) - {"0", "1"}:
        raise ValidationError("the secret must be a non-empty bitstring")
    s = int(secret, 2)
    c = Circuit(2 * n, name="simon_oracle")
    for q in range(n):
        c.cx(q, n + q)
    if s:
        pivot = s.bit_length() - 1
        for q in range(n):
            if (s >> q) & 1:
                c.cx(pivot, n + q)
    c.x([n + q for q in range(n) if (mask >> q) & 1])
    return c


def gf2_null_space(rows, n: int) -> tuple[int, list[int]]:
    """Rank of the integer-encoded rows and a basis of {s : row.s = 0 mod 2}."""
    pivots: dict[int, int] = {}
    for row in rows:
        for bit in sorted(pivots, reverse=True):
            if (row >> bit) & 1:
                row ^= pivots[bit]
        if row:
            bit = row.bit_length() - 1
            for other in pivots:
                if (pivots[other] >> bit) & 1:
                    pivots[other] ^= row
            pivots[bit] = row
    basis = []
    for free in (b for b in range(n) if b not in pivots):
        v = 1 << free
        for bit, row in pivots.items():
            if (row >> free) & 1:
                v |= 1 << bit
        basis.append(v)
    return len(pivots), basis


def simon(oracle: Circuit, seed=None, max_queries: int | None = None) -> SimonResult:
    """Recover the period. The candidate is verified with two further oracle calls."""
    n = oracle.num_qubits // 2
    c = Circuit(2 * n, n, name="simon")
    c.h(range(n)).compose(oracle).h(range(n)).measure(range(n), range(n))
    backend, rng = StateVectorBackend(), np.random.default_rng(seed)
    probabilities = backend.run(c).probabilities
    outcomes = sorted(probabilities)
    weights = np.array([probabilities[o] for o in outcomes])
    limit = max_queries or 10 * n + 20
    equations: list[int] = []
    for query in range(1, limit + 1):
        # Each draw stands for one run of the circuit, hence one query.
        equations.append(int(outcomes[rng.choice(len(outcomes), p=weights / weights.sum())], 2))
        rank, basis = gf2_null_space(equations, n)
        if rank == n:
            return SimonResult("0" * n, query, tuple(format(e, f"0{n}b") for e in equations))
        if rank == n - 1 and _evaluate(backend, oracle, n, basis[0]) == _evaluate(backend, oracle, n, 0):
            return SimonResult(format(basis[0], f"0{n}b"), query + 2, tuple(format(e, f"0{n}b") for e in equations))
    raise KetforgeError(f"no period found within {limit} queries")


def _evaluate(backend, oracle, n, x) -> int:
    """f(x), by running the oracle on a basis state."""
    c = Circuit(2 * n).x([q for q in range(n) if (x >> q) & 1]).compose(oracle)
    return int(np.argmax(backend.run(c).state.probabilities())) >> n
