"""Shor's algorithm with a generic modular-exponentiation circuit.

Factoring N reduces to finding the period r of a^x mod N. The unitary
U|y> = |a y mod N> has eigenphases s/r, and phase estimation followed by continued
fractions recovers r. If r is even and a^(r/2) != -1 mod N, then gcd(a^(r/2) +- 1, N)
gives a factor.

The arithmetic follows Beauregard's construction: additions in Fourier space, a modular
adder with one ancilla, and a controlled modular multiplier. The control qubit is
measured and reused, so 2n + 3 qubits suffice for an n-bit N. Nothing in the circuit
depends on the period or the factors.

Limitation: the gate count grows as n^3 log n here, and simulation costs 2^(2n+3) memory,
so only tiny N can be simulated. For such N, trial division is instantaneous. A
successful run demonstrates the circuit, not a speedup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from ..backends import StateVectorBackend
from ..circuit import Circuit
from ..errors import KetforgeError, ValidationError
from .qft import qft_circuit


# --- arithmetic in Fourier space -------------------------------------------

def _phi_add(c: Circuit, value: int, register, controls=()) -> None:
    """Add a constant to a register that is in the Fourier basis (QFT without swaps)."""
    for j, q in enumerate(register):
        angle = 2 * math.pi * ((value % (1 << (j + 1))) / (1 << (j + 1)))
        if angle:
            c.mcp(angle, controls, q)


def _qft(c: Circuit, register, inverse=False) -> None:
    f = qft_circuit(len(register), swaps=False)
    c.compose(f.inverse() if inverse else f, register)


def controlled_modular_adder(n: int, a: int, modulus: int) -> Circuit:
    """Fourier-basis b -> b + a mod N when both controls are 1, for b < N.

    Qubits: controls 0 and 1, register b on 2..n+2 (n + 1 qubits), ancilla n + 3.
    """
    c = Circuit(n + 4, name="cc_phi_add_mod")
    controls, b, anc = (0, 1), list(range(2, n + 3)), n + 3
    msb = b[-1]
    _phi_add(c, a, b, controls)
    _phi_add(c, -modulus, b)
    _qft(c, b, inverse=True)
    c.cx(msb, anc)  # ancilla records whether b + a - N went negative
    _qft(c, b)
    _phi_add(c, modulus, b, (anc,))
    _phi_add(c, -a, b, controls)  # these steps return the ancilla to 0
    _qft(c, b, inverse=True)
    c.x(msb).cx(msb, anc).x(msb)
    _qft(c, b)
    _phi_add(c, a, b, controls)
    return c


def controlled_multiplier(n: int, a: int, modulus: int) -> Circuit:
    """|c>|x>|b> -> |c>|x>|b + a x mod N> when c = 1.

    Qubits: control 0, x on 1..n, b on n+1..2n+1, ancilla 2n + 2.
    """
    c = Circuit(2 * n + 3, name="cmult")
    x, b, anc = list(range(1, n + 1)), list(range(n + 1, 2 * n + 2)), 2 * n + 2
    _qft(c, b)
    for i, q in enumerate(x):
        c.compose(controlled_modular_adder(n, (a << i) % modulus, modulus), [0, q, *b, anc])
    _qft(c, b, inverse=True)
    return c


def controlled_modular_multiplication(n: int, a: int, modulus: int) -> Circuit:
    """|c>|x>|0> -> |c>|a x mod N>|0> when c = 1, for x < N and gcd(a, N) = 1."""
    if math.gcd(a, modulus) != 1:
        raise ValidationError(f"{a} is not invertible modulo {modulus}")
    c = Circuit(2 * n + 3, name="c_mod_mult")
    c.compose(controlled_multiplier(n, a % modulus, modulus))
    for i in range(n):
        c.cswap(0, 1 + i, n + 1 + i)
    return c.compose(controlled_multiplier(n, pow(a, -1, modulus), modulus).inverse())


def period_finding_circuit(a: int, modulus: int, precision: int | None = None) -> Circuit:
    """Semiclassical phase estimation of multiplication by ``a`` with one control qubit.

    Classical bit ``i`` is bit ``i`` of an integer m with m / 2^t close to s/r.
    """
    n = modulus.bit_length()
    t = 2 * n if precision is None else precision
    c = Circuit(2 * n + 3, t, name=f"period_{a}_mod_{modulus}")
    c.x(1)  # x register starts in |1>
    for i in range(t):
        c.h(0)
        factor = pow(a, 1 << (t - 1 - i), modulus)
        if factor != 1:
            c.compose(controlled_modular_multiplication(n, factor, modulus))
        for j in range(i):  # inverse QFT, conditioned on the bits already measured
            with c.when(j):
                c.p(-math.pi / (1 << (i - j)), 0)
        c.h(0).measure(0, i)
        with c.when(i):
            c.x(0)  # return the control qubit to |0>
    return c


# --- classical processing ---------------------------------------------------

def period_from_phase(measured: int, bits: int, a: int, modulus: int) -> int | None:
    """Smallest r with a^r = 1 suggested by the continued fraction of measured / 2^bits."""
    if measured == 0:
        return None
    denominator = Fraction(measured, 1 << bits).limit_denominator(modulus - 1).denominator
    for multiple in range(1, modulus // denominator + 1):  # s and r may share a factor
        r = multiple * denominator
        if pow(a, r, modulus) == 1:
            # Remove any spare factor, so that the returned period is minimal.
            for p in range(2, r + 1):
                while r % p == 0 and pow(a, r // p, modulus) == 1:
                    r //= p
            return r
    return None


@dataclass(frozen=True)
class PeriodResult:
    base: int
    modulus: int
    period: int | None
    measurements: dict[str, int]
    num_qubits: int
    num_gates: int
    depth: int


def find_period(a: int, modulus: int, shots: int = 8, seed=None) -> PeriodResult:
    """Run the quantum part and return the most frequently supported period."""
    if modulus < 3 or not 1 < a < modulus or math.gcd(a, modulus) != 1:
        raise ValidationError("need 1 < a < N with gcd(a, N) = 1")
    c = period_finding_circuit(a, modulus)
    counts = StateVectorBackend().run(c, shots=shots, seed=seed).counts
    votes: dict[int, int] = {}
    for bits, f in counts.items():
        r = period_from_phase(int(bits, 2), c.num_clbits, a, modulus)
        if r is not None:
            votes[r] = votes.get(r, 0) + f
    period = min(votes, key=lambda r: (-votes[r], r)) if votes else None
    return PeriodResult(a, modulus, period, counts, c.num_qubits, c.num_gates, c.depth())


@dataclass(frozen=True)
class FactorResult:
    number: int
    factors: tuple[int, int]
    method: str  # 'quantum period finding' or the classical shortcut that applied
    period: PeriodResult | None = None
    attempts: list = field(default_factory=list)


def factor(number: int, seed=None, max_attempts: int = 10, shots: int = 8, allow_shortcuts: bool = True) -> FactorResult:
    """Find a nontrivial factorization.

    Shor's algorithm first checks for even numbers, perfect powers and lucky gcds. With
    ``allow_shortcuts=False`` the lucky gcd is skipped, so the quantum part always runs.
    """
    if number < 4:
        raise ValidationError("the number must be at least 4")
    if number % 2 == 0:
        return FactorResult(number, (2, number // 2), "even number")
    for k in range(2, number.bit_length() + 1):
        root = round(number ** (1 / k))
        if root > 1 and root**k == number:
            return FactorResult(number, (root, number // root), "perfect power")
    if all(number % p for p in range(3, math.isqrt(number) + 1, 2)):
        raise ValidationError(f"{number} is prime")
    rng = np.random.default_rng(seed)
    attempts = []
    for _ in range(max_attempts):
        a = int(rng.integers(2, number - 1))
        g = math.gcd(a, number)
        if g > 1:
            if allow_shortcuts:
                return FactorResult(number, (g, number // g), "lucky gcd", attempts=attempts)
            continue
        r = find_period(a, number, shots, int(rng.integers(2**31)))
        attempts.append((a, r.period))
        if r.period and r.period % 2 == 0:
            half = pow(a, r.period // 2, number)
            for candidate in (math.gcd(half - 1, number), math.gcd(half + 1, number)):
                if 1 < candidate < number:
                    return FactorResult(number, tuple(sorted((candidate, number // candidate))),
                                        "quantum period finding", r, attempts)
    raise KetforgeError(f"no factor of {number} found in {max_attempts} attempts")
