"""Amplitude estimation: estimate a = P(objective qubit is 1) for a circuit A.

Q = -A S_0 A^dagger S_good has eigenphases +-2 theta with a = sin^2(theta). Phase
estimation with M = 2^t uses M - 1 applications of Q and satisfies
|a' - a| <= 2 pi sqrt(a(1-a))/M + pi^2/M^2 with probability at least 8/pi^2. Monte Carlo
with M samples has error of order 1/sqrt(M), so the gain is quadratic in the number of
calls to A.

The maximum-likelihood variant measures Q^m A for several m and fits theta. It needs no
extra qubits and no Fourier transform.

Limitation: the circuits are deep, and loading a general probability distribution costs
as many gates as it has values, which can remove the advantage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..backends import StateVectorBackend
from ..circuit import Circuit
from ..errors import ValidationError
from .phase_estimation import phase_estimation


@dataclass(frozen=True)
class AmplitudeEstimationResult:
    estimate: float
    error_bound: float
    oracle_calls: int  # applications of A or its inverse
    probability_within_bound: float | None = None


def amplification_operator(a_circuit: Circuit, objective: int) -> Circuit:
    """A (I - 2|0><0|) A^dagger Z_objective, which equals minus the textbook Q."""
    n = a_circuit.num_qubits
    c = Circuit(n, name="amplification").z(objective).compose(a_circuit.inverse())
    c.x(range(n)).mcz(range(n - 1), n - 1).x(range(n))
    return c.compose(a_circuit)


def exact_amplitude(a_circuit: Circuit, objective: int) -> float:
    """The true value, from the simulator, for checking."""
    return float(StateVectorBackend().run(a_circuit).state.probabilities([objective])[1])


def amplitude_estimation(a_circuit: Circuit, objective: int, num_counting: int) -> AmplitudeEstimationResult:
    """Canonical estimation with phase estimation on ``num_counting`` extra qubits."""
    grid = 1 << num_counting
    r = phase_estimation(amplification_operator(a_circuit, objective), num_counting, a_circuit)
    values = np.cos(np.pi * np.arange(grid) / grid) ** 2  # the pi shift turns sin into cos
    keys = np.round(values, 12)
    totals = {v: r.distribution[keys == v].sum() for v in np.unique(keys)}
    estimate = float(max(totals, key=totals.get))
    bound = 2 * math.pi * math.sqrt(max(estimate * (1 - estimate), 0)) / grid + math.pi**2 / grid**2
    truth = exact_amplitude(a_circuit, objective)
    true_bound = 2 * math.pi * math.sqrt(max(truth * (1 - truth), 0)) / grid + math.pi**2 / grid**2
    within = float(r.distribution[np.abs(values - truth) <= true_bound + 1e-12].sum())
    return AmplitudeEstimationResult(estimate, bound, 2 * r.controlled_applications + 1, within)


def maximum_likelihood_estimation(a_circuit: Circuit, objective: int, powers=(0, 1, 2, 4, 8),
                                  shots: int = 100, seed=None) -> AmplitudeEstimationResult:
    """Estimate a from samples of Q^m A, where P(1) = sin^2((2m+1) theta)."""
    rng = np.random.default_rng(seed)
    q_operator = amplification_operator(a_circuit, objective)
    hits, calls = [], 0
    for m in powers:
        c = a_circuit.copy().compose(q_operator.repeat(m))
        p1 = StateVectorBackend().run(c).state.probabilities([objective])[1]
        hits.append(rng.binomial(shots, min(1.0, p1)))
        calls += shots * (2 * m + 1)
    theta = np.linspace(0, math.pi / 2, 20001)[1:-1]
    for _ in range(3):  # refine the grid around the maximum
        log_likelihood = np.zeros_like(theta)
        for m, h in zip(powers, hits):
            p = np.clip(np.sin((2 * m + 1) * theta) ** 2, 1e-15, 1 - 1e-15)
            log_likelihood += h * np.log(p) + (shots - h) * np.log1p(-p)
        best = theta[int(np.argmax(log_likelihood))]
        step = theta[1] - theta[0]
        theta = np.linspace(max(best - step, 1e-12), min(best + step, math.pi / 2 - 1e-12), 2001)
    fisher = sum(shots * (2 * m + 1) ** 2 for m in powers)  # Fisher information for theta is 4 times this
    a = math.sin(best) ** 2
    return AmplitudeEstimationResult(a, 2 * math.sin(2 * best) / (2 * math.sqrt(fisher)), calls)


def expectation_circuit(probabilities, values) -> tuple[Circuit, int]:
    """Circuit A whose objective qubit is 1 with probability sum_i p_i v_i, for 0 <= v_i <= 1.

    The distribution is loaded with a dense unitary. That is fine for a demonstration but
    is not an efficient loader. Returns ``(circuit, objective qubit)``.
    """
    p, v = np.asarray(probabilities, dtype=float), np.asarray(values, dtype=float)
    n = len(p).bit_length() - 1
    if len(p) != len(v) or 1 << n != len(p) or n < 1:
        raise ValidationError("probabilities and values need 2^n entries each")
    if np.any(p < 0) or abs(p.sum() - 1) > 1e-9 or np.any((v < 0) | (v > 1)):
        raise ValidationError("need a probability distribution and values between 0 and 1")
    # A Householder reflection maps |0> to the state with amplitudes sqrt(p).
    target = np.sqrt(p / p.sum())
    w = np.eye(len(p))[0] - target
    load = np.eye(len(p)) - (2 * np.outer(w, w) / (w @ w) if w @ w > 1e-30 else 0)
    c = Circuit(n + 1, name="expectation").unitary(load, range(n), label="load")
    rotate = np.zeros((2 * len(p),) * 2)
    for i, x in enumerate(v):  # objective is the highest bit
        angle = math.asin(math.sqrt(x))
        block = [i, i + len(p)]
        rotate[np.ix_(block, block)] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    return c.unitary(rotate, range(n + 1), label="payoff"), n
