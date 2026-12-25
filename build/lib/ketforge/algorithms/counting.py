"""Quantum counting: how many items are marked?

The Grover operator rotates by 2 theta with sin^2(theta) = M/N, so its eigenphases are
+-2 theta. Phase estimation reads them out. The circuit used here implements minus the
textbook operator, which shifts the measured angle omega by pi, hence
M/N = cos^2(omega/2).

Limitation: with t counting qubits the error in M is of order sqrt(M N)/2^t + N/4^t.
Exact counting needs about sqrt(M N) queries, against N classically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..circuit import Circuit
from .grover import grover_operator
from .phase_estimation import phase_estimation


@dataclass(frozen=True)
class CountingResult:
    estimate: float
    rounded: int
    error_bound: float  # holds with probability at least 8/pi^2
    probability_within_bound: float
    queries: int


def quantum_counting(num_qubits: int, marked, num_counting: int) -> CountingResult:
    """Estimate ``len(marked)``. The marked items are used only to build the oracle."""
    size = 1 << num_qubits
    r = phase_estimation(grover_operator(num_qubits, marked), num_counting, Circuit(num_qubits).h(range(num_qubits)))
    values = size * np.cos(np.pi * np.arange(1 << num_counting) / (1 << num_counting)) ** 2
    # Outcomes k and 2^t - k give the same count, so combine them before taking the best.
    keys = np.round(values, 9)
    totals = {v: r.distribution[keys == v].sum() for v in np.unique(keys)}
    estimate = float(max(totals, key=totals.get))
    a, grid = estimate / size, 1 << num_counting
    bound = size * (2 * math.pi * math.sqrt(a * (1 - a)) / grid + math.pi**2 / grid**2)
    within = float(r.distribution[np.abs(values - len(set(marked))) <= bound + 1e-9].sum())
    return CountingResult(estimate, int(round(estimate)), bound, within, r.controlled_applications)
