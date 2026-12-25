"""Quantum approximate optimization algorithm for weighted MaxCut.

C = sum over edges of w (1 - Z_i Z_j)/2 counts the cut weight. The circuit alternates
e^(-i gamma C) and e^(-i beta sum X), and a classical optimizer tunes the 2p angles. At
p = 1 the optimum on a ring is 3/4 of the edges.

Limitation: there is no proven advantage over classical algorithms at small depth.
Goemans-Williamson guarantees 0.878 classically. Finding good angles is itself a hard
optimization problem at large p.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..backends import StateVectorBackend
from ..circuit import Circuit
from ..errors import ValidationError
from ..state import bitstring


@dataclass(frozen=True)
class QAOAResult:
    expected_cut: float
    best_sample: str  # most likely bitstring
    best_sample_cut: float
    optimum: float  # by brute force
    approximation_ratio: float  # expected_cut / optimum
    parameters: np.ndarray


def _weighted(edges):
    out = []
    for e in edges:
        i, j, w = (*e, 1.0) if len(e) == 2 else e
        if i == j:
            raise ValidationError("self-loops cannot be cut")
        out.append((int(i), int(j), float(w)))
    return out


def cut_values(num_nodes: int, edges) -> np.ndarray:
    """Cut weight of every bitstring. Exponential in the number of nodes."""
    x = np.arange(1 << num_nodes)
    total = np.zeros(1 << num_nodes)
    for i, j, w in _weighted(edges):
        total += w * (((x >> i) ^ (x >> j)) & 1)
    return total


def qaoa_circuit(num_nodes: int, edges, gammas, betas) -> Circuit:
    c = Circuit(num_nodes, name="qaoa").h(range(num_nodes))
    for g, b in zip(gammas, betas):
        for i, j, w in _weighted(edges):
            c.rzz(-g * w, i, j)  # e^(-i g w (1 - ZZ)/2) up to a global phase
        c.rx(2 * b, range(num_nodes))
    return c


def qaoa_maxcut(num_nodes: int, edges, layers: int = 1, restarts: int = 5, seed=None) -> QAOAResult:
    """Optimize the angles from several random starts and compare with brute force."""
    values = cut_values(num_nodes, edges)
    backend, rng = StateVectorBackend(), np.random.default_rng(seed)

    def probabilities(x):
        return backend.run(qaoa_circuit(num_nodes, edges, x[:layers], x[layers:]), seed=0).state.probabilities()

    best = None
    for _ in range(restarts):
        start = np.concatenate([rng.uniform(0, math.pi, layers), rng.uniform(0, math.pi / 2, layers)])
        r = minimize(lambda x: -float(probabilities(x) @ values), start, method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    p = probabilities(best.x)
    top, optimum = int(np.argmax(p)), float(values.max())
    return QAOAResult(-float(best.fun), bitstring(top, num_nodes), float(values[top]), optimum,
                      -float(best.fun) / optimum, best.x)


def ring(num_nodes: int):
    return [(i, (i + 1) % num_nodes) for i in range(num_nodes)]


def complete_graph(num_nodes: int):
    return list(itertools.combinations(range(num_nodes), 2))
