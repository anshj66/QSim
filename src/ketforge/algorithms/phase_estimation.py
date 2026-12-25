"""Quantum phase estimation: find phi in U|u> = e^(2 pi i phi)|u>.

Counting qubit k controls U^(2^k), which writes sum_j e^(2 pi i phi j)|j>/sqrt(2^t) into
the counting register. The inverse QFT turns this into a peak at j = 2^t phi. If phi has
an exact t-bit expansion the outcome is certain; otherwise the best t-bit value appears
with probability at least 4/pi^2.

Limitation: t bits of precision need 2^t - 1 applications of controlled U, unless U has
structure that makes high powers cheap, as in Shor's algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backends import StateVectorBackend
from ..circuit import Circuit
from ..errors import ValidationError
from .qft import inverse_qft_circuit


@dataclass(frozen=True)
class PhaseEstimationResult:
    phase: float  # most likely value in [0, 1)
    probability: float
    distribution: np.ndarray  # probability of each outcome k, meaning phase k / 2^t
    controlled_applications: int


def phase_estimation_circuit(unitary, num_counting: int, prepare: Circuit | None = None,
                             measure: bool = True) -> Circuit:
    """Counting qubits are 0..t-1 and the system follows them.

    ``unitary`` is a measurement-free circuit, a matrix, or a function ``k -> circuit for
    U^(2^k)``. ``prepare`` builds the eigenstate on the system qubits.
    """
    t = num_counting
    if t < 1:
        raise ValidationError("at least one counting qubit is needed")
    if isinstance(unitary, Circuit):
        m = unitary.num_qubits
        power = lambda k: unitary.repeat(1 << k)
    elif callable(unitary):
        m = unitary(0).num_qubits
        power = unitary
    else:
        matrix = np.asarray(unitary, dtype=np.complex128)
        m = matrix.shape[0].bit_length() - 1
        power = lambda k: Circuit(m).unitary(np.linalg.matrix_power(matrix, 1 << k), range(m))
    system = list(range(t, t + m))
    c = Circuit(t + m, t, name="phase_estimation")
    if prepare is not None:
        c.compose(prepare, system)
    c.h(range(t))
    for k in range(t):
        c.compose(power(k).controlled(), system + [k])
    c.compose(inverse_qft_circuit(t), range(t))
    return c.measure(range(t), range(t)) if measure else c


def phase_estimation(unitary, num_counting: int, prepare: Circuit | None = None) -> PhaseEstimationResult:
    c = phase_estimation_circuit(unitary, num_counting, prepare, measure=False)
    p = StateVectorBackend().run(c).state.probabilities(range(num_counting))
    best = int(np.argmax(p))
    return PhaseEstimationResult(best / (1 << num_counting), float(p[best]), p, (1 << num_counting) - 1)


def ideal_distribution(phi: float, num_counting: int) -> np.ndarray:
    """Analytic outcome distribution for an exact eigenstate with phase ``phi``."""
    size = 1 << num_counting
    delta = phi - np.arange(size) / size
    numerator, denominator = np.sin(np.pi * size * delta), np.sin(np.pi * delta)
    exact = np.abs(denominator) < 1e-12
    ratio = np.where(exact, size, numerator / np.where(exact, 1, denominator))
    return (ratio / size) ** 2
