"""Quantum Fourier transform.

|j> -> (1/sqrt N) sum_k e^(+2 pi i j k / N) |k> with N = 2^n.

The circuit applies, to each qubit from the highest down, a Hadamard and then
controlled phases from the lower qubits, and finally reverses the qubit order.
It uses n(n+1)/2 gates plus n//2 swaps. The classical FFT needs O(n 2^n) operations.

Limitation: the output amplitudes cannot be read out. Measuring gives samples of
|amplitude|^2, so the QFT is a subroutine and not a faster way to compute an FFT.
"""

from __future__ import annotations

import math

from ..circuit import Circuit


def qft_circuit(num_qubits: int, swaps: bool = True, approximation_degree: int = 0) -> Circuit:
    """QFT on qubits 0..n-1.

    ``swaps=False`` leaves the output in reversed bit order. ``approximation_degree``
    drops that many of the smallest controlled phases per qubit.
    """
    c = Circuit(num_qubits, name=f"qft{num_qubits}")
    for target in range(num_qubits - 1, -1, -1):
        c.h(target)
        for control in range(target - 1, -1, -1):
            distance = target - control
            if distance < num_qubits - approximation_degree:
                c.cp(math.pi / (1 << distance), control, target)
    if swaps:
        for q in range(num_qubits // 2):
            c.swap(q, num_qubits - 1 - q)
    return c


def inverse_qft_circuit(num_qubits: int, swaps: bool = True) -> Circuit:
    return qft_circuit(num_qubits, swaps).inverse()


def qft_gate_count(num_qubits: int) -> dict[str, int]:
    """Gate counts of the exact circuit, for complexity comparisons."""
    n = num_qubits
    return {"h": n, "cp": n * (n - 1) // 2, "swap": n // 2}
