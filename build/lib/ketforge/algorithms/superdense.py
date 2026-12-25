"""Superdense coding: two classical bits carried by one qubit.

Alice and Bob share (|00> + |11>)/sqrt2. Alice applies X^a Z^b to her qubit, which
turns the pair into one of four orthogonal Bell states. Bob undoes the Bell
preparation and reads both bits with certainty.

Limitation: the shared pair must be delivered beforehand, so two qubits travel in
total. The protocol does not beat the Holevo bound.
"""

from __future__ import annotations

from ..backends import get_backend
from ..circuit import Circuit
from ..errors import ValidationError


def superdense_circuit(message: str) -> Circuit:
    """Circuit for a two-character message such as ``'10'``; the counts equal the message."""
    if len(message) != 2 or set(message) - {"0", "1"}:
        raise ValidationError("the message must be two bits, for example '10'")
    high, low = message
    c = Circuit(2, 2, name=f"superdense_{message}")
    c.h(0).cx(0, 1).barrier()  # shared pair: qubit 0 is Alice's, qubit 1 is Bob's
    if high == "1":
        c.x(0)
    if low == "1":
        c.z(0)
    c.barrier().cx(0, 1).h(0)  # Bob decodes
    return c.measure([0, 1], [0, 1])


def send(message: str, shots: int = 1, seed=None, noise=None, backend=None) -> dict[str, int]:
    """Transmit a message and return Bob's counts."""
    name = backend or ("statevector" if noise is None else "density_matrix")
    return get_backend(name).run(superdense_circuit(message), noise, shots=shots, seed=seed).counts
