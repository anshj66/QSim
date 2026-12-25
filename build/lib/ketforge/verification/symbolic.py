"""Exact algebra with SymPy: gate definitions, identities and channel laws.

The symbolic matrices here are typed from the mathematical definitions, not derived
from :mod:`ketforge.gates.library`, so comparing the two is meaningful.
"""

from __future__ import annotations

import sympy as sp

I = sp.I
theta, phi, lam = sp.symbols("theta phi lambda", real=True)
p = sp.symbols("p", positive=True)
gamma = sp.symbols("gamma", positive=True)
HALF = sp.Rational(1, 2)

PAULI = {
    "id": sp.eye(2),
    "x": sp.Matrix([[0, 1], [1, 0]]),
    "y": sp.Matrix([[0, -I], [I, 0]]),
    "z": sp.Matrix([[1, 0], [0, -1]]),
}


def _rotation(pauli):
    return sp.cos(theta / 2) * sp.eye(pauli.rows) - I * sp.sin(theta / 2) * pauli


def _kron(a, b):
    return sp.Matrix(sp.kronecker_product(a, b))


GATES = {
    **PAULI,
    "h": sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2),
    "s": sp.diag(1, I),
    "sdg": sp.diag(1, -I),
    "t": sp.diag(1, sp.exp(I * sp.pi / 4)),
    "tdg": sp.diag(1, sp.exp(-I * sp.pi / 4)),
    "sx": sp.Matrix([[1 + I, 1 - I], [1 - I, 1 + I]]) / 2,
    "sxdg": sp.Matrix([[1 - I, 1 + I], [1 + I, 1 - I]]) / 2,
    "rx": _rotation(PAULI["x"]),
    "ry": _rotation(PAULI["y"]),
    "rz": sp.diag(sp.exp(-I * theta / 2), sp.exp(I * theta / 2)),
    "p": sp.diag(1, sp.exp(I * theta)),
    "u": sp.Matrix([
        [sp.cos(theta / 2), -sp.exp(I * lam) * sp.sin(theta / 2)],
        [sp.exp(I * phi) * sp.sin(theta / 2), sp.exp(I * (phi + lam)) * sp.cos(theta / 2)],
    ]),
    "swap": sp.Matrix([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
    "iswap": sp.Matrix([[1, 0, 0, 0], [0, 0, I, 0], [0, I, 0, 0], [0, 0, 0, 1]]),
    "iswapdg": sp.Matrix([[1, 0, 0, 0], [0, 0, -I, 0], [0, -I, 0, 0], [0, 0, 0, 1]]),
    "rxx": _rotation(_kron(PAULI["x"], PAULI["x"])),
    "ryy": _rotation(_kron(PAULI["y"], PAULI["y"])),
    "rzz": _rotation(_kron(PAULI["z"], PAULI["z"])),
}

PARAMETERS = {
    "rx": (theta,), "ry": (theta,), "rz": (theta,), "p": (theta,), "u": (theta, phi, lam),
    "rxx": (theta,), "ryy": (theta,), "rzz": (theta,),
}


def is_zero(matrix) -> bool:
    return all(sp.simplify(sp.expand_complex(e)) == 0 for e in matrix)


def is_unitary(name: str) -> bool:
    m = GATES[name]
    return is_zero(m.H * m - sp.eye(m.rows))


def identities() -> dict[str, bool]:
    """Textbook identities, each proved exactly."""
    g = GATES
    return {
        "H X H = Z": is_zero(g["h"] * g["x"] * g["h"] - g["z"]),
        "H Z H = X": is_zero(g["h"] * g["z"] * g["h"] - g["x"]),
        "H Y H = -Y": is_zero(g["h"] * g["y"] * g["h"] + g["y"]),
        "S S = Z": is_zero(g["s"] ** 2 - g["z"]),
        "T T = S": is_zero(g["t"] ** 2 - g["s"]),
        "SX SX = X": is_zero(g["sx"] ** 2 - g["x"]),
        "X Y = i Z": is_zero(g["x"] * g["y"] - I * g["z"]),
        "P(t) = e^(i t/2) RZ(t)": is_zero(g["p"] - sp.exp(I * theta / 2) * g["rz"]),
        "RY(pi) = -i Y": is_zero(g["ry"].subs(theta, sp.pi) + I * g["y"]),
    }


def _kraus():
    k = lambda c, m: sp.sqrt(c) * m
    return {
        "bit_flip": [k(1 - p, PAULI["id"]), k(p, PAULI["x"])],
        "phase_flip": [k(1 - p, PAULI["id"]), k(p, PAULI["z"])],
        "bit_phase_flip": [k(1 - p, PAULI["id"]), k(p, PAULI["y"])],
        "depolarizing": [k(1 - p, PAULI["id"])] + [k(p / 3, PAULI[a]) for a in "xyz"],
        "amplitude_damping": [sp.diag(1, sp.sqrt(1 - gamma)), sp.Matrix([[0, sp.sqrt(gamma)], [0, 0]])],
        "phase_damping": [sp.diag(1, sp.sqrt(1 - gamma)), sp.diag(0, sp.sqrt(gamma))],
    }


CHANNELS = _kraus()
#: How each channel scales (<X>, <Y>, <Z>), and the constant it adds to <Z>.
BLOCH_LAWS = {
    "bit_flip": ((1, 1 - 2 * p, 1 - 2 * p), 0),
    "phase_flip": ((1 - 2 * p, 1 - 2 * p, 1), 0),
    "bit_phase_flip": ((1 - 2 * p, 1, 1 - 2 * p), 0),
    "depolarizing": ((1 - 4 * p / 3,) * 3, 0),
    "amplitude_damping": ((sp.sqrt(1 - gamma), sp.sqrt(1 - gamma), 1 - gamma), gamma),
    "phase_damping": ((sp.sqrt(1 - gamma), sp.sqrt(1 - gamma), 1), 0),
}


def _adjoint(m):
    """Conjugate transpose, using that probabilities lie in (0, 1) so their roots are real."""
    return m.applyfunc(lambda e: sp.conjugate(e)).T.replace(
        lambda e: isinstance(e, sp.conjugate), lambda e: e.args[0])


def is_complete(name: str) -> bool:
    """sum K^dagger K = I, proved symbolically."""
    total = sp.zeros(2, 2)
    for k in CHANNELS[name]:
        total += _adjoint(k) * k
    return all(sp.simplify(e) == 0 for e in total - sp.eye(2))


def obeys_bloch_law(name: str) -> bool:
    """The channel's action on a general Bloch vector matches :data:`BLOCH_LAWS`."""
    x, y, z = sp.symbols("x y z", real=True)
    rho = (PAULI["id"] + x * PAULI["x"] + y * PAULI["y"] + z * PAULI["z"]) / 2
    out = sp.zeros(2, 2)
    for k in CHANNELS[name]:
        out += k * rho * _adjoint(k)
    scale, shift = BLOCH_LAWS[name]
    expected = [scale[0] * x, scale[1] * y, scale[2] * z + shift]
    actual = [(PAULI[a] * out).trace() for a in "xyz"]
    return all(sp.simplify(sp.expand(a - e)) == 0 for a, e in zip(actual, expected))


def numeric_gate(name: str, params=()):
    """Evaluate a symbolic definition to a NumPy array with 30-digit arithmetic."""
    import numpy as np

    m = GATES[name].subs(dict(zip(PARAMETERS.get(name, ()), params)))
    return np.array([[complex(sp.N(e, 30)) for e in m.row(r)] for r in range(m.rows)])
