"""Mathematical definitions of the standard gates, as plain NumPy matrices.

Convention: for a gate on qubits ``(q0, q1, ...)`` the matrix index is
``x = b0 + 2*b1 + 4*b2 + ...`` where ``bj`` is the value of ``qj``. The first
listed qubit is the least significant bit of the matrix index.

This module knows nothing about circuits, kernels or backends.
"""

from __future__ import annotations

import math

import numpy as np

_C = np.complex128
_R2 = 1.0 / math.sqrt(2.0)


def _const(rows):
    a = np.array(rows, dtype=_C)
    a.setflags(write=False)
    return a


I2 = _const([[1, 0], [0, 1]])
X = _const([[0, 1], [1, 0]])
Y = _const([[0, -1j], [1j, 0]])
Z = _const([[1, 0], [0, -1]])
H = _const([[_R2, _R2], [_R2, -_R2]])
S = _const([[1, 0], [0, 1j]])
SDG = _const([[1, 0], [0, -1j]])
T = _const([[1, 0], [0, complex(_R2, _R2)]])
TDG = _const([[1, 0], [0, complex(_R2, -_R2)]])
SX = _const([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])
SXDG = _const([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]])
SWAP = _const([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
ISWAP = _const([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])
ISWAPDG = _const([[1, 0, 0, 0], [0, 0, -1j, 0], [0, -1j, 0, 0], [0, 0, 0, 1]])


def rx(theta: float) -> np.ndarray:
    """exp(-i theta X / 2)."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=_C)


def ry(theta: float) -> np.ndarray:
    """exp(-i theta Y / 2)."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=_C)


def rz(theta: float) -> np.ndarray:
    """exp(-i theta Z / 2) = diag(e^(-i theta/2), e^(i theta/2)). Not the phase gate."""
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(_C)


def phase(theta: float) -> np.ndarray:
    """diag(1, e^(i theta)). Equals RZ(theta) up to a global phase e^(i theta/2)."""
    return np.diag([1.0, np.exp(1j * theta)]).astype(_C)


def u3(theta: float, phi: float, lam: float) -> np.ndarray:
    """General single-qubit unitary, U(theta, phi, lambda), with real top-left entry."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array(
        [[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]],
        dtype=_C,
    )


def _two_pauli_rotation(pauli_pair: np.ndarray, theta: float) -> np.ndarray:
    return math.cos(theta / 2) * np.eye(4, dtype=_C) - 1j * math.sin(theta / 2) * pauli_pair


def rxx(theta: float) -> np.ndarray:
    """exp(-i theta X(x)X / 2)."""
    return _two_pauli_rotation(np.kron(X, X), theta)


def ryy(theta: float) -> np.ndarray:
    """exp(-i theta Y(x)Y / 2)."""
    return _two_pauli_rotation(np.kron(Y, Y), theta)


def rzz(theta: float) -> np.ndarray:
    """exp(-i theta Z(x)Z / 2)."""
    return np.diag(np.exp(-0.5j * theta * np.array([1, -1, -1, 1]))).astype(_C)


#: name -> (number of target qubits, number of parameters, matrix or function)
DEFINITIONS = {
    "id": (1, 0, I2),
    "x": (1, 0, X),
    "y": (1, 0, Y),
    "z": (1, 0, Z),
    "h": (1, 0, H),
    "s": (1, 0, S),
    "sdg": (1, 0, SDG),
    "t": (1, 0, T),
    "tdg": (1, 0, TDG),
    "sx": (1, 0, SX),
    "sxdg": (1, 0, SXDG),
    "rx": (1, 1, rx),
    "ry": (1, 1, ry),
    "rz": (1, 1, rz),
    "p": (1, 1, phase),
    "u": (1, 3, u3),
    "swap": (2, 0, SWAP),
    "iswap": (2, 0, ISWAP),
    "iswapdg": (2, 0, ISWAPDG),
    "rxx": (2, 1, rxx),
    "ryy": (2, 1, ryy),
    "rzz": (2, 1, rzz),
}

SELF_INVERSE = frozenset({"id", "x", "y", "z", "h", "swap"})
INVERSE_PAIRS = {
    "s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx",
    "iswap": "iswapdg", "iswapdg": "iswap",
}
#: Gates whose inverse is the same gate with a negated angle.
ROTATIONS = frozenset({"rx", "ry", "rz", "p", "rxx", "ryy", "rzz"})
DIAGONAL = frozenset({"id", "z", "s", "sdg", "t", "tdg", "rz", "p", "rzz"})


def is_unitary(matrix: np.ndarray, atol: float = 1e-10) -> bool:
    m = np.asarray(matrix)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or not np.all(np.isfinite(m)):
        return False
    return bool(np.allclose(m.conj().T @ m, np.eye(m.shape[0]), atol=atol, rtol=0))


def controlled_matrix(matrix: np.ndarray, num_controls: int) -> np.ndarray:
    """Full matrix of a controlled gate on ``(controls..., targets...)``.

    The controls occupy the least significant bits, so the gate acts only on
    indices whose lowest ``num_controls`` bits are all 1.
    """
    matrix = np.asarray(matrix, dtype=_C)
    d, c = matrix.shape[0], 1 << num_controls
    full = np.eye(d * c, dtype=_C)
    active = np.arange(d) * c + (c - 1)
    full[np.ix_(active, active)] = matrix
    return full
