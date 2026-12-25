import math

import numpy as np
import pytest

from ketforge.errors import ValidationError
from ketforge.gates import Gate, controlled_matrix, is_unitary, library as lib


def make(name):
    return Gate(name, (0.37, -1.2, 2.5)[: lib.DEFINITIONS[name][1]])


@pytest.mark.parametrize("name", sorted(lib.DEFINITIONS))
def test_unitary_and_inverse(name):
    g = make(name)
    eye = np.eye(1 << g.num_qubits)
    np.testing.assert_allclose(g.matrix.conj().T @ g.matrix, eye, atol=1e-15)
    np.testing.assert_allclose(g.inverse().matrix @ g.matrix, eye, atol=1e-15)


@pytest.mark.parametrize("name", sorted(lib.DEFINITIONS))
def test_diagonal_flag_is_correct(name):
    m = make(name).matrix
    really_diagonal = np.count_nonzero(np.abs(m - np.diag(np.diag(m))) > 1e-12) == 0
    assert make(name).is_diagonal == really_diagonal


def test_rz_and_phase_differ_by_a_global_phase_only():
    t = 0.9
    np.testing.assert_allclose(Gate("rz", (t,)).matrix, np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)]))
    np.testing.assert_allclose(Gate("p", (t,)).matrix, np.diag([1, np.exp(1j * t)]))
    assert Gate("rz", (t,)) != Gate("p", (t,))
    # Once controlled, the difference is physical.
    crz, cp = controlled_matrix(Gate("rz", (t,)).matrix, 1), controlled_matrix(Gate("p", (t,)).matrix, 1)
    assert abs(np.trace(crz.conj().T @ cp)) / 4 < 1 - 1e-3


def test_controlled_matrix_puts_controls_on_low_bits():
    cx = controlled_matrix(lib.X, 1)
    # |control=1, target=0> is index 1 and must map to index 3.
    assert cx[3, 1] == 1 and cx[1, 3] == 1 and cx[0, 0] == 1 and cx[2, 2] == 1
    ccx = controlled_matrix(lib.X, 2)
    assert ccx[7, 3] == 1 and np.count_nonzero(np.diag(ccx) == 1) == 6


def test_named_two_qubit_matrices():
    np.testing.assert_allclose(lib.ISWAP[2, 1], 1j)
    np.testing.assert_allclose(lib.rzz(0.4), np.diag(np.exp([-0.2j, 0.2j, 0.2j, -0.2j])))
    np.testing.assert_allclose(lib.u3(math.pi / 2, 0, math.pi), lib.H, atol=1e-15)


@pytest.mark.parametrize("bad", [
    lambda: Gate("nope"), lambda: Gate("rx"), lambda: Gate("x", (1.0,)), lambda: Gate("rx", (math.nan,)),
    lambda: Gate("unitary"), lambda: Gate("unitary", matrix=[[1, 1], [0, 1]]),
    lambda: Gate("unitary", matrix=np.eye(3)), lambda: Gate("x", matrix=np.eye(2)),
    lambda: Gate("unitary", matrix=np.ones((2, 4))),
])
def test_invalid_gates_are_rejected(bad):
    with pytest.raises(ValidationError):
        bad()


def test_gate_is_immutable():
    g = Gate("x")
    with pytest.raises(AttributeError):
        g.name = "y"
    with pytest.raises(ValueError):
        g.matrix[0, 0] = 5


def test_is_unitary_rejects_non_finite():
    assert not is_unitary(np.array([[np.nan, 0], [0, 1]]))
