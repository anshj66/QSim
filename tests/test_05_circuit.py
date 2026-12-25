import math

import numpy as np
import pytest

import ketforge as kf
from ketforge.benchmarks.circuits import random_circuit
from ketforge.circuit import qasm, serialize
from ketforge.errors import CircuitError
from ketforge.verification import circuit_unitary, equivalent, oracle


def test_registers_and_allocation():
    c = kf.Circuit()
    a = c.add_qubits(2, "a")
    b = c.add_qubits(3, "b")
    m = c.add_clbits(2, "m")
    assert (c.num_qubits, c.num_clbits) == (5, 2)
    assert list(a) == [0, 1] and b[0] == 2 and b[-1] == 4 and b[1:] == [3, 4]
    c.h(a).cx(a[0], b[2]).measure(a, m)
    assert c.count_ops() == {"h": 2, "cx": 1, "measure": 2}
    with pytest.raises(CircuitError):
        c.add_qubits(1, "a")
    with pytest.raises(IndexError):
        b[3]


@pytest.mark.parametrize("bad", [
    lambda c: c.x(3), lambda c: c.x(-1), lambda c: c.cx(0, 0), lambda c: c.cx(0, 5), lambda c: c.swap(1, 1),
    lambda c: c.ccx(0, 1, 1), lambda c: c.x(1.5), lambda c: c.x(True), lambda c: c.measure(0, 9),
    lambda c: c.unitary(np.eye(4), [0]), lambda c: c.gate("swap", [0]), lambda c: c.rx(math.inf, 0),
    lambda c: c.measure([0, 1], [0]), lambda c: c.make_condition(0, 2), lambda c: c.make_condition([], 0),
])
def test_invalid_operations_are_rejected(bad):
    c = kf.Circuit(3, 2)
    with pytest.raises(ValueError):  # every ketforge validation error is a ValueError
        bad(c)
    assert len(c) == 0


def test_depth_and_counts():
    c = kf.Circuit(3).h(0).h(1).cx(0, 1).barrier().x(2)
    assert c.depth() == 3  # the barrier pushes x after the cx
    assert kf.Circuit(3).h(0).h(1).cx(0, 1).x(2).depth() == 2
    assert c.num_gates == 4 and c.num_multi_qubit_gates() == 1


def test_inverse_returns_to_start():
    for seed in range(10):
        c = random_circuit(4, 25, seed)
        full = c.copy().compose(c.inverse())
        psi = kf.simulate(full, backend="statevector").state
        assert abs(psi.amplitude("0000") - 1) < 1e-12
    with pytest.raises(CircuitError):
        kf.Circuit(1, 1).measure(0, 0).inverse()


def test_compose_remaps_qubits():
    bell = kf.Circuit(2).h(0).cx(0, 1)
    c = kf.Circuit(4).compose(bell, [3, 1])
    direct = kf.Circuit(4).h(3).cx(3, 1)
    assert c == direct
    with pytest.raises(CircuitError):
        kf.Circuit(4).compose(bell, [0])
    with pytest.raises(CircuitError):
        kf.Circuit(4).compose(bell, [0, 0])


def test_controlled_circuit_is_block_diagonal():
    c = random_circuit(3, 8, seed=2)
    u = oracle.circuit_unitary(c)
    cu = circuit_unitary(c.controlled())
    np.testing.assert_allclose(cu[:8, :8], np.eye(8), atol=1e-13)
    np.testing.assert_allclose(cu[8:, 8:], u, atol=1e-13)
    np.testing.assert_allclose(cu[:8, 8:], 0, atol=1e-13)


def test_repeat_and_for_loop():
    step = kf.Circuit(2).rx(0.3, 0).cx(0, 1)
    assert step.repeat(3) == kf.Circuit(2).for_loop(3, step)
    ramp = kf.Circuit(1).for_loop(3, lambda i: kf.Circuit(1).rz(float(i), 0))
    assert equivalent(ramp, kf.Circuit(1).rz(3.0, 0))


def test_json_round_trip():
    c = random_circuit(4, 30, seed=9)
    c.metadata["note"] = "round trip"
    assert kf.Circuit.from_json(c.to_json()) == c
    d = kf.Circuit(3, 3).h(0).measure(0, 0).reset(1).barrier(0, 2)
    with d.when([0, 1], 1):
        d.x(2)
    d.if_else(0, 1, kf.Circuit(3, 3).x(1), kf.Circuit(3, 3).z(1))
    d.while_loop(0, 1, kf.Circuit(3, 3).h(0).measure(0, 0), max_iterations=5)
    back = kf.Circuit.from_json(d.to_json())
    assert back == d and back.registers == d.registers


@pytest.mark.parametrize("text", ["{", "{}", '{"format": "ketforge-circuit", "version": 9}'])
def test_bad_json(text):
    with pytest.raises(CircuitError):
        kf.Circuit.from_json(text)


def test_json_import_validates_indices():
    d = serialize.to_dict(kf.Circuit(2).cx(0, 1))
    d["operations"][0]["targets"] = [7]
    with pytest.raises(CircuitError):
        serialize.from_dict(d)


def test_qasm_round_trip():
    c = kf.Circuit(3, 3).h(0).cx(0, 1).ccx(0, 1, 2).rz(0.25, 1).cp(math.pi / 8, 0, 2).u(0.1, 0.2, 0.3, 1)
    c.swap(0, 2).cswap(0, 1, 2).barrier().measure([0, 1, 2], [2, 1, 0])
    back = qasm.loads(qasm.dumps(c))
    assert back.operations == c.operations


def test_qasm_import_features():
    text = """
    OPENQASM 2.0; include "qelib1.inc";
    qreg q[2]; qreg r[1]; creg c[2]; // comment
    gate mine(a,b) x,y { rx(a/2) x; cx x,y; rz(-b*pi) y; }
    h q; mine(pi/2, 0.5) q[0],r[0];
    measure q -> c; if (c==3) x r[0];
    """
    c = qasm.loads(text)
    expected = kf.Circuit(3, 2).h([0, 1]).rx(math.pi / 4, 0).cx(0, 2).rz(-0.5 * math.pi, 2).measure([0, 1], [0, 1])
    with expected.when([0, 1], 3):
        expected.x(2)
    assert c.operations == expected.operations


@pytest.mark.parametrize("body", ["foo q[0];", "x p[0];", "rx(__import__('os')) q[0];", "opaque g q;"])
def test_qasm_rejects_unknown_or_unsafe_input(body):
    with pytest.raises(CircuitError):
        qasm.loads("OPENQASM 2.0; qreg q[1]; " + body)


def test_drawing_mentions_every_gate():
    text = kf.Circuit(2, 1).h(0).cx(0, 1).rz(0.5, 1).measure(1, 0).draw()
    for piece in ("H", "RZ", "M", "q0", "q1"):
        assert piece in text
