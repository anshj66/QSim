"""Level 3: every kernel set against the Kronecker-product oracle."""
import itertools

import numpy as np
import pytest
from conftest import KERNELS

import ketforge as kf
from ketforge.benchmarks.circuits import random_circuit
from ketforge.circuit import GateOp
from ketforge.gates import Gate, library as lib
from ketforge.kernels import apply_gate, get_kernels
from ketforge.verification import circuit_unitary, oracle


def apply(kernels, state, name, targets, controls=(), params=()):
    out = state.copy()
    apply_gate(get_kernels(kernels), out, Gate(name, params), tuple(targets), tuple(controls))
    return out


@pytest.mark.parametrize("kernels", KERNELS)
@pytest.mark.parametrize("name", sorted(lib.DEFINITIONS))
def test_every_gate_on_every_qubit(kernels, name):
    n = 4
    width, n_params, _ = lib.DEFINITIONS[name]
    params = (0.37, -1.2, 2.5)[:n_params]
    psi = kf.random_state(n, 11).data
    for targets in itertools.permutations(range(n), width):
        op = GateOp(Gate(name, params), targets)
        expected = oracle.operation_matrix(op, n) @ psi
        np.testing.assert_allclose(apply(kernels, psi, name, targets, (), params), expected, atol=1e-14)


@pytest.mark.parametrize("kernels", KERNELS)
def test_cnot_for_all_control_target_pairs(kernels):
    n = 4
    for control, target in itertools.permutations(range(n), 2):
        for x in range(1 << n):
            out = apply(kernels, kf.basis_state(n, x).data, "x", (target,), (control,))
            y = x ^ (1 << target) if (x >> control) & 1 else x
            assert out[y] == 1 and np.count_nonzero(out) == 1


@pytest.mark.parametrize("kernels", KERNELS)
@pytest.mark.parametrize("name", ["x", "h", "z", "p", "ry"])
def test_multiple_controls(kernels, name):
    n = 5
    params = (0.8,) if lib.DEFINITIONS[name][1] else ()
    psi = kf.random_state(n, 5).data
    for k in (1, 2, 3, 4):
        for qubits in itertools.islice(itertools.permutations(range(n), k + 1), 0, None, 7):
            op = GateOp(Gate(name, params), qubits[:1], qubits[1:])
            np.testing.assert_allclose(apply(kernels, psi, name, qubits[:1], qubits[1:], params),
                                       oracle.operation_matrix(op, n) @ psi, atol=1e-14)


@pytest.mark.parametrize("kernels", KERNELS)
def test_random_circuits_against_oracle(kernels):
    for seed in range(25):
        c = random_circuit(5, 20, seed)
        np.testing.assert_allclose(circuit_unitary(c, kernels), oracle.circuit_unitary(c), atol=1e-13)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_parallel_and_chunked_paths(dtype):
    """States above the parallel threshold, where gates are split into chunks."""
    n = 17
    nb, ref = get_kernels("numba"), get_kernels("numpy")
    assert 1 << n >= nb.PARALLEL_THRESHOLD
    psi = kf.random_state(n, 2, dtype).data
    u2, u3 = kf.random_unitary(4, 1), kf.random_unitary(8, 2)
    tolerance = 1e-13 if dtype == np.complex128 else 1e-6
    cases = [("apply_matrix", (kf.random_unitary(2, 3), (q,), c)) for q in (0, 3, 4, 13, 16) for c in ((), (1,), (15, 2))]
    cases += [("apply_matrix", (u2, t, ())) for t in ((0, 1), (16, 0), (7, 12))]
    cases += [("apply_matrix", (u3, (16, 0, 8), (3,)))]
    cases += [("apply_x", (q, c)) for q in (0, 5, 16) for c in ((), (2,), (14, 1))]
    cases += [("apply_swap", (0, 16, ())), ("apply_swap", (9, 3, (12,)))]
    cases += [("apply_diagonal", (np.exp(1j * np.arange(4)), (16, 2), (5,)))]
    for name, args in cases:
        if name == "apply_matrix" and args[1][0] in args[2]:
            continue
        a, b = psi.copy(), psi.copy()
        getattr(nb, name)(a, *args)
        getattr(ref, name)(b, *args)
        assert np.max(np.abs(a - b)) < tolerance, (name, args[1:])


@pytest.mark.parametrize("kernels", ["numpy", "numba"])
def test_batched_states_evolve_independently(kernels):
    """Several states stored back to back, including a count that is not a power of two."""
    k, n, count = get_kernels(kernels), 3, 5
    states = [kf.random_state(n, s).data for s in range(count)]
    flat = np.concatenate(states)
    c = random_circuit(n, 12, seed=4)
    for op in c.operations:
        apply_gate(k, flat, op.gate, op.targets, op.controls)
    u = oracle.circuit_unitary(c)
    for i, s in enumerate(states):
        np.testing.assert_allclose(flat[i * 8:(i + 1) * 8], u @ s, atol=1e-13)


@pytest.mark.parametrize("kernels", KERNELS)
def test_reductions(kernels):
    k = get_kernels(kernels)
    psi = kf.random_state(5, 8).data
    assert k.norm_squared(psi) == pytest.approx(1)
    for q in range(5):
        p1 = sum(abs(a) ** 2 for x, a in enumerate(psi) if (x >> q) & 1)
        assert k.probability_one(psi, q) == pytest.approx(p1)
        for outcome, p in ((0, 1 - p1), (1, p1)):
            out = psi.copy()
            k.collapse(out, q, outcome, 1 / np.sqrt(p))
            expected = np.array([a if (x >> q) & 1 == outcome else 0 for x, a in enumerate(psi)]) / np.sqrt(p)
            np.testing.assert_allclose(out, expected, atol=1e-14)


def test_hxh_is_z():
    np.testing.assert_allclose(circuit_unitary(kf.Circuit(1).h(0).x(0).h(0)), lib.Z, atol=1e-15)
