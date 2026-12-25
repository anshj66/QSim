import math

import numpy as np
import pytest
from hypothesis import given, strategies as st

import ketforge as kf
from ketforge.benchmarks.circuits import brickwork, qaoa_ring, qft, random_circuit, random_pairs
from ketforge.errors import UnsupportedError, ValidationError
from ketforge.optimization import commutes, fuse_blocks, merge_single_qubit_runs, optimize
from ketforge.routing import CouplingMap, decompose_wide_gates, respects, route, swaps_to_cx
from ketforge.verification import equivalent, equivalent_after_routing, oracle, phase_overlap

names = lambda c: [op.name for op in c.operations]


# --- specific rewrites --------------------------------------------------------

@pytest.mark.parametrize("build,expected", [
    (lambda c: c.h(0).h(0), []),
    (lambda c: c.cx(0, 1).cx(0, 1), []),
    (lambda c: c.s(0).sdg(0), []),
    (lambda c: c.t(0).t(0), ["s"]),
    (lambda c: c.s(0).s(0), ["z"]),
    (lambda c: c.rx(0.3, 0).rx(0.4, 0), ["rx"]),
    (lambda c: c.rz(0.3, 0).rz(-0.3, 0), []),
    (lambda c: c.cz(0, 1).cz(1, 0), []),
    (lambda c: c.swap(0, 1).swap(1, 0), []),
    (lambda c: c.rzz(0.2, 0, 1).rzz(0.3, 1, 0), ["rzz"]),
    (lambda c: c.id(0).rx(0.0, 1).rz(2 * math.pi, 0), []),
    (lambda c: c.h(1).cx(0, 1).h(1), ["cz"]),
    (lambda c: c.h(0).cz(0, 1).h(0), ["cx"]),
    (lambda c: c.z(0).cx(0, 1).z(0), ["cx"]),         # Z commutes with the control
    (lambda c: c.x(1).cx(0, 1).x(1), ["cx"]),         # X commutes with the target
    (lambda c: c.rz(0.2, 0).cx(0, 1).rz(0.3, 0), ["rz", "cx"]),
    (lambda c: c.x(0).cx(0, 1).x(0), ["x", "cx", "x"]),  # must stay
    (lambda c: c.h(0).barrier().h(0), ["h", "barrier", "h"]),
    (lambda c: c.h(0).h(1).h(0), ["h"]),
])
def test_rewrites(build, expected):
    c = build(kf.Circuit(2))
    o = optimize(c)
    assert names(o) == expected
    assert equivalent(c, o)


def test_two_pi_rotations_are_kept_under_a_control():
    c = kf.Circuit(2).crz(2 * math.pi, 0, 1)
    assert names(optimize(c)) == ["crz"]  # this is Z on the control, not the identity
    assert names(optimize(kf.Circuit(2).crz(4 * math.pi, 0, 1))) == []
    c = kf.Circuit(2).crz(math.pi, 0, 1).crz(math.pi, 0, 1)
    assert equivalent(c, optimize(c)) and len(optimize(c)) == 1


def test_circuit_followed_by_its_inverse_vanishes():
    for seed in range(8):
        c = random_circuit(4, 25, seed)
        assert len(optimize(c.copy().compose(c.inverse()), level=1)) == 0


def test_measurement_and_conditions_are_barriers():
    c = kf.Circuit(2, 2).h(0).measure(0, 0).h(0)
    with c.when(0):
        c.x(1)
    c.x(1)
    assert names(optimize(c, 3)) == ["h", "measure", "h", "x", "x"]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_random_circuits_stay_equivalent_and_never_grow(level):
    for seed in range(25):
        c = random_circuit(4, 40, seed)
        o = optimize(c, level)
        assert abs(phase_overlap(oracle.circuit_unitary(c), oracle.circuit_unitary(o)) - 1) < 1e-10
        assert o.num_gates <= c.num_gates


@given(st.lists(st.tuples(st.sampled_from(["h", "x", "z", "s", "t", "cx", "cz", "rz", "rx", "swap"]),
                          st.permutations([0, 1, 2]), st.sampled_from([0.0, math.pi / 2, math.pi, -math.pi, 0.3])),
                max_size=30))
def test_structured_circuits_stay_equivalent(gates):
    c = kf.Circuit(3)
    for name, q, angle in gates:
        if name in ("cx", "cz", "swap"):
            getattr(c, name)(q[0], q[1])
        elif name in ("rx", "rz"):
            getattr(c, name)(angle, q[0])
        else:
            getattr(c, name)(q[0])
    for level in (1, 2, 3):
        o = optimize(c, level)
        assert equivalent(c, o) and len(o) <= len(c)


def test_commutation_against_matrices():
    for seed in range(60):
        a, b = random_circuit(3, 2, seed).operations
        ma, mb = oracle.operation_matrix(a, 3), oracle.operation_matrix(b, 3)
        assert commutes(a, b) == (np.max(np.abs(ma @ mb - mb @ ma)) < 1e-10)


def test_single_qubit_runs_become_one_gate():
    c = kf.Circuit(2).h(0).t(0).rx(0.3, 0).x(1).cx(0, 1).s(1).h(1).sx(1)
    o = merge_single_qubit_runs(c)
    assert names(o) == ["u", "x", "cx", "u"] and equivalent(c, o)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_block_fusion(k):
    for c in (random_circuit(5, 50, 3), brickwork(6, 5, 1), qft(5), random_pairs(6, 4, 2)):
        f = fuse_blocks(c, k)
        assert abs(phase_overlap(oracle.circuit_unitary(c), oracle.circuit_unitary(f)) - 1) < 1e-11
        assert len(f) <= len(c)
        widest = max(len(op.qubits) for op in c.operations)  # wider gates pass through unfused
        assert all(len(op.qubits) <= max(k, widest) for op in f.operations)
    assert len(fuse_blocks(brickwork(6, 5, 1), 4)) < len(brickwork(6, 5, 1)) / 4


def test_fusion_respects_measurement_order():
    c = kf.Circuit(2, 1).h(0).measure(0, 0).h(0).cx(0, 1)
    assert names(fuse_blocks(c, 2)) == ["h", "measure", "unitary"]


# --- routing --------------------------------------------------------------------

MAPS = [CouplingMap.line(6), CouplingMap.ring(6), CouplingMap.grid(2, 3), CouplingMap.star(6)]


@pytest.mark.parametrize("coupling", MAPS, ids=["line", "ring", "grid", "star"])
def test_routing_respects_connectivity_and_semantics(coupling):
    for seed in range(5):
        c = random_circuit(6, 25, seed, max_controls=1)
        c.operations = [op for op in c.operations if len(op.qubits) <= 2 or op.name == "cswap"]
        r = route(c, coupling, seed=seed)
        assert respects(r.circuit, coupling)
        assert equivalent_after_routing(c, r.circuit, r.initial_layout, r.final_layout)
        assert r.circuit.count_ops().get("swap", 0) >= r.swaps_added


def test_connected_circuits_need_no_swaps():
    c = brickwork(6, 5)
    r = route(c, CouplingMap.line(6), seed=1)
    assert r.swaps_added == 0
    r = route(qaoa_ring(6), CouplingMap.ring(6), seed=1, trials=20)
    assert r.swaps_added <= 3


def test_smaller_circuit_on_a_larger_device():
    c = qft(4, seed=1)
    coupling = CouplingMap.grid(2, 3)
    r = route(c, coupling, seed=0)
    padded = kf.Circuit(6).compose(c, range(4))
    assert equivalent_after_routing(padded, r.circuit, r.initial_layout, r.final_layout)
    assert respects(r.circuit, coupling)


def test_measurements_follow_their_qubits():
    c = kf.Circuit(5, 5).x(0).x(3).cx(0, 4).cx(3, 1).cx(0, 2).measure_all()
    exact = kf.simulate(c, backend="statevector").probabilities
    r = route(c, CouplingMap.line(5), seed=2)
    assert kf.simulate(r.circuit, backend="statevector").probabilities == pytest.approx(exact)


def test_fixed_layout_and_swap_decomposition():
    c = kf.Circuit(3).cx(0, 2).cx(0, 1)
    r = route(c, CouplingMap.line(3), initial_layout=[0, 1, 2])
    assert r.initial_layout == (0, 1, 2) and r.swaps_added >= 1
    s = swaps_to_cx(r.circuit)
    assert "swap" not in s.count_ops() and equivalent(s, r.circuit)


def test_decompositions():
    for c in (kf.Circuit(3).ccx(0, 1, 2), kf.Circuit(3).ccx(2, 0, 1), kf.Circuit(3).mcz([0, 2], 1), kf.Circuit(3).cswap(1, 0, 2)):
        d = decompose_wide_gates(c)
        assert all(len(op.qubits) <= 2 for op in d.operations) and equivalent(c, d)


def test_invalid_routing_requests():
    with pytest.raises(ValidationError):
        route(kf.Circuit(4).cx(0, 1), CouplingMap.line(3))
    with pytest.raises(ValidationError):
        CouplingMap(4, [(0, 1), (2, 3)])
    with pytest.raises(UnsupportedError):
        route(kf.Circuit(4).mcx([0, 1, 2], 3), CouplingMap.line(4))
    with pytest.raises(ValidationError):
        route(kf.Circuit(2).cx(0, 1), CouplingMap.line(3), initial_layout=[1, 1])
