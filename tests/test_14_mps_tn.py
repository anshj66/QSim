import math

import numpy as np
import pytest
from scipy import stats

import ketforge as kf
from ketforge import noise as nz
from ketforge.backends import MatrixProductState, MPSBackend
from ketforge.backends.tensor_network import TensorNetwork, amplitude, light_cone, pauli_expectation
from ketforge.benchmarks.circuits import brickwork, ghz, hardware_efficient, ising_trotter, random_circuit
from ketforge.errors import UnsupportedError, ValidationError


def dense(circuit):
    return kf.simulate(circuit, backend="statevector").state


# --- exactness --------------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
def test_random_circuits_untruncated(seed):
    c = random_circuit(6, 30, seed)
    r = MPSBackend().run(c)
    np.testing.assert_allclose(r.state.to_statevector().data, dense(c).data, atol=1e-11)
    assert r.exact and r.truncation_error == 0


def test_distant_and_reversed_qubits():
    for a, b in [(0, 5), (5, 0), (4, 1), (2, 3), (3, 2)]:
        c = random_circuit(6, 8, 1).cx(a, b).iswap(a, b).crz(0.7, b, a)
        np.testing.assert_allclose(MPSBackend().run(c).state.to_statevector().data, dense(c).data, atol=1e-12)
    c = random_circuit(6, 6, 2).ccx(5, 0, 3).cswap(2, 4, 1)
    np.testing.assert_allclose(MPSBackend().run(c).state.to_statevector().data, dense(c).data, atol=1e-12)


def test_ghz_has_bond_dimension_two_at_any_size():
    r = MPSBackend().run(ghz(80), shots=300, seed=1, observables=[
        kf.PauliString.from_dict(80, {0: "Z", 79: "Z"}), kf.PauliString.from_dict(80, {40: "Z"}), kf.PauliString("X" * 80)])
    assert r.metadata["max_bond_dimension"] == 2 and r.state_exact
    assert set(r.counts) == {"0" * 80, "1" * 80}
    assert list(r.expectations.values()) == pytest.approx([1, 0, 1], abs=1e-12)
    assert r.state.entanglement_entropy(39) == pytest.approx(1)


def test_w_state():
    n = 12
    w = MatrixProductState.from_statevector(kf.w_state(n))
    assert w.max_bond_dimension == 2
    assert w.entanglement_entropy(5) == pytest.approx(1.0)
    c = kf.Circuit(n).x(0)  # standard cascade that spreads one excitation
    for k in range(n - 1):
        c.cry(2 * math.acos(math.sqrt(1 / (n - k))), k, k + 1).cx(k + 1, k)
    r = MPSBackend().run(c)
    assert r.state.to_statevector().fidelity(kf.w_state(n)) == pytest.approx(1)
    assert r.metadata["max_bond_dimension"] == 2


def test_canonical_form_and_norm():
    c = random_circuit(7, 40, 5)
    m = MPSBackend().run(c).state
    assert m.canonical_error() < 1e-12
    assert m.norm() == pytest.approx(1)
    assert max(m.bond_dimensions) <= 8


def test_expectations_amplitudes_and_entropy_match_dense():
    c = random_circuit(6, 40, 8)
    m, psi = MPSBackend().run(c).state, dense(c)
    for label in ("ZIIIII", "IIXYZI", "XXXXXX", "YIIIIY", "IIIIII"):
        assert m.expectation(label) == pytest.approx(psi.expectation(label), abs=1e-12)
    a = np.array([[1, 2 - 1j], [2 + 1j, -3]])
    for o in (kf.MatrixObservable(a, [4]), kf.MatrixObservable(np.kron(a, a), [5, 1])):
        assert m.expectation(o) == pytest.approx(psi.expectation(o), abs=1e-12)
    for i in (0, 17, 63):
        assert m.amplitude(i) == pytest.approx(psi.amplitude(i), abs=1e-12)
    for cut in range(5):
        assert m.entanglement_entropy(cut) == pytest.approx(kf.entanglement_entropy(psi, list(range(cut + 1))), abs=1e-10)


def test_from_statevector_round_trip():
    psi = kf.random_state(7, 3)
    np.testing.assert_allclose(MatrixProductState.from_statevector(psi).to_statevector().data, psi.data, atol=1e-13)


def test_sampling_distribution():
    c = brickwork(4, 4, seed=1)
    shots = 20000
    counts = MPSBackend().run(c, shots=shots, seed=4).counts
    p = dense(c).probabilities()
    observed = np.array([counts.get(format(i, "04b"), 0) for i in range(16)])
    assert stats.chisquare(observed, p * shots / p.sum()).pvalue > 1e-6


# --- truncation -------------------------------------------------------------

@pytest.mark.parametrize("max_bond", [4, 8, 12, 16])
def test_truncation_is_reported_and_bounded(max_bond):
    c = brickwork(10, 10, seed=3)
    r = MPSBackend(max_bond=max_bond).run(c)
    psi = dense(c)
    approx = r.state.to_statevector()
    assert not r.exact and not r.state_exact and r.truncation_error > 0
    assert "truncated" in r.accuracy
    assert r.metadata["max_bond_dimension"] <= max_bond
    fidelity = psi.fidelity(approx)
    # The rigorous bound must hold. The product estimate should be close.
    distance = math.sqrt(max(0, 2 - 2 * math.sqrt(fidelity)))
    assert distance <= r.metadata["state_error_bound"] + 1e-9
    assert fidelity == pytest.approx(r.metadata["fidelity_estimate"], abs=0.15)


def test_error_shrinks_with_bond_dimension():
    c = brickwork(10, 8, seed=1)
    psi = dense(c)
    infidelity = [1 - psi.fidelity(MPSBackend(max_bond=b).run(c).state.to_statevector()) for b in (2, 6, 12, 32)]
    assert all(x > y for x, y in zip(infidelity, infidelity[1:]))
    assert infidelity[-1] < 1e-12


def test_cutoff_on_a_weakly_entangled_circuit():
    c = ising_trotter(14, 8, dt=0.05)
    exact, loose = MPSBackend().run(c), MPSBackend(cutoff=1e-8).run(c)
    assert loose.metadata["max_bond_dimension"] < exact.metadata["max_bond_dimension"]
    f = exact.state.to_statevector().fidelity(loose.state.to_statevector())
    assert 1 - f < 1e-5
    assert loose.truncation_error > 0 and not loose.state_exact


def test_observable_error_respects_the_bound():
    c = brickwork(9, 8, seed=6)
    r = MPSBackend(max_bond=10).run(c, observables=["IIIIZIIII"])
    exact = dense(c).expectation("IIIIZIIII")
    assert abs(r.expectations["IIIIZIIII"] - exact) <= 2 * r.metadata["state_error_bound"]


# --- noise and dynamic circuits ----------------------------------------------

def test_noisy_mps_trajectories_match_density_matrix():
    model = kf.NoiseModel.uniform(nz.amplitude_damping(0.1), nz.depolarizing(0.05), nz.ReadoutError(0.02))
    c = brickwork(4, 3, seed=2)
    obs = ["IIIZ", "ZZII", "IXXI"]
    exact = kf.simulate(c, model, backend="density_matrix", observables=obs).expectations
    r = MPSBackend().run(c, model, seed=1, trajectories=1500, observables=obs)
    for o in obs:
        assert abs(r.expectations[o] - exact[o]) < 5 * r.expectation_errors[o]
    assert not r.state_exact and r.truncation_error == 0


def test_dynamic_circuit():
    c = kf.Circuit(3, 3).h(0).cx(0, 2).measure(0, 0)
    with c.when(0, 1):
        c.x(1)
    c.reset(2).measure([1, 2], [1, 2])
    counts = MPSBackend().run(c, shots=600, seed=2).counts
    assert set(counts) == {"000", "011"}


def test_unsupported_requests_are_explained():
    b = MPSBackend()
    assert not b.supports(kf.Circuit(2).cx(0, 1), kf.NoiseModel().add_channel(nz.depolarizing(0.1, 2)))
    c = kf.Circuit(1, 1).measure(0, 0).if_else(0, 1, kf.Circuit(1, 1).x(0))
    with pytest.raises(UnsupportedError):
        b.run(c)
    for bad in ({"max_bond": 0}, {"cutoff": -1}, {"cutoff": 1.5}):
        with pytest.raises(ValidationError):
            MPSBackend(**bad)


# --- general contraction ------------------------------------------------------

def test_tensor_network_state_and_amplitudes():
    for seed in range(6):
        c = random_circuit(5, 18, seed)
        psi = dense(c)
        np.testing.assert_allclose(kf.simulate(c, backend="tensor_network").state.data, psi.data, atol=1e-12)
        for i in (0, 11, 31):
            assert amplitude(c, i) == pytest.approx(psi.amplitude(i), abs=1e-12)


def test_wide_shallow_circuit_expectation():
    """40 qubits: far beyond a state vector, easy for a light cone plus contraction."""
    c = brickwork(40, 3, seed=5)
    p = kf.PauliString.from_dict(40, {20: "Z"})
    cone, active = light_cone(c, p.support)
    assert len(active) <= 7 and len(cone) < len(c)
    value = pauli_expectation(c, p)
    assert value == pytest.approx(MPSBackend().run(c, observables=[p]).expectations[p.label], abs=1e-12)


def test_light_cone_preserves_local_expectations():
    c = hardware_efficient(6, 2, seed=1)
    for q in range(6):
        p = kf.PauliString.from_dict(6, {q: "Z"})
        cone, _ = light_cone(c, [q])
        assert dense(cone).expectation(p) == pytest.approx(dense(c).expectation(p), abs=1e-13)
        assert pauli_expectation(c, p) == pytest.approx(dense(c).expectation(p), abs=1e-12)


def test_hand_built_network():
    a, b, c = np.random.default_rng(0).normal(size=(3, 2, 2))
    t = TensorNetwork()
    i, j, k = t.new_index(), t.new_index(), t.new_index()
    t.add(a, (i, j)), t.add(b, (j, k)), t.add(c, (k, i))
    assert t.contract() == pytest.approx(np.trace(a @ b @ c))
    path, cost = t.greedy_path(())
    assert len(path) == 2 and cost["flops"] == 8 + 4
