"""Level 2: invariants on random inputs, with Hypothesis."""
import math

import numpy as np
from hypothesis import given, strategies as st

import ketforge as kf
from ketforge import noise as nz
from ketforge.benchmarks.circuits import random_circuit

qubits = st.integers(1, 5)
seeds = st.integers(0, 2**31 - 1)
gates = st.integers(0, 40)
probability = st.floats(0, 1, allow_nan=False)


@given(qubits, gates, seeds)
def test_norm_is_preserved(n, g, seed):
    psi = kf.simulate(random_circuit(n, g, seed), backend="statevector").state
    assert abs(psi.norm() - 1) < 1e-12
    assert abs(psi.probabilities().sum() - 1) < 1e-12


@given(qubits, gates, seeds)
def test_inverse_restores_any_state(n, g, seed):
    c = random_circuit(n, g, seed)
    psi = kf.random_state(n, seed)
    np.testing.assert_allclose(psi.evolve(c).evolve(c.inverse()).data, psi.data, atol=1e-12)


@given(qubits, gates, seeds)
def test_evolution_is_linear(n, g, seed):
    c = random_circuit(n, g, seed)
    a, b = kf.random_state(n, seed), kf.random_state(n, seed + 1)
    mix = 0.6 * a.data + 0.8j * b.data
    scale = np.linalg.norm(mix)
    out = kf.StateVector(mix / scale).evolve(c).data * scale
    np.testing.assert_allclose(out, 0.6 * a.evolve(c).data + 0.8j * b.evolve(c).data, atol=1e-12)


@given(st.integers(2, 5), st.integers(0, 25), seeds, st.data())
def test_reduced_states_are_physical(n, g, seed, data):
    psi = kf.simulate(random_circuit(n, g, seed), backend="statevector").state
    keep = data.draw(st.lists(st.integers(0, n - 1), min_size=1, max_size=n - 1, unique=True))
    rho = kf.reduced_density_matrix(psi, keep)
    rho.check_valid(1e-12)
    s = kf.entanglement_entropy(psi, keep)
    assert -1e-12 <= s <= min(len(keep), n - len(keep)) + 1e-10


@given(probability, probability, st.floats(0.1, 100), st.floats(0.01, 2), st.floats(0, 50), seeds)
def test_channels_preserve_physicality(p, q, t1, ratio, t, seed):
    model = kf.NoiseModel()
    for ch in (nz.bit_flip(p), nz.phase_flip(q), nz.bit_phase_flip(p), nz.depolarizing(q), nz.amplitude_damping(p),
               nz.phase_damping(q), nz.thermal_relaxation(t1, ratio * t1, t, p)):
        total = sum(k.conj().T @ k for k in ch.kraus)
        assert np.max(np.abs(total - np.eye(2))) < 1e-10
        model.add_channel(ch)
    rho = kf.simulate(random_circuit(2, 5, seed), model, backend="density_matrix").state
    assert abs(rho.trace() - 1) < 1e-12
    assert rho.hermiticity_error() < 1e-12
    assert rho.min_eigenvalue() >= -1e-12


@given(st.integers(1, 6), seeds, st.integers(1, 500))
def test_counts_add_up_and_use_only_possible_outcomes(n, seed, shots):
    psi = kf.random_state(n, seed)
    counts = psi.sample(shots, seed)
    assert sum(counts.values()) == shots
    assert all(psi.probabilities()[int(k, 2)] > 0 for k in counts)


@given(seeds, seeds)
def test_fidelity_bounds_and_symmetry(s1, s2):
    a = kf.DensityMatrix.mixture([0.3, 0.7], [kf.random_state(2, s1), kf.random_state(2, s1 + 1)])
    b = kf.DensityMatrix.mixture([0.5, 0.5], [kf.random_state(2, s2), kf.random_state(2, s2 + 1)])
    f = kf.state_fidelity(a, b)
    assert -1e-12 <= f <= 1 + 1e-9
    assert math.isclose(f, kf.state_fidelity(b, a), abs_tol=1e-9)
    d = kf.observables.trace_distance(a, b)
    assert 1 - math.sqrt(min(f, 1)) <= d + 1e-7  # Fuchs-van de Graaf
    assert d <= math.sqrt(max(0, 1 - f)) + 1e-7


@given(st.integers(2, 5), st.integers(0, 25), seeds)
def test_untruncated_mps_equals_state_vector(n, g, seed):
    c = random_circuit(n, g, seed)
    a = kf.simulate(c, backend="statevector").state
    r = kf.simulate(c, backend="mps")
    np.testing.assert_allclose(r.state.to_statevector().data, a.data, atol=1e-11)
    assert r.state_exact and r.state.canonical_error() < 1e-11


@given(st.integers(1, 4), st.integers(0, 20), seeds)
def test_json_round_trip(n, g, seed):
    c = random_circuit(n, g, seed)
    assert kf.Circuit.from_json(c.to_json()) == c
