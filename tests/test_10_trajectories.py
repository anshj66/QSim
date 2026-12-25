"""Trajectory averages against exact density matrices. The two share no noise logic."""
import math

import numpy as np
import pytest
from scipy import stats

import ketforge as kf
from ketforge import noise as nz
from ketforge.backends import DensityMatrixBackend, TrajectoryBackend
from ketforge.benchmarks.circuits import brickwork, random_circuit

MODELS = {
    "bit_flip": nz.bit_flip(0.1), "phase_flip": nz.phase_flip(0.1), "bit_phase_flip": nz.bit_phase_flip(0.1),
    "depolarizing": nz.depolarizing(0.1), "amplitude_damping": nz.amplitude_damping(0.2),
    "phase_damping": nz.phase_damping(0.2), "thermal": nz.thermal_relaxation(50, 60, 10),
    "thermal_hot": nz.thermal_relaxation(50, 20, 10, 0.3), "depolarizing2": nz.depolarizing(0.15, 2),
}
OBS = ["IIZ", "ZZI", "XXI", "YIY"]


@pytest.mark.parametrize("kernels", ["numba", "numpy"])
@pytest.mark.parametrize("name", MODELS)
def test_expectations_agree_within_sampling_error(name, kernels):
    channel = MODELS[name]
    model = kf.NoiseModel().add_channel(channel, arity=channel.num_qubits)
    c = brickwork(3, 4, seed=2)
    exact = DensityMatrixBackend().run(c, model, observables=OBS).expectations
    count = 8000 if kernels == "numba" else 400
    r = TrajectoryBackend(kernels=kernels).run(c, model, seed=17, trajectories=count, observables=OBS)
    for o in OBS:
        # 5 sigma: about one false alarm in two million per comparison, and the seed is fixed.
        assert abs(r.expectations[o] - exact[o]) < 5 * r.expectation_errors[o] + 1e-12, o
    assert not r.exact and not r.state_exact
    assert r.sampling_error == max(r.expectation_errors.values())


def test_average_state_converges_to_the_density_matrix():
    model = kf.NoiseModel.uniform(nz.amplitude_damping(0.1), nz.depolarizing(0.05, 2))
    c = random_circuit(3, 20, seed=6, max_controls=1)
    exact = kf.simulate(c, model, backend="density_matrix").state
    distances = []
    for count in (500, 32000):
        r = TrajectoryBackend().run(c, model, seed=1, trajectories=count, return_density=True)
        assert abs(r.state.trace() - 1) < 1e-10
        distances.append(kf.observables.trace_distance(r.state, exact))
    assert distances[1] < 0.02
    assert distances[1] < distances[0] / 3  # 64 times more trajectories, 8 times smaller error


def test_reported_error_is_calibrated():
    """Across many seeds, deviations divided by the reported error follow a unit normal."""
    model = kf.NoiseModel().add_channel(nz.amplitude_damping(0.2))
    c = brickwork(2, 3, seed=1)
    exact = kf.simulate(c, model, backend="density_matrix", observables=["ZI"]).expectations["ZI"]
    z = []
    for seed in range(200):
        r = TrajectoryBackend().run(c, model, seed=seed, trajectories=400, observables=["ZI"])
        z.append((r.expectations["ZI"] - exact) / r.expectation_errors["ZI"])
    assert abs(np.mean(z)) < 5 / math.sqrt(200)
    assert 0.8 < np.std(z) < 1.2


def test_counts_follow_the_exact_distribution_with_readout_error():
    model = kf.NoiseModel.uniform(nz.depolarizing(0.05), nz.depolarizing(0.1, 2), nz.ReadoutError(0.03, 0.08))
    c = brickwork(3, 3, seed=5).measure_all()
    exact = kf.simulate(c, model, backend="density_matrix").probabilities
    shots = 20000
    counts = kf.simulate(c, model, shots=shots, seed=3, backend="trajectories").counts
    keys = sorted(exact)
    observed = np.array([counts.get(k, 0) for k in keys])
    expected = np.array([exact[k] for k in keys]) * shots
    assert observed.sum() == shots
    assert stats.chisquare(observed, expected * shots / expected.sum()).pvalue > 1e-6


def test_dynamic_noisy_circuit_agrees_with_exact_branches():
    model = kf.NoiseModel.uniform(nz.amplitude_damping(0.1), nz.depolarizing(0.05), nz.ReadoutError(0.05))
    c = kf.Circuit(3, 3).h(0).cx(0, 1).measure(0, 0)
    with c.when(0, 1):
        c.x(2)
    c.reset(1).h(1).measure(1, 1)
    c.if_else([0, 1], 3, kf.Circuit(3, 3).h(2), kf.Circuit(3, 3).ry(0.4, 2))
    c.while_loop(1, 1, kf.Circuit(3, 3).h(1).measure(1, 1), 30).measure(2, 2)
    exact = kf.simulate(c, model, backend="density_matrix").probabilities
    shots = 20000
    counts = kf.simulate(c, model, shots=shots, seed=11, backend="trajectories").counts
    for k, p in exact.items():
        assert abs(counts.get(k, 0) / shots - p) < 5 * math.sqrt(p * (1 - p) / shots) + 1e-4, k


def test_noiseless_trajectories_are_the_pure_state():
    c = random_circuit(4, 20, 1)
    psi = kf.simulate(c, backend="statevector").state
    r = TrajectoryBackend().run(c, seed=0, trajectories=3, observables=["ZIZI"], return_density=True)
    np.testing.assert_allclose(r.state.matrix, np.outer(psi.data, psi.data.conj()), atol=1e-13)
    assert r.expectations["ZIZI"] == pytest.approx(psi.expectation("ZIZI"))


def test_seed_reproducibility_and_batches():
    model = kf.NoiseModel().add_channel(nz.depolarizing(0.1))
    c = brickwork(6, 3)
    run = lambda s: TrajectoryBackend().run(c, model, seed=s, trajectories=3000, observables=["IIIIIZ"])
    a, b, other = run(5), run(5), run(6)
    assert a.metadata["batch_size"] < 3000  # several batches were used
    assert a.expectations == b.expectations and a.expectations != other.expectations
    assert a.seed == 5


def test_generic_kraus_selection_matches_reference_kernels():
    """Compiled and reference batched kernels must pick the same operators and states."""
    from ketforge.kernels import numba_kernels as nb, numpy_kernels as ref
    rng = np.random.default_rng(0)
    states = np.concatenate([kf.random_state(4, s).data for s in range(40)])
    two = nz.amplitude_damping(0.3).tensor(nz.amplitude_damping(0.5))
    for channel, qubits in [(nz.amplitude_damping(0.4), (2,)), (two, (3, 1)), (nz.thermal_relaxation(5, 3, 2, 0.2), (0,))]:
        u = rng.random(40)
        a, b = states.copy(), states.copy()
        ca = nb.batched_kraus(a, 16, qubits, channel.kraus, u)
        cb = ref.batched_kraus(b, 16, qubits, channel.kraus, u)
        np.testing.assert_array_equal(ca, cb)
        np.testing.assert_allclose(a, b, atol=1e-12)
        assert len(set(ca)) > 1
