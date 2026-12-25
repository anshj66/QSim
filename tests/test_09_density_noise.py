import math

import numpy as np
import pytest
from conftest import KERNELS

import ketforge as kf
from ketforge import noise as nz
from ketforge.backends import DensityMatrixBackend
from ketforge.benchmarks.circuits import brickwork, random_circuit
from ketforge.errors import ChannelError
from ketforge.gates.library import I2, X, Y, Z
from ketforge.verification import oracle

CHANNELS = {
    "bit_flip": nz.bit_flip(0.13), "phase_flip": nz.phase_flip(0.2), "bit_phase_flip": nz.bit_phase_flip(0.07),
    "depolarizing": nz.depolarizing(0.15), "amplitude_damping": nz.amplitude_damping(0.3),
    "phase_damping": nz.phase_damping(0.25), "thermal": nz.thermal_relaxation(50.0, 70.0, 12.0),
    "thermal_hot": nz.thermal_relaxation(50.0, 30.0, 12.0, 0.2), "depolarizing2": nz.depolarizing(0.1, 2),
}


def bloch(rho):
    return np.array([np.trace(m @ rho).real for m in (X, Y, Z)])


def from_bloch(r):
    return (I2 + r[0] * X + r[1] * Y + r[2] * Z) / 2


R0 = np.array([0.3, -0.5, 0.6])


# --- channels --------------------------------------------------------------

@pytest.mark.parametrize("name", CHANNELS)
def test_kraus_completeness_and_positivity(name):
    c = CHANNELS[name]
    total = sum(k.conj().T @ k for k in c.kraus)
    np.testing.assert_allclose(total, np.eye(len(total)), atol=1e-12)
    w = np.linalg.eigvalsh(c.choi())
    assert w[0] > -1e-12
    assert w.sum() == pytest.approx(1 << c.num_qubits)


@pytest.mark.parametrize("channel,scale,shift", [
    (nz.bit_flip(0.13), (1, 0.74, 0.74), 0), (nz.phase_flip(0.2), (0.6, 0.6, 1), 0),
    (nz.bit_phase_flip(0.07), (0.86, 1, 0.86), 0), (nz.depolarizing(0.15), (0.8, 0.8, 0.8), 0),
    (nz.amplitude_damping(0.3), (math.sqrt(0.7), math.sqrt(0.7), 0.7), 0.3),
    (nz.phase_damping(0.36), (0.8, 0.8, 1), 0),
])
def test_closed_form_bloch_action(channel, scale, shift):
    expected = np.array(scale) * R0 + [0, 0, shift]
    np.testing.assert_allclose(bloch(channel.apply(from_bloch(R0))), expected, atol=1e-13)


def test_thermal_relaxation_decay_laws():
    t1, t2, t = 50.0, 70.0, 12.0
    c = nz.thermal_relaxation(t1, t2, t)
    r = bloch(c.apply(from_bloch(R0)))
    np.testing.assert_allclose(r[:2], R0[:2] * math.exp(-t / t2), atol=1e-13)
    assert (1 - r[2]) / 2 == pytest.approx((1 - R0[2]) / 2 * math.exp(-t / t1))
    hot = nz.thermal_relaxation(t1, t2, 1e6, excited_population=0.2)
    assert (1 - bloch(hot.apply(from_bloch(R0)))[2]) / 2 == pytest.approx(0.2)


def test_thermal_relaxation_composes_in_time():
    one, two = nz.thermal_relaxation(40, 60, 5), nz.thermal_relaxation(40, 60, 10)
    np.testing.assert_allclose(one.compose(one).superoperator(), two.superoperator(), atol=1e-12)


@pytest.mark.parametrize("bad", [
    lambda: nz.bit_flip(-0.1), lambda: nz.bit_flip(1.1), lambda: nz.depolarizing(math.nan),
    lambda: nz.thermal_relaxation(10, 20.1, 1), lambda: nz.thermal_relaxation(10, 5, -1),
    lambda: nz.thermal_relaxation(0, 5, 1), lambda: nz.KrausChannel([0.5 * I2]), lambda: nz.KrausChannel([]),
    lambda: nz.KrausChannel([np.eye(3)]), lambda: nz.KrausChannel([I2, np.eye(4)]), lambda: nz.ReadoutError(1.2),
])
def test_invalid_channels(bad):
    with pytest.raises(ChannelError):
        bad()


def test_t2_equal_to_twice_t1_is_allowed():
    nz.thermal_relaxation(10, 20, 3)


def test_depolarizing_is_not_the_replacement_convention():
    p = 0.3
    rho = np.diag([1.0, 0.0])
    ours = nz.depolarizing(p).apply(rho)
    replaced = (1 - p) * rho + p * np.eye(2) / 2
    assert not np.allclose(ours, replaced)
    np.testing.assert_allclose(ours, nz.KrausChannel([math.sqrt(1 - p) * I2] + [math.sqrt(p / 3) * m for m in (X, Y, Z)]).apply(rho))
    # Replacing with probability 4p/3 gives the same map.
    q = 4 * p / 3
    np.testing.assert_allclose(ours, (1 - q) * rho + q * np.eye(2) / 2, atol=1e-14)


def test_channel_fidelities():
    p = 0.12
    c = nz.depolarizing(p)
    assert c.process_fidelity() == pytest.approx(1 - p)
    assert c.average_gate_fidelity() == pytest.approx(1 - 2 * p / 3)
    # Average gate fidelity against a direct average over random states.
    c = nz.amplitude_damping(0.3)
    samples = []
    for s in range(3000):
        psi = kf.random_state(1, s).data
        samples.append(np.vdot(psi, c.apply(np.outer(psi, psi.conj())) @ psi).real)
    assert np.mean(samples) == pytest.approx(c.average_gate_fidelity(), abs=5 * np.std(samples) / math.sqrt(3000))


def test_composition_and_superoperator():
    a, b = nz.amplitude_damping(0.2), nz.phase_flip(0.1)
    rho = from_bloch(R0)
    np.testing.assert_allclose(a.compose(b).apply(rho), b.apply(a.apply(rho)), atol=1e-13)
    vec = a.superoperator() @ rho.reshape(-1)
    np.testing.assert_allclose(vec.reshape(2, 2), a.apply(rho), atol=1e-14)
    t = a.tensor(b)
    r2 = from_bloch([0.1, 0.2, 0.3])
    np.testing.assert_allclose(t.apply(np.kron(r2, rho)), np.kron(b.apply(r2), a.apply(rho)), atol=1e-13)


# --- density matrix backend -------------------------------------------------

@pytest.mark.parametrize("kernels", KERNELS)
def test_pure_evolution_matches_state_vector(kernels):
    for seed in range(6):
        c = random_circuit(4, 20, seed)
        psi = kf.simulate(c, backend="statevector").state.data
        rho = DensityMatrixBackend(kernels=kernels).run(c).state
        np.testing.assert_allclose(rho.matrix, np.outer(psi, psi.conj()), atol=1e-13)


@pytest.mark.parametrize("kernels", KERNELS)
@pytest.mark.parametrize("name", CHANNELS)
def test_noisy_evolution_matches_oracle(kernels, name):
    channel = CHANNELS[name]
    model = kf.NoiseModel().add_channel(channel, arity=channel.num_qubits)
    c = random_circuit(4, 15, seed=3)
    rho = DensityMatrixBackend(kernels=kernels).run(c, model).state
    np.testing.assert_allclose(rho.matrix, oracle.simulate_density(c, model), atol=1e-13)


def test_physicality_after_many_noisy_gates():
    model = kf.NoiseModel.uniform(nz.thermal_relaxation(50, 40, 0.5), nz.depolarizing(0.01))
    rho = kf.simulate(random_circuit(4, 400, 2), model, backend="density_matrix").state
    assert abs(rho.trace() - 1) < 1e-12
    assert rho.hermiticity_error() < 1e-13
    assert rho.min_eigenvalue() >= -1e-12
    assert 1 / 16 - 1e-12 <= rho.purity() <= 1


def test_reset_is_a_channel():
    c = kf.Circuit(2).h(0).cx(0, 1).reset(0)
    rho = kf.simulate(c, backend="density_matrix").state
    expected = np.kron(np.eye(2) / 2, np.diag([1, 0]))  # qubit 1 mixed, qubit 0 in |0>
    np.testing.assert_allclose(rho.matrix, expected, atol=1e-15)


def test_mid_circuit_measurement_is_exact():
    c = kf.Circuit(2, 2).ry(0.7, 0).measure(0, 0)
    with c.when(0, 1):
        c.h(1)
    c.measure(1, 1)
    r = kf.simulate(c, backend="density_matrix")
    p = math.sin(0.35) ** 2
    assert r.probabilities == pytest.approx({"00": 1 - p, "01": p / 2, "11": p / 2})
    assert r.exact


def test_control_flow_agrees_with_state_vector_branches():
    body = kf.Circuit(2, 2).h(0).measure(0, 0)
    c = kf.Circuit(2, 2).h(0).measure(0, 0).while_loop(0, 1, body, 50)
    c.if_else(0, 0, kf.Circuit(2, 2).ry(1.0, 1)).measure(1, 1)
    exact = kf.simulate(c, backend="density_matrix").probabilities
    shots = 20000
    counts = kf.simulate(c, shots=shots, seed=8, backend="statevector").counts
    for key, p in exact.items():
        if p > 1e-6:
            assert counts.get(key, 0) / shots == pytest.approx(p, abs=5 * math.sqrt(p * (1 - p) / shots) + 1e-9)


def test_readout_error():
    e = nz.ReadoutError(0.1, 0.25)
    model = kf.NoiseModel().add_readout_error(e)
    c = kf.Circuit(2, 2).x(0).measure_all()
    r = kf.simulate(c, model, backend="density_matrix")
    assert r.probabilities == pytest.approx({"00": 0.25 * 0.9, "01": 0.75 * 0.9, "10": 0.25 * 0.1, "11": 0.75 * 0.1})
    # The same error through the mid-circuit path.
    d = kf.Circuit(2, 2).x(0).measure_all().id(0).measure(0, 0)
    p = kf.simulate(d, model, backend="density_matrix").probabilities
    assert sum(p.values()) == pytest.approx(1)
    assert p["01"] == pytest.approx(0.75 * 0.9)


def test_noise_model_rules():
    m = kf.NoiseModel().add_channel(nz.bit_flip(0.1), "h").add_channel(nz.depolarizing(0.1, 2), "cx")
    m.add_channel(nz.phase_flip(0.1), qubits=(1, 0))
    c = kf.Circuit(2).h(0).x(0).cx(0, 1).cx(1, 0)
    names = [[(ch.name, q) for ch, q in m.channels_for(op)] for op in c.operations]
    assert names == [[("bit_flip", (0,))], [], [("depolarizing", (0, 1))],
                     [("depolarizing", (1, 0)), ("phase_flip", (1,)), ("phase_flip", (0,))]]
    assert kf.NoiseModel().is_trivial
    assert kf.NoiseModel().add_channel(nz.bit_flip(0.0)).is_trivial
    with pytest.raises(ChannelError):
        kf.NoiseModel().add_channel(nz.depolarizing(0.1, 2)).channels_for(kf.Circuit(1).h(0).operations[0])


def test_circuit_is_not_modified_by_noise():
    c = brickwork(3, 3)
    before = c.copy()
    kf.simulate(c, kf.NoiseModel().add_channel(nz.bit_flip(0.1)), backend="density_matrix")
    assert c == before


def test_ghz_coherence_under_dephasing():
    """n qubits of phase flips multiply the GHZ coherence by (1 - 2p)^n."""
    n, p = 4, 0.08
    c = kf.Circuit(n).h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    c.id(range(n))
    model = kf.NoiseModel().add_channel(nz.phase_flip(p), "id")
    rho = kf.simulate(c, model, backend="density_matrix").state
    assert rho.matrix[0, -1].real == pytest.approx(0.5 * (1 - 2 * p) ** n)


@pytest.mark.parametrize("smallest", [1, 99])
def test_merging_gates_with_their_noise_changes_nothing(monkeypatch, smallest):
    """The same oracle check with merging forced on and forced off."""
    from ketforge import noise as nz
    from ketforge.backends import DensityMatrixBackend, density_matrix
    from ketforge.benchmarks.circuits import random_circuit
    from ketforge.verification import oracle

    monkeypatch.setattr(density_matrix, "MERGE_FROM_QUBITS", smallest)
    model = nz.NoiseModel().add_channel(nz.depolarizing(0.05, 2), arity=2)
    model.add_channel(nz.amplitude_damping(0.1)).add_channel(nz.phase_damping(0.1), arity=1)
    for seed in range(8):
        c = random_circuit(3, 15, seed)
        rho = DensityMatrixBackend().run(c, model).state.matrix
        assert np.max(np.abs(rho - oracle.simulate_density(c, model))) < 1e-12
