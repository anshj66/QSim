import numpy as np
import pytest
from conftest import KERNELS

import ketforge as kf
from ketforge.backends import StateVectorBackend
from ketforge.benchmarks.circuits import brickwork, ghz, qft, random_circuit
from ketforge.errors import UnsupportedError, ValidationError
from ketforge.verification import oracle, state_difference


@pytest.mark.parametrize("kernels", KERNELS)
def test_states_match_oracle(kernels):
    for seed in range(10):
        c = random_circuit(5, 25, seed)
        r = StateVectorBackend(kernels=kernels).run(c)
        np.testing.assert_allclose(r.state.data, oracle.simulate_state(c), atol=1e-13)
        assert r.exact and r.state_exact and r.truncation_error == 0


def test_norm_after_a_thousand_gates():
    r = StateVectorBackend().run(random_circuit(6, 1000, seed=1))
    assert abs(r.state.norm() - 1) < 1e-12
    assert r.numerical_error < 1e-12


def test_single_precision_stays_close_to_double():
    c = random_circuit(6, 1000, seed=3)
    a = StateVectorBackend(np.complex64).run(c)
    b = StateVectorBackend(np.complex128).run(c)
    assert a.precision == "complex64"
    assert np.linalg.norm(a.state.data - b.state.data) < 1e-5


@pytest.mark.parametrize("fusion", [2, 3, 4, 5])
def test_fusion_does_not_change_the_state(fusion):
    for c in (random_circuit(6, 60, 2), brickwork(7, 6, 1), qft(6)):
        plain = StateVectorBackend().run(c).state
        fused = StateVectorBackend(fusion=fusion).run(c).state
        assert state_difference(plain, fused) < 1e-12


def test_bell_and_ghz_distributions():
    r = kf.simulate(kf.Circuit(2, 2).h(0).cx(0, 1).measure_all(), backend="statevector")
    assert r.probabilities == pytest.approx({"00": 0.5, "11": 0.5})
    r = kf.simulate(ghz(6).measure_all(), backend="statevector")
    assert r.probabilities == pytest.approx({"000000": 0.5, "111111": 0.5})


def test_terminal_measurement_maps_qubits_to_the_right_bits():
    c = kf.Circuit(3, 4).x(2).measure(2, 0).measure(0, 3)
    r = kf.simulate(c, shots=10, seed=0, backend="statevector")
    assert r.counts == {"0001": 10}


def test_counts_are_not_reported_as_exact():
    r = kf.simulate(kf.Circuit(1, 1).h(0).measure(0, 0), shots=100, seed=1, backend="statevector")
    assert r.state_exact and not r.exact
    assert r.sampling_error == pytest.approx(0.05)
    assert "sampled" in r.accuracy


def test_seed_is_recorded_and_reproducible():
    c = kf.Circuit(3).h(range(3))
    a = kf.simulate(c, shots=200, backend="statevector")
    b = kf.simulate(c, shots=200, seed=a.seed, backend="statevector")
    assert a.counts == b.counts


def test_mid_circuit_measurement_and_reset():
    c = kf.Circuit(2, 2).h(0).measure(0, 0).cx(0, 1).measure(1, 1)
    r = kf.simulate(c, shots=4000, seed=3, backend="statevector")
    assert set(r.counts) == {"00", "11"}
    assert abs(r.counts["00"] / 4000 - 0.5) < 5 * 0.5 / np.sqrt(4000)
    c = kf.Circuit(1, 2).h(0).measure(0, 0).reset(0).measure(0, 1)
    assert set(kf.simulate(c, shots=500, seed=3, backend="statevector").counts) == {"00", "01"}


def test_conditions_and_if_else():
    for bit in (0, 1):
        c = kf.Circuit(3, 3)
        if bit:
            c.x(0)
        c.measure(0, 0)
        with c.when(0, 1):
            c.x(1)
        c.if_else(0, 0, kf.Circuit(3, 3).x(2), kf.Circuit(3, 3).id(2))
        c.measure([1, 2], [1, 2])
        assert kf.simulate(c, shots=20, seed=1, backend="statevector").counts == {"011" if bit else "100": 20}


def test_repeat_until_success_loop():
    body = kf.Circuit(1, 1).h(0).measure(0, 0)
    c = kf.Circuit(1, 1).x(0).measure(0, 0).while_loop(0, 1, body, max_iterations=60)
    assert kf.simulate(c, shots=300, seed=5, backend="statevector").counts == {"0": 300}


def test_loop_cap_is_reported():
    c = kf.Circuit(1, 1).x(0).measure(0, 0).while_loop(0, 1, kf.Circuit(1, 1).id(0), max_iterations=3)
    r = kf.simulate(c, shots=5, seed=0, backend="statevector")
    assert r.metadata["loop_limit_reached"]


def test_single_dynamic_run_returns_a_collapsed_state():
    c = kf.Circuit(2, 1).h(0).cx(0, 1).measure(0, 0).x(0)
    seen = set()
    for seed in range(12):
        r = kf.simulate(c, seed=seed, backend="statevector")
        bit = r.metadata["classical_bits"]
        assert r.state.probability_dict() == pytest.approx({"10" if bit == "1" else "01": 1.0})
        assert not r.exact
        seen.add(bit)
    assert seen == {"0", "1"}


def test_final_measurements_do_not_collapse_the_returned_state():
    r = kf.simulate(kf.Circuit(2, 1).h(0).cx(0, 1).measure(0, 0).x(1), seed=4, backend="statevector")
    assert r.metadata["state_is_before_final_measurement"]
    assert r.state.probability_dict() == pytest.approx({"10": 0.5, "01": 0.5})


def test_initial_state_and_expectations():
    psi = kf.random_state(3, 1)
    r = StateVectorBackend().run(kf.Circuit(3).x(0), initial_state=psi, observables=["ZII", "IIZ"])
    assert r.expectations["ZII"] == pytest.approx(psi.expectation("ZII"))
    assert r.expectations["IIZ"] == pytest.approx(-psi.expectation("IIZ"))
    with pytest.raises(ValidationError):
        StateVectorBackend().run(kf.Circuit(2).x(0), initial_state=psi)


def test_noise_is_refused():
    noisy = kf.NoiseModel().add_channel(kf.noise.bit_flip(0.1))
    b = StateVectorBackend()
    assert not b.supports(kf.Circuit(1).x(0), noisy)
    with pytest.raises(UnsupportedError):
        b.run(kf.Circuit(1).x(0), noisy)


@pytest.mark.parametrize("shots", [0, -1, 1.5, True])
def test_invalid_shots(shots):
    with pytest.raises(ValidationError):
        kf.simulate(kf.Circuit(1).h(0), shots=shots, backend="statevector")
