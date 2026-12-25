import math

import numpy as np
import pytest

import ketforge as kf
from ketforge.errors import ValidationError


def test_zero_state_and_bit_order():
    assert kf.zero_state(3).amplitude("000") == 1
    # Setting only qubit 0 must give index 1, written with qubit 0 on the right.
    psi = kf.Circuit(3).x(0)
    assert kf.simulate(psi, backend="statevector").state.probability_dict() == {"001": 1.0}
    assert kf.basis_state(3, "100").data[4] == 1
    assert kf.basis_state(3, 4).amplitude("100") == 1


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_library_states_are_normalized(dtype):
    states = [kf.zero_state(4, dtype), kf.basis_state(4, 9, dtype), kf.plus_state(4, dtype), kf.minus_state(4, dtype),
              kf.ghz_state(4, dtype), kf.w_state(4, dtype), kf.random_state(4, 1, dtype)]
    states += [kf.bell_state(k, dtype) for k in ("phi+", "phi-", "psi+", "psi-")]
    for s in states:
        assert s.dtype == dtype
        assert abs(s.norm() - 1) < (1e-14 if dtype == np.complex128 else 1e-6)


def test_library_states_match_circuits():
    run = lambda c: kf.simulate(c, backend="statevector").state
    np.testing.assert_allclose(run(kf.Circuit(3).h(range(3))).data, kf.plus_state(3).data, atol=1e-15)
    np.testing.assert_allclose(run(kf.Circuit(3).x(range(3)).h(range(3))).data, kf.minus_state(3).data, atol=1e-15)
    np.testing.assert_allclose(run(kf.Circuit(2).h(0).cx(0, 1)).data, kf.bell_state("phi+").data, atol=1e-15)
    np.testing.assert_allclose(run(kf.Circuit(2).x(0).h(0).cx(0, 1)).data, kf.bell_state("phi-").data, atol=1e-15)


def test_bell_states_are_orthonormal():
    bells = [kf.bell_state(k) for k in ("phi+", "phi-", "psi+", "psi-")]
    gram = np.array([[a.inner(b) for b in bells] for a in bells])
    np.testing.assert_allclose(gram, np.eye(4), atol=1e-15)


def test_ghz_and_w_probabilities():
    assert kf.ghz_state(5).probability_dict() == pytest.approx({"00000": 0.5, "11111": 0.5})
    assert kf.w_state(3).probability_dict() == pytest.approx({"001": 1 / 3, "010": 1 / 3, "100": 1 / 3})


@pytest.mark.parametrize("bad", [
    [1, 0, 0], [1], [1, 1], [math.nan, 1], [math.inf, 0], np.eye(2), [0, 0],
])
def test_invalid_state_vectors(bad):
    with pytest.raises(ValidationError):
        kf.StateVector(bad)


@pytest.mark.parametrize("n", [0, -1, 1.5, True, "2"])
def test_invalid_qubit_counts(n):
    with pytest.raises(ValidationError):
        kf.zero_state(n)


def test_invalid_labels_and_dtype():
    for bad in ("01", "0a1", 8, -1):
        with pytest.raises(ValidationError):
            kf.basis_state(3, bad)
    with pytest.raises(ValidationError):
        kf.zero_state(2, np.float64)
    with pytest.raises(ValidationError):
        kf.bell_state("chi")


def test_random_state_is_seeded():
    assert np.array_equal(kf.random_state(5, 3).data, kf.random_state(5, 3).data)
    assert not np.array_equal(kf.random_state(5, 3).data, kf.random_state(5, 4).data)


def test_marginals_follow_the_requested_order():
    psi = kf.basis_state(3, "011")
    np.testing.assert_allclose(psi.probabilities([0, 2]), [0, 1, 0, 0])  # q0=1, q2=0
    np.testing.assert_allclose(psi.probabilities([2, 0]), [0, 0, 1, 0])


def test_density_matrix_validation():
    kf.DensityMatrix(np.diag([0.25, 0.75]))
    bad = [np.diag([0.5, 0.6]), np.array([[0.5, 0.1], [0.2, 0.5]]), np.diag([1.5, -0.5]), np.eye(3) / 3,
           np.array([[0.5, 0.6], [0.6, 0.5]])]
    for m in bad:
        with pytest.raises(ValidationError):
            kf.DensityMatrix(m)


def test_density_matrix_constructors():
    rho = kf.DensityMatrix.mixture([0.5, 0.5], [kf.basis_state(1, 0), kf.basis_state(1, 1)])
    np.testing.assert_allclose(rho.matrix, kf.DensityMatrix.maximally_mixed(1).matrix)
    assert rho.purity() == pytest.approx(0.5)
    assert rho.entropy() == pytest.approx(1.0)


def test_tensor_product_places_second_factor_on_high_qubits():
    a, b = kf.basis_state(1, 1), kf.basis_state(2, "00")
    assert a.tensor(b).probability_dict() == {"001": 1.0}
