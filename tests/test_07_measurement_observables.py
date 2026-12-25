import math

import numpy as np
import pytest
from scipy import stats

import ketforge as kf
from ketforge import observables as obs
from ketforge.errors import ValidationError
from ketforge.verification import oracle


def test_sampling_passes_a_chi_squared_test():
    psi = kf.random_state(4, 7)
    p = psi.probabilities()
    shots = 20000
    counts = psi.sample(shots, seed=123)
    observed = np.array([counts.get(format(i, "04b"), 0) for i in range(16)])
    assert observed.sum() == shots
    assert stats.chisquare(observed, p * shots / p.sum()).pvalue > 1e-6


def test_zero_probability_outcomes_never_appear():
    counts = kf.sample_counts([0, 0.5, 0, 0.5], 5000, seed=1)
    assert set(counts) == {"01", "11"}


def test_measure_collapses_consistently():
    bell = kf.bell_state()
    seen = set()
    for seed in range(30):
        outcome, after = kf.measure(bell, 0, seed)
        seen.add(outcome)
        assert after.norm() == pytest.approx(1)
        assert after.probability_dict() == pytest.approx({"11" if outcome == (1,) else "00": 1.0})
        assert kf.measure(after, 1, seed)[0] == outcome  # repeated measurement agrees
    assert seen == {(0,), (1,)}
    assert bell.probability_dict() == pytest.approx({"00": 0.5, "11": 0.5})  # input untouched


def test_partial_measurement_statistics():
    psi = kf.random_state(3, 5)
    p = psi.probabilities([2, 0])
    hits = np.zeros(4)
    for seed in range(4000):
        (b2, b0), _ = kf.measure(psi, (2, 0), seed)
        hits[b2 + 2 * b0] += 1
    assert stats.chisquare(hits, p * 4000).pvalue > 1e-6


def test_collapse_matches_projection_formula():
    psi = kf.random_state(3, 9)
    outcome, after = kf.measure(psi, (1,), seed=2)
    projector = oracle.embed(np.diag([1 - outcome[0], outcome[0]]).astype(complex), [1], 3)
    expected = projector @ psi.data
    np.testing.assert_allclose(after.data, expected / np.linalg.norm(expected), atol=1e-14)
    rho = kf.DensityMatrix.from_statevector(psi)
    _, rho_after = kf.measure(rho, (1,), seed=2)
    np.testing.assert_allclose(rho_after.matrix, np.outer(after.data, after.data.conj()), atol=1e-14)


@pytest.mark.parametrize("label", ["XYZI", "IIII", "ZZZZ", "YYXX", "IXIY", "ZIIX"])
def test_pauli_expectations(label):
    psi = kf.random_state(4, 3)
    m = obs.PauliString(label).matrix()
    exact = np.vdot(psi.data, m @ psi.data).real
    assert psi.expectation(label) == pytest.approx(exact, abs=1e-13)
    assert kf.DensityMatrix.from_statevector(psi).expectation(label) == pytest.approx(exact, abs=1e-13)
    from ketforge.kernels import numba_kernels, numpy_kernels
    p = obs.PauliString(label)
    for k in (numba_kernels, numpy_kernels):
        assert k.batched_pauli_expectation(psi.data, 16, p.x_mask, p.z_mask, p.num_y)[0] == pytest.approx(exact, abs=1e-13)


def test_rightmost_letter_is_qubit_zero():
    assert kf.basis_state(2, "01").expectation("IZ") == -1
    assert kf.basis_state(2, "01").expectation("ZI") == 1
    assert obs.PauliString.from_dict(5, {0: "Z", 3: "X"}).label == "IXIIZ"


def test_sums_and_matrix_observables():
    psi = kf.random_state(3, 4)
    h = {"ZZI": 0.5, "IXX": -1.25, "III": 2.0}
    m = sum(c * obs.PauliString(k).matrix() for k, c in h.items())
    assert psi.expectation(h) == pytest.approx(np.vdot(psi.data, m @ psi.data).real)
    a = np.array([[1, 2 - 1j], [2 + 1j, -3]])
    big = np.kron(a, np.eye(2))
    o = obs.MatrixObservable(big, [2, 0])
    full = oracle.embed(big.astype(complex), [2, 0], 3)
    assert psi.expectation(o) == pytest.approx(np.vdot(psi.data, full @ psi.data).real)


def test_invalid_observables():
    for bad in ("XQ", "", 3):
        with pytest.raises(ValidationError):
            obs.as_observable(bad)
    with pytest.raises(ValidationError):
        obs.PauliSum({"X": 1j})
    with pytest.raises(ValidationError):
        obs.MatrixObservable([[0, 1], [0, 0]], [0])
    with pytest.raises(ValidationError):
        kf.zero_state(2).expectation("Z")


def test_reduced_density_matrix_matches_the_defining_sum():
    psi = kf.random_state(4, 12)
    rho = np.outer(psi.data, psi.data.conj())
    for keep in ([0], [3], [1, 2], [2, 1], [3, 0, 2], [0, 1, 2, 3]):
        expected = oracle.partial_trace(rho, keep, 4)
        np.testing.assert_allclose(kf.reduced_density_matrix(psi, keep).matrix, expected, atol=1e-14)
        np.testing.assert_allclose(kf.reduced_density_matrix(kf.DensityMatrix(rho), keep).matrix, expected, atol=1e-14)
    np.testing.assert_allclose(kf.partial_trace(psi, [0, 3]).matrix, oracle.partial_trace(rho, [1, 2], 4), atol=1e-14)


def test_entropy_values():
    for k in ("phi+", "phi-", "psi+", "psi-"):
        assert kf.entanglement_entropy(kf.bell_state(k), [0]) == pytest.approx(1.0, abs=1e-14)
    assert kf.entanglement_entropy(kf.basis_state(3, 5), [0]) == pytest.approx(0, abs=1e-14)
    for k in (1, 2, 3):
        assert kf.entanglement_entropy(kf.ghz_state(4), list(range(k))) == pytest.approx(1.0)
    n = 5  # one qubit of a W state has eigenvalues 1/n and (n-1)/n
    p = 1 / n
    expected = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
    assert kf.entanglement_entropy(kf.w_state(n), [2]) == pytest.approx(expected)


def test_entropy_from_svd_equals_entropy_of_reduced_state():
    psi = kf.random_state(5, 21)
    for part in ([0], [1, 3], [0, 2, 4]):
        s = kf.entanglement_entropy(psi, part)
        assert s == pytest.approx(kf.von_neumann_entropy(kf.reduced_density_matrix(psi, part)), abs=1e-10)
        rest = [q for q in range(5) if q not in part]
        assert s == pytest.approx(kf.entanglement_entropy(psi, rest), abs=1e-10)


def test_purity():
    assert kf.purity(kf.bell_state()) == 1.0
    assert kf.partial_trace(kf.bell_state(), [0]).purity() == pytest.approx(0.5)
    assert kf.DensityMatrix.maximally_mixed(3).purity() == pytest.approx(1 / 8)


def test_fidelity_conventions():
    a, b = kf.random_state(3, 1), kf.random_state(3, 2)
    f = abs(np.vdot(a.data, b.data)) ** 2
    da, db = kf.DensityMatrix.from_statevector(a), kf.DensityMatrix.from_statevector(b)
    for x, y in ((a, b), (a, db), (da, b), (da, db)):
        assert kf.state_fidelity(x, y) == pytest.approx(f, abs=1e-7)
    # Commuting states: fidelity is the squared Bhattacharyya coefficient.
    p, q = np.array([0.7, 0.3]), np.array([0.2, 0.8])
    assert kf.state_fidelity(kf.DensityMatrix(np.diag(p)), kf.DensityMatrix(np.diag(q))) == pytest.approx(
        np.sum(np.sqrt(p * q)) ** 2)
    m1 = kf.DensityMatrix.mixture([0.6, 0.4], [a, b])
    m2 = kf.DensityMatrix.mixture([0.1, 0.9], [kf.random_state(3, 5), kf.plus_state(3)])
    m1 = kf.DensityMatrix(0.9 * m1.matrix + 0.1 * np.eye(8) / 8)
    m2 = kf.DensityMatrix(0.9 * m2.matrix + 0.1 * np.eye(8) / 8)
    assert kf.state_fidelity(m1, m2) == pytest.approx(obs.fidelity_by_definition(m1, m2), abs=1e-9)


def test_concurrence():
    assert kf.concurrence(kf.bell_state("psi-")) == pytest.approx(1)
    assert kf.concurrence(kf.plus_state(2)) == pytest.approx(0, abs=1e-15)
    t = 0.3
    psi = kf.StateVector([math.cos(t), 0, 0, math.sin(t)])
    assert kf.concurrence(psi) == pytest.approx(math.sin(2 * t))
    assert kf.concurrence(kf.DensityMatrix.from_statevector(psi)) == pytest.approx(math.sin(2 * t), abs=1e-7)
    # Werner state: concurrence max(0, (3w - 1)/2).
    singlet = kf.DensityMatrix.from_statevector(kf.bell_state("psi-")).matrix
    for w in (0.0, 0.2, 1 / 3, 0.5, 0.9, 1.0):
        rho = kf.DensityMatrix(w * singlet + (1 - w) * np.eye(4) / 4)
        assert kf.concurrence(rho) == pytest.approx(max(0, (3 * w - 1) / 2), abs=1e-7)
    assert obs.concurrence(kf.partial_trace(kf.ghz_state(3), [2])) == pytest.approx(0, abs=1e-7)
    assert obs.concurrence(kf.partial_trace(kf.w_state(3), [2])) == pytest.approx(2 / 3, abs=1e-7)


def test_trace_distance_and_mutual_information():
    assert obs.trace_distance(kf.basis_state(1, 0), kf.basis_state(1, 1)) == pytest.approx(1)
    assert obs.trace_distance(kf.basis_state(1, 0), kf.plus_state(1)) == pytest.approx(math.sqrt(0.5))
    assert obs.mutual_information(kf.bell_state(), [0], [1]) == pytest.approx(2)
