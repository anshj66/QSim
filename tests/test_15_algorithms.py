import math

import numpy as np
import pytest

import ketforge as kf
from ketforge import algorithms as alg, noise as nz
from ketforge.algorithms import grover, qaoa, shor
from ketforge.algorithms.simon import _evaluate, gf2_null_space
from ketforge.algorithms.vqe import energy, parameter_shift_gradient
from ketforge.algorithms.oracles import bit_oracle
from ketforge.errors import ValidationError
from ketforge.verification import circuit_unitary, oracle


# 1. Superdense coding
@pytest.mark.parametrize("message", ["00", "01", "10", "11"])
def test_superdense_coding(message):
    assert alg.send(message, shots=200, seed=1) == {message: 200}
    noisy = alg.send(message, shots=4000, seed=1, noise=kf.NoiseModel().add_channel(nz.depolarizing(0.02)))
    assert noisy[message] / 4000 > 0.85 and len(noisy) > 1


# 2. Teleportation
def test_teleportation_for_random_states_and_all_outcomes():
    outcomes = set()
    for seed in range(40):
        r = alg.teleport(kf.random_state(1, seed), seed)
        assert r.fidelity == pytest.approx(1, abs=1e-12)
        outcomes.add(r.outcome)
    assert outcomes == {"00", "01", "10", "11"}
    psi = kf.random_state(1, 3)
    assert alg.average_fidelity(psi) == pytest.approx(1)
    assert alg.average_fidelity(psi, kf.NoiseModel().add_channel(nz.depolarizing(0.1))) < 0.95


def test_teleportation_needs_the_corrections():
    c = alg.teleportation_circuit()
    c.operations = [op for op in c.operations if op.condition is None]
    psi = kf.random_state(1, 8)
    r = kf.backends.DensityMatrixBackend().run(c, initial_state=psi.tensor(kf.zero_state(2)))
    np.testing.assert_allclose(r.state.partial_trace([2]).matrix, np.eye(2) / 2, atol=1e-13)


# 3. Deutsch-Jozsa
def test_deutsch_jozsa():
    rng = np.random.default_rng(0)
    for n in (1, 2, 4):
        for value in (0, 1):
            r = alg.deutsch_jozsa([value] * (1 << n))
            assert r.verdict == "constant" and r.zero_probability == pytest.approx(1)
        for _ in range(5):
            table = rng.permutation([0] * (1 << n - 1) + [1] * (1 << n - 1))
            r = alg.deutsch_jozsa(table)
            assert r.verdict == "balanced" and r.zero_probability == pytest.approx(0, abs=1e-20)
    with pytest.raises(ValidationError):
        alg.deutsch_jozsa([0, 0, 0, 1])


def test_bit_oracle_computes_the_function():
    table = [0, 1, 1, 0, 1, 0, 1, 1]
    u = circuit_unitary(bit_oracle(table))
    for x, f in enumerate(table):
        for y in (0, 1):
            assert u[x + 8 * (y ^ f), x + 8 * y] == 1


# 4. Bernstein-Vazirani
@pytest.mark.parametrize("secret", ["1", "0000", "1011", "110010", "10000001"])
def test_bernstein_vazirani(secret):
    r = alg.bernstein_vazirani(alg.secret_oracle(secret))
    assert r.secret == secret and r.probability == pytest.approx(1)
    assert (r.quantum_queries, r.classical_queries) == (1, len(secret))


# 5. Simon
@pytest.mark.parametrize("secret", ["1", "11", "101", "0110", "10011", "0000"])
def test_simon(secret):
    for seed in range(4):
        r = alg.simon(alg.simon_oracle(secret, mask=seed), seed=seed)
        assert r.secret == secret
        for y in r.equations:
            assert bin(int(y, 2) & int(secret, 2)).count("1") % 2 == 0


def test_simon_oracle_is_two_to_one():
    c = alg.simon_oracle("0110")
    f = [_evaluate(kf.StateVectorBackend(), c, 4, x) for x in range(16)]
    assert all(f[x] == f[x ^ 0b0110] for x in range(16)) and len(set(f)) == 8


def test_gf2_null_space():
    rows = [0b1100, 0b0110, 0b1010]
    rank, basis = gf2_null_space(rows, 4)
    assert rank == 2 and len(basis) == 2
    assert all(bin(r & b).count("1") % 2 == 0 for r in rows for b in basis)


# 6. QFT
@pytest.mark.parametrize("n", range(1, 8))
def test_qft_equals_the_dft_matrix(n):
    np.testing.assert_allclose(circuit_unitary(alg.qft_circuit(n)), oracle.dft_matrix(n), atol=1e-13)
    np.testing.assert_allclose(circuit_unitary(alg.inverse_qft_circuit(n)), oracle.dft_matrix(n).conj().T, atol=1e-13)


def test_qft_gate_count_and_approximation():
    from ketforge.algorithms.qft import qft_gate_count
    assert alg.qft_circuit(6).count_ops() == qft_gate_count(6)
    approx = alg.qft_circuit(7, approximation_degree=3)
    assert approx.num_gates < alg.qft_circuit(7).num_gates
    error = np.linalg.norm(circuit_unitary(approx) - oracle.dft_matrix(7), 2)
    # Dropping cp(t) costs at most t in operator norm, and errors of unitaries add.
    dropped = sum(math.pi / 2**d for q in range(7) for d in range(1, q + 1) if d >= 7 - 3)
    assert 0 < error <= dropped


# 7. Phase estimation
def test_phase_estimation_exact_phase():
    r = alg.phase_estimation(kf.Circuit(1).p(2 * math.pi * 5 / 16, 0), 4, kf.Circuit(1).x(0))
    assert r.phase == 5 / 16 and r.probability == pytest.approx(1)


@pytest.mark.parametrize("phi", [0.1, 0.3141, 0.77])
def test_phase_estimation_distribution(phi):
    u = kf.Circuit(1).p(2 * math.pi * phi, 0)
    r = alg.phase_estimation(u, 5, kf.Circuit(1).x(0))
    np.testing.assert_allclose(r.distribution, alg.ideal_distribution(phi, 5), atol=1e-12)
    assert abs(r.phase - phi) <= 1 / 64 and r.probability >= 4 / math.pi**2


def test_phase_estimation_of_a_matrix():
    v = kf.random_unitary(4, 2)
    phases = np.array([1, 5, 11, 14]) / 16
    matrix = v @ np.diag(np.exp(2j * math.pi * phases)) @ v.conj().T
    r = alg.phase_estimation(matrix, 4, kf.Circuit(2).x(1).unitary(v, [0, 1]))  # eigenvector 2
    assert r.phase == phases[2] and r.probability == pytest.approx(1)


# 8. Grover
@pytest.mark.parametrize("n,marked", [(2, [3]), (3, [5]), (4, [0]), (5, [7, 19]), (6, [1, 2, 3]), (7, [100])])
def test_grover(n, marked):
    r = alg.grover_search(n, marked)
    assert r.success_probability == pytest.approx(r.predicted_probability, abs=1e-12)
    assert r.success_probability > 0.75
    assert set(r.top_outcomes) == {format(m, f"0{n}b") for m in marked}


def test_grover_follows_the_rotation_formula():
    for k in range(9):
        r = alg.grover_search(5, [4, 9], iterations=k)
        assert r.success_probability == pytest.approx(grover.success_probability(32, 2, k), abs=1e-12)


def test_grover_query_count_scales_as_a_square_root():
    k = [grover.optimal_iterations(1 << n, 1) for n in (6, 8, 10)]
    assert k == [6, 12, 25]


# 9. Quantum counting
@pytest.mark.parametrize("n,marked", [(4, []), (4, [3]), (4, [1, 5, 9, 12]), (5, list(range(16))), (4, list(range(16)))])
def test_quantum_counting(n, marked):
    r = alg.quantum_counting(n, marked, 7)
    assert abs(r.estimate - len(marked)) <= r.error_bound + 1e-9
    assert r.rounded == len(marked)
    assert r.probability_within_bound >= 8 / math.pi**2 - 1e-9


# 10. Amplitude estimation
def test_amplitude_estimation_meets_its_bound():
    for a in (0.05, 0.3, 0.5, 0.81):
        c = kf.Circuit(2).h(0).ry(2 * math.asin(math.sqrt(a)), 1)
        assert alg.exact_amplitude(c, 1) == pytest.approx(a)
        r = alg.amplitude_estimation(c, 1, 6)
        assert abs(r.estimate - a) <= r.error_bound + 1e-12
        assert r.probability_within_bound >= 8 / math.pi**2


def test_maximum_likelihood_estimation():
    a = 0.27
    c = kf.Circuit(2).h(0).ry(2 * math.asin(math.sqrt(a)), 1)
    z = [(alg.maximum_likelihood_estimation(c, 1, seed=s).estimate - a) for s in range(40)]
    bound = alg.maximum_likelihood_estimation(c, 1, seed=0).error_bound
    assert abs(np.mean(z)) < 4 * bound / math.sqrt(40) + bound / 2
    assert np.std(z) < 1.6 * bound


def test_expectation_circuit():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    v = np.array([0.0, 0.25, 0.9, 1.0])
    c, objective = alg.expectation_circuit(p, v)
    assert alg.exact_amplitude(c, objective) == pytest.approx(p @ v)


# 11. VQE
def test_vqe_hydrogen():
    h = kf.PauliSum(alg.H2_HAMILTONIAN)
    exact = h.ground_energy()
    assert exact + alg.H2_NUCLEAR_REPULSION == pytest.approx(-1.137306, abs=1e-5)
    ansatz, count = alg.hardware_efficient_ansatz(2, 1)
    r = alg.vqe(h, ansatz, np.full(count, 0.1))
    assert r.energy >= exact - 1e-10  # variational principle
    assert r.energy == pytest.approx(exact, abs=1e-6)


def test_vqe_ising_chain_and_gradient():
    h = alg.transverse_ising(4)
    ansatz, count = alg.hardware_efficient_ansatz(4, 3)
    f = lambda x: energy(h, ansatz(x))
    x = np.random.default_rng(1).uniform(-1, 1, count)
    numeric = np.array([(f(x + 1e-5 * e) - f(x - 1e-5 * e)) / 2e-5 for e in np.eye(count)])
    np.testing.assert_allclose(parameter_shift_gradient(f, x), numeric, atol=1e-8)
    best = min(alg.vqe(h, ansatz, np.random.default_rng(s).uniform(-1, 1, count)).energy for s in range(3))
    exact = h.ground_energy()
    assert exact - 1e-10 <= best < exact + 0.02 * abs(exact)


def test_noise_raises_the_vqe_energy():
    h = kf.PauliSum(alg.H2_HAMILTONIAN)
    ansatz, count = alg.hardware_efficient_ansatz(2, 1)
    x = alg.vqe(h, ansatz, np.full(count, 0.1)).parameters
    noisy = energy(h, ansatz(x), kf.NoiseModel().add_channel(nz.depolarizing(0.02)))
    assert noisy > h.ground_energy() + 1e-3


# 12. QAOA
@pytest.mark.parametrize("n", [4, 6, 7, 8])
def test_qaoa_ring_reaches_three_quarters(n):
    r = alg.qaoa_maxcut(n, qaoa.ring(n), layers=1, seed=0)
    assert r.expected_cut / n == pytest.approx(0.75, abs=1e-6)


def test_qaoa_improves_with_depth_and_never_beats_the_optimum():
    edges = [(0, 1, 1.0), (1, 2, 2.0), (2, 3, 1.5), (3, 0, 0.5), (0, 2, 1.0)]
    r = [alg.qaoa_maxcut(4, edges, layers=p, seed=1, restarts=6) for p in (1, 2, 3)]
    ratios = [x.approximation_ratio for x in r]
    assert ratios[0] <= ratios[1] + 1e-6 <= ratios[2] + 2e-6 <= 1 + 1e-6
    assert ratios[2] > 0.9
    assert r[0].optimum == max(sum(w for i, j, w in edges if (x >> i & 1) != (x >> j & 1)) for x in range(16))


def test_cost_unitary_matches_the_definition():
    edges = [(0, 1, 1.0), (1, 2, 0.7)]
    c = kf.Circuit(3)
    for i, j, w in edges:
        c.rzz(-0.6 * w, i, j)
    diagonal = np.diag(circuit_unitary(c))
    expected = np.exp(-0.6j * qaoa.cut_values(3, edges))
    np.testing.assert_allclose(diagonal / diagonal[0], expected / expected[0], atol=1e-13)


# 13. Shor
@pytest.mark.parametrize("a,modulus", [(2, 3), (4, 7), (3, 5)])
def test_modular_multiplication_on_every_input(a, modulus):
    n = modulus.bit_length()
    c = shor.controlled_modular_multiplication(n, a, modulus)
    for control in (0, 1):
        for x in range(modulus):
            start = kf.basis_state(2 * n + 3, control + 2 * x)
            out = start.evolve(c)
            y = a * x % modulus if control else x
            assert abs(out.amplitude(control + 2 * y)) == pytest.approx(1, abs=1e-9)


def test_modular_adder():
    n, modulus, a = 3, 7, 5
    from ketforge.algorithms.qft import qft_circuit
    for b in range(modulus):
        for controls in range(4):
            c = kf.Circuit(n + 4).compose(qft_circuit(n + 1, swaps=False), range(2, n + 3))
            c.compose(shor.controlled_modular_adder(n, a, modulus))
            c.compose(qft_circuit(n + 1, swaps=False).inverse(), range(2, n + 3))
            out = kf.basis_state(n + 4, controls + 4 * b).evolve(c)
            expected = (a + b) % modulus if controls == 3 else b
            assert abs(out.amplitude(controls + 4 * expected)) == pytest.approx(1, abs=1e-9)


@pytest.mark.parametrize("a,modulus,period", [(7, 15, 4), (2, 15, 4), (4, 15, 2), (14, 15, 2)])
def test_period_finding_15(a, modulus, period):
    r = alg.find_period(a, modulus, shots=20, seed=2)
    assert r.period == period and r.num_qubits == 11
    # Phases must be multiples of 1/r, up to the 8-bit grid.
    for bits in r.measurements:
        assert (int(bits, 2) / 256 * period) % 1 == pytest.approx(0, abs=1e-9)


@pytest.mark.slow
def test_factor_15_and_21():
    r = alg.factor(15, seed=1, allow_shortcuts=False)
    assert r.factors == (3, 5) and r.method == "quantum period finding"
    r = alg.factor(21, seed=3, allow_shortcuts=False)
    assert r.factors == (3, 7) and r.method == "quantum period finding" and r.period.num_qubits == 13


def test_classical_parts_of_shor():
    assert shor.period_from_phase(192, 8, 7, 15) == 4
    assert shor.period_from_phase(128, 8, 7, 15) == 4  # s/r = 2/4 reduces to 1/2
    assert shor.period_from_phase(0, 8, 7, 15) is None
    assert alg.factor(14).factors == (2, 7) and alg.factor(27).factors == (3, 9)
    with pytest.raises(ValidationError):
        alg.factor(13)
    with pytest.raises(ValidationError):
        alg.find_period(5, 15)


def test_query_counts():
    rows = {r["algorithm"]: r for r in alg.query_counts(10)}
    assert rows["Deutsch-Jozsa"]["classical"] == 513 and rows["Bernstein-Vazirani"]["classical"] == 10
