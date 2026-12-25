import json
import math

import numpy as np
import pytest

import ketforge as kf
from ketforge import noise as nz
from ketforge.backends import DensityMatrixBackend, MPSBackend
from ketforge.benchmarks.circuits import brickwork, ghz, hardware_efficient, ising_trotter, qft, random_pairs
from ketforge.errors import MemoryLimitError, ValidationError
from ketforge.planner import Planner, get_cost_model
from ketforge.planner import features as ft
from ketforge.verification.propagation import propagate

NOISE = nz.NoiseModel().add_channel(nz.depolarizing(0.01))


def middle(n):
    return "".join("Z" if q in (n // 2, n // 2 - 1) else "I" for q in range(n - 1, -1, -1))


# --- features and cost model ----------------------------------------------------

@pytest.mark.parametrize("circuit", [ghz(10), brickwork(10, 6, 1), ising_trotter(10, 5), qft(8), random_pairs(9, 4, 2),
                                     hardware_efficient(10, 3, 1)], ids=lambda c: c.name)
def test_bond_bound_is_never_below_the_actual_bond(circuit):
    state = MPSBackend().run(circuit).state
    _, peak, memory = ft.mps_work(circuit)
    assert state.max_bond_dimension <= peak + 1e-9
    assert state.peak_bond <= peak + 1e-9
    assert state.nbytes <= memory
    assert ft.mps_work(circuit, assume="product")[1] == 1


def test_predicted_steps_match_the_steps_taken():
    c = brickwork(8, 5, 3)
    log = []
    MPSBackend()._trajectory(c, None, {}, np.random.default_rng(0), log)
    predicted, _, _ = ft.mps_work(c)
    count = lambda work: {k: sum(1 for w in work if w[0] == k) for k in {w[0] for w in work}}
    assert count(log) == count(predicted)


def test_operator_schmidt_ranks():
    c = kf.Circuit(3).cx(0, 1).swap(0, 1).rzz(0.3, 0, 1).iswap(1, 0).ccx(0, 1, 2).unitary(kf.random_unitary(4, 1), [0, 2])
    assert [ft.schmidt_ranks(op) for op in c.operations] == [[2], [4], [2], [4], [2, 2], [4]]


def test_feature_extraction():
    c = kf.Circuit(4).h(0).cx(0, 1).cx(0, 3).rz(0.2, 2).ccx(0, 1, 2)
    f = ft.extract(c, NOISE)
    assert (f.num_gates, f.num_multi_qubit_gates, f.num_channels) == (5, 3, 9)
    assert f.neighbour_fraction == pytest.approx(2 / 3)
    assert f.expected_noise_events == pytest.approx(0.09)


def test_cost_model_grows_with_the_problem():
    m = get_cost_model()
    sv = [m.statevector(brickwork(n, 5)).seconds for n in (10, 16, 22, 26)]
    assert sv == sorted(sv) and 10 < sv[3] / sv[2] < 25  # four extra qubits: 16 times, plus more gates
    dm = [m.density_matrix(brickwork(n, 5), NOISE).seconds for n in (4, 8, 12)]
    assert dm == sorted(dm)
    t = [m.trajectories(brickwork(10, 5), NOISE, r).seconds for r in (64, 640, 6400)]
    assert t[2] / t[1] == pytest.approx(10, rel=1e-6)
    bonds = [m.tensor("block2", c, c) for c in (2, 8, 32, 128, 512)]
    assert bonds == sorted(bonds)


def test_every_backend_can_estimate():
    c = brickwork(5, 3)
    for name in ("statevector", "density_matrix", "trajectories", "mps", "tensor_network"):
        e = kf.get_backend(name).estimate(c)
        assert e.seconds > 0 and e.memory_bytes > 0 and e.complexity


# --- decisions -------------------------------------------------------------------

def test_ideal_circuits():
    assert Planner().plan(brickwork(10, 5)).backend == "statevector"
    plan = Planner().plan(ghz(60), shots=100, seed=1)
    assert plan.backend == "mps" and "statevector" in plan.explain()
    r = kf.simulate(ghz(60), shots=100, seed=1)
    assert set(r.counts) == {"0" * 60, "1" * 60} and r.state_exact


def test_small_noisy_circuits_use_the_density_matrix():
    r = kf.simulate(brickwork(4, 4, 1), NOISE, seed=1, observables=middle(4), target_error=0.01)
    assert r.backend == "density_matrix" and r.exact


@pytest.mark.parametrize("circuit,expected", [
    (brickwork(13, 10, 1), "trajectories"), (ising_trotter(20, 4, 0.1), "mps"),
], ids=["entangled", "weakly entangled"])
def test_larger_noisy_circuits_meet_the_target(circuit, expected):
    label, eps = middle(circuit.num_qubits), 0.05
    r = kf.simulate(circuit, NOISE, seed=3, observables=label, target_error=eps)
    assert r.backend == expected and not r.exact and not r.state_exact
    plan = r.metadata["plan"]
    assert plan["error_budget"]["sampling"] + plan["error_budget"]["truncation"] <= eps * (1 + 1e-9)
    # The total is re-estimated on the way, so it can end below or a little above the plan.
    assert 100 <= r.metadata["trajectories"] <= 1.5 * plan["trajectories"]
    assert r.expectation_errors[label] * 1.95 <= plan["error_budget"]["sampling"]
    if expected == "mps":
        assert abs(r.expectations[label] - propagate(circuit, label, NOISE)) < 1.5 * eps
    else:  # five standard errors against an independent, larger sample
        other = kf.simulate(circuit, NOISE, backend="trajectories", trajectories=1500, seed=99, observables=label)
        assert abs(r.expectations[label] - other.expectations[label]) < 5 * math.hypot(
            r.expectation_errors[label], other.expectation_errors[label])


def test_plans_are_deterministic():
    c, label = ising_trotter(16, 3, 0.2), middle(16)
    plans = [Planner().plan(c, NOISE, seed=5, observables=label, target_error=0.05).to_dict() for _ in range(2)]
    assert plans[0] == plans[1]
    runs = [kf.simulate(c, NOISE, seed=5, observables=label, target_error=0.05).expectations[label] for _ in range(2)]
    assert runs[0] == runs[1]
    json.dumps(plans[0])  # plain data


def test_memory_limit_is_respected():
    c = brickwork(9, 4, 1)
    kf.set_memory_limit(1 << 20)  # 1 MiB: too small for a 9-qubit density matrix
    r = kf.simulate(c, NOISE, seed=0, observables=middle(9), target_error=0.1)
    assert r.backend != "density_matrix" and r.memory_bytes <= 1 << 20
    dm = next(x for x in r.metadata["plan"]["candidates"] if x["backend"] == "density_matrix")
    assert not dm["feasible"] and "limit" in dm["note"]


def test_impossible_requests_are_refused_with_reasons():
    kf.set_memory_limit(1 << 16)
    with pytest.raises(MemoryLimitError, match="statevector"):
        Planner().plan(random_pairs(30, 12, 1), shots=10, seed=0)
    with pytest.raises(ValidationError):
        Planner().plan(ghz(3), target_error=0.1)
    with pytest.raises(ValidationError):
        Planner().plan(ghz(3), observables="ZZZ", target_error=-1)


def test_truncated_result_is_never_called_exact():
    c = ising_trotter(40, 12, 0.05)
    r = kf.simulate(c, seed=1, observables=middle(40))
    if r.truncation_error > 0:
        assert not r.exact and "approximate" in r.accuracy


def test_noisy_counts_and_readout_errors():
    c = kf.Circuit(3, 3).h(0).cx(0, 1).cx(1, 2).measure_all()
    r = kf.simulate(c, NOISE, shots=500, seed=2)
    assert sum(r.counts.values()) == 500 and r.metadata["plan"]["backend"] == r.backend
    readout = nz.NoiseModel().add_readout_error(kf.ReadoutError(0.1))
    assert sum(kf.simulate(c, readout, shots=300, seed=2).counts.values()) == 300


def test_dynamic_circuits():
    c = kf.Circuit(2, 1).h(0).measure(0, 0)
    with c.when(0):
        c.x(1)
    r = kf.simulate(c, seed=1, observables="ZZ", target_error=0.05)
    assert r.expectations["ZZ"] == pytest.approx(1)
    assert sum(kf.simulate(c, shots=100, seed=1).counts.values()) == 100


def test_ablations_change_the_plan():
    c, label = ising_trotter(18, 4, 0.1), middle(18)
    full = Planner().plan(c, NOISE, seed=1, observables=label, target_error=0.05)
    blind = Planner(use_entanglement=False).plan(c, NOISE, seed=1, observables=label, target_error=0.05)
    worst = Planner(use_pilot=False).plan(c, NOISE, seed=1, observables=label, target_error=0.05)
    assert full.backend == "mps" and blind.backend != "mps"
    assert not worst.pilot and worst.trajectories == math.ceil((1.959964 / 0.05) ** 2)


def test_a_pilot_without_noise_events_still_leaves_a_margin():
    rare = nz.NoiseModel().add_channel(nz.bit_flip(1e-5))
    plan = Planner().plan(brickwork(13, 3, 1), rare, seed=1, observables=middle(13), target_error=0.01)
    if plan.backend == "trajectories":
        assert plan.trajectories > 100


@pytest.mark.slow
def test_calibration_round_trip(tmp_path, monkeypatch):
    from ketforge.planner import CostModel, calibrate, set_cost_model
    from ketforge.planner import cost

    monkeypatch.setenv("KETFORGE_CALIBRATION", str(tmp_path / "c.json"))
    monkeypatch.setattr(cost, "SV_SIZES", (2, 8, 12))
    monkeypatch.setattr(cost, "BATCH_QUBITS", (4, 8))
    monkeypatch.setattr(cost, "BONDS", (1, 4))
    model = calibrate(passes=2, pause=0)
    try:
        again = CostModel.load(tmp_path / "c.json")
        c = brickwork(6, 3)
        assert again.statevector(c).seconds == model.statevector(c).seconds
        doubled = again.with_corrections({"statevector": 2.0})
        assert doubled.statevector(c).seconds == pytest.approx(2 * model.statevector(c).seconds)
    finally:
        set_cost_model(None)


def test_stages_are_pooled_correctly():
    """Pooled mean and variance must equal those of all samples together."""
    from ketforge.backends.base import Result
    from ketforge.planner.planner import PlannerConfig, _Sampler

    rng = np.random.default_rng(0)
    seen = []

    class Fake:
        name = "fake"

        def run(self, circuit, noise, shots, seed, observables, trajectories):
            x = rng.normal(0.3, 0.2, trajectories)
            seen.append(x)
            return Result("fake", 1, "", seed, 0.0, 0, expectations={"Z": x.mean()}, metadata={"variance": {"Z": x.var(ddof=1)}})

    s = _Sampler(Fake(), None, None, {"Z": kf.PauliString("Z")}, 0, PlannerConfig())
    s.extend(100)
    r = s.finish(0.01)
    x = np.concatenate(seen)
    assert len(seen) > 1 and r.metadata["trajectories"] == len(x)
    assert r.expectations["Z"] == pytest.approx(x.mean(), abs=1e-14)
    assert r.metadata["variance"]["Z"] == pytest.approx(x.var(ddof=1), rel=1e-12)
    assert r.expectation_errors["Z"] * 1.96 <= 0.01


def test_rare_noise_events_are_found():
    """A pilot of 100 usually misses an event of probability 1/200; the final answer must not."""
    c = kf.Circuit(13).h(range(13)).h(range(13)).x(0)
    model = nz.NoiseModel().add_channel(nz.bit_flip(0.005), gates="x")
    label, eps, misses = "I" * 12 + "Z", 0.004, 0
    for seed in range(12):
        r = Planner(use_entanglement=False).run(c, model, seed=seed, observables=label, target_error=eps)
        misses += abs(r.expectations[label] - (-1 + 2 * 0.005)) > eps
    assert misses <= 2


def test_density_matrix_agrees_with_the_auto_result():
    c, label = brickwork(6, 5, 2), middle(6)
    auto = kf.simulate(c, NOISE, seed=0, observables=label)
    assert auto.expectations[label] == pytest.approx(
        DensityMatrixBackend().run(c, NOISE, observables=label).expectations[label], abs=1e-12)
