"""Collect the data of the planner study.

    python measure.py training       # fits corrections and baseline thresholds
    python measure.py held_out       # the reported data

Every case is measured in three passes over the whole set, and the fastest time of each
quantity is kept. Everything except the times is deterministic. ``results/<split>.jsonl``
holds one line per case; the raw passes are kept next to it. A stopped run continues where
it left off.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from cases import HELD_OUT, TRAINING, collect
from ketforge.backends import DensityMatrixBackend, MPSBackend, TrajectoryBackend
from ketforge.benchmarks.harness import environment
from ketforge.memory import density_matrix_bytes, get_memory_limit
from ketforge.observables import PauliString
from ketforge.planner import CostModel, Planner, PlannerConfig, calibrate
from ketforge.planner.planner import _Meter, _WorkLimit
from ketforge.verification.external import to_qiskit

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PER_FAMILY = {"training": 12, "held_out": 20}
PASSES = 3
DENSITY_LIMIT = 60.0
LONG = 10.0  # seconds; longer runs are timed once
BASE = {"exact_slack_seconds": 0.0}  # the study asks for the fastest method, exact or not
VARIANTS = {
    "planner": {},
    "no_pilot": {"use_pilot": False},
    "no_entanglement": {"use_entanglement": False},
    "fixed_split": {"adaptive_allocation": False},
}


def timed(function, budget=0.3, most=5):
    """Fastest wall time of a call, repeating short calls, and the last value."""
    seconds = []
    while not seconds or (sum(seconds) < budget and len(seconds) < most):
        start = time.perf_counter()
        value = function()
        seconds.append(time.perf_counter() - start)
    return min(seconds), value


def measure_density(case, model):
    n = case.circuit.num_qubits
    predicted = model.density_matrix(case.circuit, case.noise).seconds
    out = {"predicted": predicted, "memory": density_matrix_bytes(n), "seconds": None}
    if density_matrix_bytes(n) > get_memory_limit():
        out["skipped"] = "memory limit"
    elif predicted > DENSITY_LIMIT:
        out["skipped"] = "predicted over 60 s"
    else:
        seconds, r = timed(lambda: DensityMatrixBackend().run(
            case.circuit, case.noise, observables=case.observable, keep_state=False, seed=0))
        out |= {"seconds": seconds, "error": r.expectations[case.observable] - case.exact}
    return out


def measure_trajectories(case, model):
    backend = TrajectoryBackend()
    per_run = model.trajectories(case.circuit, case.noise, 1000).seconds / 1000
    count = int(np.clip(1.5 / per_run, 8, 4000))
    start = time.perf_counter()
    r = backend.run(case.circuit, case.noise, observables=case.observable, trajectories=count, seed=11)
    seconds = time.perf_counter() - start
    return {"count": count, "unit_seconds": seconds / count, "memory": r.memory_bytes,
            "predicted_unit": model.trajectories(case.circuit, case.noise, count).seconds / count,
            "sigma": math.sqrt(r.metadata["variance"][case.observable]),
            "mean": r.expectations[case.observable]}


def measure_mps(case, model, predicted_sv, count=30):
    """Time, spread and truncation bias of MPS trajectories at every cutoff.

    A cutoff is given up when its predicted cost passes 3 state-vector trajectories.
    """
    pauli, rows, reference = PauliString(case.observable), [], None
    for cutoff in PlannerConfig().cutoffs:
        backend, meter = MPSBackend(cutoff=cutoff), _Meter(model, 3 * predicted_sv)
        values, seconds, memory, bond = [], 0.0, 0, 1
        try:
            for stream in np.random.SeedSequence(5).spawn(count):
                start = time.perf_counter()
                mps, _ = backend._trajectory(case.circuit, case.noise, None, np.random.default_rng(stream), meter)
                values.append(mps.mps_expectation(pauli))
                seconds += time.perf_counter() - start
                memory, bond = max(memory, mps.nbytes), max(bond, mps.peak_bond)
                meter.limit += 3 * predicted_sv
        except _WorkLimit:
            rows.append({"cutoff": cutoff, "unit_seconds": None, "note": "over 3 times the state vector"})
            continue
        v = np.array(values)
        reference = v if reference is None else reference
        rows.append({"cutoff": cutoff, "count": count, "unit_seconds": seconds / count, "memory": memory, "bond": bond,
                     "predicted_unit": meter.total / count, "bias": float((v - reference).mean()),
                     "sigma": float(v.std(ddof=1))})
    return rows


def measure_target_run(case, sv, sigma, model):
    """Time the exact number of trajectories the target needs, if that takes under 10 s.

    Small circuits run in large batches, so the time per trajectory depends on the count.
    """
    runs = max(100, math.ceil((1.96 * sigma / case.eps) ** 2))
    predicted = model.trajectories(case.circuit, case.noise, runs).seconds
    if predicted > LONG:
        return {"runs": runs, "seconds": runs * sv["unit_seconds"], "predicted": predicted, "extrapolated": True}
    seconds, _ = timed(lambda: TrajectoryBackend().run(
        case.circuit, case.noise, observables=case.observable, trajectories=runs, seed=12))
    return {"runs": runs, "seconds": seconds, "predicted": predicted, "extrapolated": False}


def aer_choice(case, shots):
    """Method that Aer's 'automatic' setting picks.

    The rule looks at the qubit count, shots, noise and gate set. A prefix of the circuit
    is run, so that wide circuits do not have to be simulated to the end. The rule compares
    the shots with 2^n; from 14 qubits on, no shot count used here reaches that.
    """
    if case.circuit.num_qubits >= 14:
        shots = min(shots, 20)
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel as AerNoise, kraus_error, mixed_unitary_error

    channel = case.noise._rules[0].channel
    if channel.mixed_unitary is not None:
        p, unitaries, _ = channel.mixed_unitary
        error = mixed_unitary_error([(np.array(u), float(w)) for u, w in zip(unitaries, p)])
    else:
        error = kraus_error([np.array(k) for k in channel.kraus])
    model = AerNoise()
    model.add_all_qubit_quantum_error(error, ["u", "h", "s", "x", "ry", "rz", "rx", "p"])
    model.add_all_qubit_quantum_error(error.tensor(error), ["cx", "cz", "rzz", "cp", "swap"])
    n = case.circuit.num_qubits
    prefix, names, touched = case.circuit.empty_like(), set(), set()
    for op in case.circuit.operations:
        # One gate of each kind keeps the gate set, and one on every qubit keeps the width,
        # because Aer drops idle qubits.
        key = (op.name, len(op.qubits))
        if key not in names or not set(op.qubits) <= touched:
            names.add(key)
            touched |= set(op.qubits)
            prefix.operations.append(op)
    qc = to_qiskit(prefix)
    qc.save_expectation_value(SparsePauliOp(case.observable), range(n))
    result = AerSimulator(noise_model=model).run(qc, shots=int(shots), seed_simulator=1).result()
    return result.results[0].metadata["method"] if result.success else f"failed: {result.status}"


def measure(case, model, earlier=None):
    """One pass over one case. ``earlier`` is a previous record, used to skip long runs."""
    record = {"name": case.name, "family": case.family, "split": case.split, "eps": case.eps, "exact": case.exact,
              "reference": case.reference, "observable": case.observable, **case.parameters,
              "gates": case.circuit.num_gates, "circuit_depth": case.circuit.depth()}
    if earlier and (earlier["density_matrix"]["seconds"] or 0) > LONG:
        record["density_matrix"] = earlier["density_matrix"]
    else:
        record["density_matrix"] = measure_density(case, model)
    sv = record["trajectories"] = measure_trajectories(case, model)
    record["mps"] = measure_mps(case, model, model.trajectories(case.circuit, case.noise, 1000).seconds / 1000)
    planner = Planner(cost_model=model, **BASE)
    seconds, r = timed(lambda: planner.run(
        case.circuit, case.noise, seed=17, observables=case.observable, target_error=case.eps))
    estimate, plan = r.expectations[case.observable], r.metadata["plan"]
    record["end_to_end"] = {"seconds": seconds, "estimate": estimate, "error": estimate - case.exact,
                            "within_target": bool(abs(estimate - case.exact) <= case.eps),
                            "backend": plan["backend"], "trajectories": r.metadata.get("trajectories"),
                            "memory": r.memory_bytes}
    # The spread of single trajectories, from the largest sample at hand.
    sigma, samples = sv["sigma"], sv["count"]
    if r.metadata.get("trajectories", 0) > samples:
        sigma, samples = math.sqrt(r.metadata["variance"][case.observable]), r.metadata["trajectories"]
    record["sigma"], record["sigma_samples"] = sigma, samples
    target = record["trajectories"]["target"] = measure_target_run(case, sv, sigma, model)
    record["aer_method"] = aer_choice(case, target["runs"])
    record["variants"] = {}
    for name, changes in VARIANTS.items():
        if name == "no_entanglement" and case.circuit.num_qubits >= 16:
            # Without entanglement features MPS is priced at full bonds and the density matrix
            # does not fit, so the outcome is known. Its pilot would take minutes.
            record["variants"][name] = {
                "plan_seconds": 0.0, "backend": "trajectories", "trajectories": target["runs"], "cutoff": None,
                "room": case.eps, "pilot_engine": "trajectories", "pilot_trajectories": 0, "reason": "outcome known, not executed"}
            continue
        planner = Planner(cost_model=model, **BASE, **changes)
        seconds, plan = timed(lambda: planner.plan(
            case.circuit, case.noise, seed=17, observables=case.observable, target_error=case.eps))
        record["variants"][name] = {
            "plan_seconds": seconds, "backend": plan.backend, "trajectories": plan.trajectories,
            "cutoff": plan.options.get("cutoff"), "predicted_seconds": plan.predicted.seconds,
            "room": plan.error_budget.get("sampling", 0.0),
            "pilot_engine": plan.pilot.get("engine"), "pilot_trajectories": plan.pilot.get("trajectories", 0),
            "reason": plan.reason}
    return record


TIMES = {"seconds", "unit_seconds", "plan_seconds"}


def fastest(a, b, key=None):
    """Combine two passes: the smaller of every time, everything else from the first."""
    if isinstance(a, dict):
        return {k: fastest(v, b[k], k) for k, v in a.items()}
    if isinstance(a, list) and a and isinstance(a[0], dict):
        return [fastest(x, y) for x, y in zip(a, b)]
    return min(a, b) if key in TIMES and a is not None and b is not None else a


def read(path):
    return {r["name"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def main(split):
    RESULTS.mkdir(exist_ok=True)
    log = lambda text: print(text, flush=True)
    if split == "training" and not (RESULTS / "calibration.json").exists():
        (RESULTS / "calibration.json").write_text(json.dumps(calibrate(save=False, progress=log).data, indent=1))
    base = CostModel.load(RESULTS / "calibration.json", "calibrated on this machine")
    model = base
    if split == "held_out":
        model = base.with_corrections(json.loads((RESULTS / "fitted.json").read_text())["corrections"])
    (RESULTS / f"environment_{split}.json").write_text(json.dumps(environment(), indent=1))
    # Exclusion rules always use the uncorrected table, as registered.
    cases = collect(TRAINING if split == "training" else HELD_OUT, PER_FAMILY[split], base, log)
    small = next(c for c in cases if c.circuit.num_qubits <= 11)  # compile every kernel first
    measure(small, model)
    start = time.perf_counter()
    previous: dict = {}
    for i in range(PASSES):
        path = RESULTS / f"{split}_pass{i + 1}.jsonl"
        done = read(path)
        for case in cases:
            if case.name in done:
                continue
            record = measure(case, model, previous.get(case.name))
            done[case.name] = record
            with path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            e = record["end_to_end"]
            if i == 0:
                log(f"{case.name:24s} n={record['n']:2d} eps={case.eps:.4f} planner {e['backend']:15s} {e['seconds']:8.3f} s "
                    f"error {e['error']:+.5f} {'ok ' if e['within_target'] else 'OUT'}  aer {record['aer_method']}  "
                    f"[{time.perf_counter() - start:.0f} s]")
        previous = {k: fastest(previous[k], v) if k in previous else v for k, v in done.items()}
        log(f"pass {i + 1} finished after {time.perf_counter() - start:.0f} s")
    (RESULTS / f"{split}.jsonl").write_text("".join(json.dumps(previous[c.name]) + "\n" for c in cases))
    if split == "training":
        from analyze import fit

        fitted = fit(list(previous.values()))
        (RESULTS / "fitted.json").write_text(json.dumps(fitted, indent=1))
        log(json.dumps(fitted))


if __name__ == "__main__":
    main(sys.argv[1])
