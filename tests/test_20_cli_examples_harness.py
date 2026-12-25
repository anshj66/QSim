import json
import math

import numpy as np
import pytest

import ketforge as kf
from conftest import needs
from ketforge import examples
from ketforge.benchmarks import harness
from ketforge.cli.main import main, parse_gates, parse_noise
from ketforge.errors import ValidationError

EXPECTED = {
    "bell": lambda v: v == pytest.approx(1), "ghz": lambda v: v == pytest.approx(1),
    "teleportation": lambda v: 0.9 < v < 1, "superdense": lambda v: all(c == {k: 100} for k, c in v.items()),
    "deutsch_jozsa": lambda v: v == ("constant", "balanced"), "bernstein_vazirani": lambda v: v == "1011001",
    "simon": lambda v: v == "10110", "qft": lambda v: v < 1e-14, "phase_estimation": lambda v: abs(v - 0.3141) < 1 / 256,
    "grover": lambda v: v > 0.99, "counting": lambda v: v == 5, "amplitude_estimation": lambda v: abs(v) < 0.5,
    "vqe": lambda v: 0 <= v + 1e-10 < 1e-6, "qaoa": lambda v: v > 0.9, "shor": lambda v: v == (3, 5),
    "noisy_bell": lambda v: 0.9 < v < 0.97, "amplitude_damping": lambda v: v < 1e-12,
    "trajectories": lambda v: v < 4, "mps": lambda v: v == pytest.approx(1), "planner": lambda v: len(v) == 4,
    "routing": lambda v: v,
}


@pytest.mark.parametrize("name", examples.names())
def test_example(name, capsys):
    assert EXPECTED[name](examples.run(name))
    assert capsys.readouterr().out.strip()
    assert len(examples.describe(name)) > 10


def test_there_is_an_expectation_for_every_example():
    assert set(EXPECTED) == set(examples.names()) and len(EXPECTED) >= 10


# --- command line ----------------------------------------------------------------

def test_cli_round_trip(tmp_path, capsys):
    f, q, j, c = (str(tmp_path / x) for x in ("ghz.json", "ghz.qasm", "out.json", "out.csv"))
    assert main(["create", "ghz", "-n", "3", "--measure", "-o", f, "--draw"]) == 0
    assert main(["convert", f, q]) == 0
    assert kf.load(q).count_ops() == kf.load(f).count_ops()
    assert main(["run", q, "--shots", "200", "--seed", "1", "-o", j]) == 0
    data = json.loads((tmp_path / "out.json").read_text())
    assert set(data["counts"]) == {"000", "111"} and data["exact"] is False and data["seed"] == 1
    assert main(["probs", f, "-o", c]) == 0
    outcome, probability = (tmp_path / "out.csv").read_text().splitlines()[1].split(",")
    assert outcome == "000" and float(probability) == pytest.approx(0.5)
    assert main(["draw", f]) == 0
    assert main(["info"]) == 0
    assert "111" in capsys.readouterr().out


def test_cli_simulation_options(tmp_path, capsys):
    f = str(tmp_path / "c.json")
    assert main(["create", "-n", "2", "--gates", "h 0; cx 0 1; rx 0.3 1", "-o", f]) == 0
    assert main(["run", f, "--noise", "depolarizing=0.01,readout=0.02", "--observable", "ZZ", "--observable", "XX",
                 "--backend", "density_matrix"]) == 0
    assert main(["run", f, "--noise", "amplitude_damping=0.1", "--observable", "ZZ", "--target-error", "0.05"]) == 0
    assert main(["run", f, "--noise", "bit_flip=0.1", "--observable", "ZZ", "--backend", "trajectories",
                 "--trajectories", "50", "--seed", "0"]) == 0
    assert main(["plan", f, "--noise", "phase_damping=0.1", "--observable", "ZZ", "--target-error", "0.1"]) == 0
    assert main(["optimize", f, "--level", "3"]) == 0
    out = capsys.readouterr().out
    assert "<ZZ>" in out and "options considered" in out


def test_cli_errors_are_messages(tmp_path, capsys):
    assert main(["run", str(tmp_path / "missing.json")]) == 2
    assert main(["create", "--gates", "nonsense 0", "-n", "1"]) == 2
    f = str(tmp_path / "c.json")
    main(["create", "bell", "-o", f])
    assert main(["run", f, "--noise", "gremlins=0.1"]) == 2
    err = capsys.readouterr().err
    assert err.count("error:") == 3 and "Traceback" not in err


def test_cli_verify_and_examples(capsys):
    assert main(["verify"]) == 0
    assert main(["example"]) == 0
    assert main(["example", "bell"]) == 0
    assert "FAILED" not in capsys.readouterr().out


def test_gate_and_noise_parsers():
    c = parse_gates("h 0; ccx 0 1 2; crz 0.5 0 1; swap 1 2; measure all", 3)
    assert [op.name for op in c.operations[:4]] == ["h", "ccx", "crz", "swap"] and c.has_measurements
    m = parse_noise("depolarizing=0.1,depolarizing2=0.2,readout=0.01")
    assert m.has_readout_error and len(m.channels_for(c.operations[3])) == 3
    for bad in ("h", "h 0 1", "rx 0"):
        with pytest.raises(ValidationError):
            parse_gates(bad, 2)


# --- benchmark harness --------------------------------------------------------------

@pytest.mark.slow
def test_harness_measures_and_checks(tmp_path):
    records = harness.run_suite([{"family": "ghz", "num_qubits": 5}], ["ketforge", "ketforge_numpy"],
                                output=tmp_path, progress=lambda text: None)
    assert len(records) == 2 == len(harness.load_records(tmp_path))
    for r in records:
        assert r["valid"] and r["repetitions"] == 5 and r["error_vs_reference"] < 1e-12
        assert r["min_seconds"] <= r["median_seconds"] <= r["max_seconds"]
        assert r["environment"]["cpu"] and r["circuit"]["depth"] == 5
    assert "ghz_n5" in harness.summarize(records)
    with pytest.raises(ValidationError):
        harness.run_suite([], ["ketforge"], repetitions=2)


def test_a_wrong_state_would_be_rejected():
    a = kf.random_state(4, 1).data
    assert harness.phase_distance(a, np.exp(0.7j) * a) < 1e-14
    b = a.copy()
    b[3] *= -1
    assert harness.phase_distance(a, b) > harness.TOLERANCE["single"]


@pytest.mark.external
@needs("qiskit_aer")
def test_noise_models_match_aer():
    from ketforge.benchmarks.noisy import density_matrix_suite

    assert all(r["valid"] for r in density_matrix_suite((3,), repetitions=1))


def test_mqt_bench_files_load():
    from pathlib import Path

    folder = Path(__file__).parent.parent / "benchmarks" / "qasm"
    files = sorted(folder.glob("mqt_*_8.qasm"))
    if not files:
        pytest.skip("the exported circuits are not here")
    for f in files:
        c = harness.make_circuit({"qasm": str(f)})
        assert c.num_qubits == 8 and abs(kf.simulate(c, backend="statevector").state.norm() - 1) < 1e-12


# --- plots ----------------------------------------------------------------------------

@needs("matplotlib")
def test_plots_draw():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ketforge.visualization import bloch_vector, plot_bloch, plot_density_matrix, plot_outcomes

    r = kf.simulate(kf.Circuit(2, 2).h(0).cx(0, 1).measure_all(), shots=100, seed=0, backend="density_matrix")
    assert len(plot_outcomes(r).patches) == 2
    plot_density_matrix(r.state)
    plot_bloch(kf.plus_state(1))
    np.testing.assert_allclose(bloch_vector(kf.zero_state(1).evolve(kf.Circuit(1).h(0).s(0))),
                               [0, 1, 0], atol=1e-14)
    plt.close("all")
    assert math.isfinite(r.sampling_error)
