"""Command line interface: ``ketforge <command>``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .. import __version__
from ..errors import KetforgeError, ValidationError


# --- reading and writing ------------------------------------------------------

def read_circuit(path: str):
    """Load a circuit from ``.json`` or ``.qasm``."""
    from .. import circuit as c

    text = Path(path).read_text(encoding="utf-8")
    return c.qasm.loads(text) if path.endswith(".qasm") else c.Circuit.from_json(text)


def write_circuit(circuit, path: str) -> None:
    from .. import circuit as c

    text = c.qasm.dumps(circuit) if path.endswith(".qasm") else circuit.to_json(indent=1)
    Path(path).write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")


def parse_noise(text: str | None):
    """``'depolarizing=0.01,depolarizing2=0.02,amplitude_damping=0.005,readout=0.02'``."""
    if not text:
        return None
    from .. import noise as nz

    one_qubit = {"depolarizing": nz.depolarizing, "bit_flip": nz.bit_flip, "phase_flip": nz.phase_flip,
                 "bit_phase_flip": nz.bit_phase_flip, "amplitude_damping": nz.amplitude_damping,
                 "phase_damping": nz.phase_damping}
    model = nz.NoiseModel("command line")
    for item in text.split(","):
        name, _, value = item.partition("=")
        name = name.strip()
        try:
            value = float(value)
        except ValueError:
            raise ValidationError(f"noise term '{item}' should look like depolarizing=0.01") from None
        if name in one_qubit:
            model.add_channel(one_qubit[name](value))
        elif name == "depolarizing2":
            model.add_channel(nz.depolarizing(value, 2), arity=2)
        elif name == "readout":
            model.add_readout_error(nz.ReadoutError(value))
        else:
            raise ValidationError(f"unknown noise '{name}', choose from {sorted([*one_qubit, 'depolarizing2', 'readout'])}")
    return model


def parse_gates(text: str, num_qubits: int):
    """``'h 0; cx 0 1; rx 0.5 2; measure all'``: a name, then parameters, then qubits."""
    from ..circuit import Circuit
    from ..gates import library

    circuit = Circuit(num_qubits, name="command_line")
    for statement in filter(None, (s.strip() for s in text.split(";"))):
        name, *words = statement.split()
        if name == "measure":
            if words == ["all"]:
                circuit.measure_all()
                continue
            raise ValidationError("only 'measure all' is supported here")
        controls = 0
        while name not in library.DEFINITIONS and name.startswith("c"):
            name, controls = name[1:], controls + 1
        if name not in library.DEFINITIONS:
            raise ValidationError(f"unknown gate in '{statement}'")
        width, count, _ = library.DEFINITIONS[name]
        if len(words) != count + controls + width:
            raise ValidationError(f"'{statement}' needs {count} parameter(s) and {controls + width} qubit(s)")
        qubits = [int(w) for w in words[count:]]
        circuit.gate(name, qubits[controls:], qubits[:controls], tuple(float(w) for w in words[:count]))
    return circuit


def print_probabilities(probabilities: dict, top: int) -> None:
    ranked = sorted(probabilities.items(), key=lambda kv: (-kv[1], kv[0]))
    for label, p in ranked[:top]:
        print(f"  {label}  {p:8.5f}  {'#' * round(50 * p)}")
    if len(ranked) > top:
        print(f"  ... and {len(ranked) - top} more")


def export_result(result, path: str) -> None:
    """Write a result as JSON, or its counts or probabilities as CSV."""
    if path.endswith(".csv"):
        rows = result.counts if result.counts is not None else (result.probabilities or _probabilities(result))
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["outcome", "count" if result.counts is not None else "probability"])
            writer.writerows(sorted(rows.items()))
    else:
        Path(path).write_text(json.dumps(result.to_dict(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def _probabilities(result) -> dict:
    from ..state import bitstring

    if result.probabilities is not None:
        return result.probabilities
    if result.state is None or not hasattr(result.state, "probabilities"):
        raise ValidationError("this result has no probability table; ask for shots instead")
    p = result.state.probabilities()
    return {bitstring(i, result.num_qubits): float(v) for i, v in enumerate(p) if v > 1e-12}


# --- commands -------------------------------------------------------------------

def cmd_create(a) -> None:
    from ..benchmarks import circuits

    if a.gates:
        if not a.qubits:
            raise ValidationError("--gates needs --qubits")
        circuit = parse_gates(a.gates, a.qubits)
    else:
        builders = {
            "bell": lambda: circuits.ghz(2), "ghz": lambda: circuits.ghz(a.qubits),
            "qft": lambda: circuits.qft(a.qubits, a.seed), "qaoa": lambda: circuits.qaoa_ring(a.qubits, a.depth, a.seed),
            "brickwork": lambda: circuits.brickwork(a.qubits, a.depth, a.seed),
            "ising": lambda: circuits.ising_trotter(a.qubits, a.depth),
        }
        if a.kind is None:
            raise ValidationError(f"name a circuit ({', '.join(builders)}) or use --gates")
        if a.kind != "bell" and not a.qubits:
            raise ValidationError("--qubits is required")
        circuit = builders[a.kind]()
    if a.measure and not circuit.has_measurements:
        circuit.measure_all()
    if a.output:
        write_circuit(circuit, a.output)
        print(f"wrote {a.output}: {circuit.num_qubits} qubits, {circuit.num_gates} gates")
    if not a.output or a.draw:
        print(circuit.draw())


def cmd_convert(a) -> None:
    write_circuit(read_circuit(a.source), a.target)
    print(f"wrote {a.target}")


def cmd_draw(a) -> None:
    circuit = read_circuit(a.circuit)
    print(circuit.draw())
    print(f"{circuit.num_qubits} qubits, {circuit.num_gates} gates, depth {circuit.depth()}, {circuit.count_ops()}")


def _simulate(a, **extra):
    from .. import simulate

    return simulate(read_circuit(a.circuit), parse_noise(a.noise), a.shots, a.seed, backend=a.backend,
                    observables=a.observable or None, **extra)


def cmd_run(a) -> None:
    extra = {}
    if a.target_error is not None:
        if a.backend != "auto":
            raise ValidationError("--target-error works with --backend auto")
        extra["target_error"] = a.target_error
    if a.trajectories is not None:
        if a.backend not in ("trajectories", "mps"):
            raise ValidationError("--trajectories works with the trajectories and mps backends")
        extra["trajectories"] = a.trajectories
    result = _simulate(a, **extra)
    print(result)
    if "plan" in result.metadata:
        plan = result.metadata["plan"]
        print(f"  planner: {plan['backend']}, {plan['reason']}")
    if a.output:
        export_result(result, a.output)


def cmd_probs(a) -> None:
    result = _simulate(a)
    if result.counts is not None:
        print(f"estimated from {result.shots} shots")
        print_probabilities({k: v / result.shots for k, v in result.counts.items()}, a.top)
    else:
        print(result.accuracy)
        print_probabilities(_probabilities(result), a.top)
    if a.output:
        export_result(result, a.output)


def cmd_plan(a) -> None:
    from ..planner import Planner

    plan = Planner().plan(read_circuit(a.circuit), parse_noise(a.noise), a.shots, a.seed,
                          target_error=a.target_error, observables=a.observable or None)
    print(plan.explain())


def cmd_optimize(a) -> None:
    from ..optimization import optimize

    before = read_circuit(a.circuit)
    after = optimize(before, a.level)
    print(f"{before.num_gates} gates, depth {before.depth()} -> {after.num_gates} gates, depth {after.depth()}")
    if a.output:
        write_circuit(after, a.output)
        print(f"wrote {a.output}")


def cmd_bench(a) -> None:
    from ..benchmarks.harness import default_specs, run_suite, summarize

    records = run_suite(default_specs(a.sizes, a.depth), a.engines, a.repetitions, output=a.output)
    print("\nmedian seconds\n" + summarize(records))


def cmd_example(a) -> None:
    from .. import examples

    if a.name is None:
        for name in examples.names():
            print(f"  {name:22s} {examples.describe(name)}")
    elif a.name == "all":
        for name in examples.names():
            print(f"\n=== {name} ===")
            examples.run(name)
    else:
        examples.run(a.name)


def cmd_verify(a) -> int:
    from ..verification.suite import run_all

    failed = 0
    for name, failures in run_all().items():
        print(f"{name:20s} {'ok' if not failures else 'FAILED'}")
        for f in failures:
            print(f"    {f}")
        failed += len(failures)
    return 1 if failed else 0


def cmd_calibrate(a) -> None:
    from ..planner import calibrate

    calibrate(progress=print)


def cmd_info(a) -> None:
    from ..benchmarks.harness import environment
    from ..kernels import get_kernels
    from ..kernels.cupy_kernels import gpu_available
    from ..memory import format_bytes, get_memory_limit
    from ..planner import get_cost_model

    env = environment()
    print(f"ketforge {__version__}, Python {env['python']}, {env['os']}")
    print(f"CPU: {env['cpu']}, {env['logical_cores']} logical cores; memory {env['memory_gib']} GiB")
    print(f"kernels: {get_kernels('auto').name}; GPU: {'available' if gpu_available() else 'not available'}")
    print(f"allocation limit: {format_bytes(get_memory_limit())}")
    print(f"planner times: {get_cost_model().source}")


def cmd_web(a) -> None:
    from ..web import serve

    serve(a.port, not a.no_browser)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ketforge", description="Quantum circuit simulator.")
    p.add_argument("--version", action="version", version=f"ketforge {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, function, text):
        c = sub.add_parser(name, help=text, description=text)
        c.set_defaults(function=function)
        return c

    c = command("create", cmd_create, "create a circuit file, or print it")
    c.add_argument("kind", nargs="?", choices=["bell", "ghz", "qft", "qaoa", "brickwork", "ising"])
    c.add_argument("-n", "--qubits", type=int)
    c.add_argument("--depth", type=int, default=4, help="layers or steps, where the family has them")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--gates", help="for example 'h 0; cx 0 1; rx 0.5 1; measure all'")
    c.add_argument("--measure", action="store_true", help="measure every qubit at the end")
    c.add_argument("--draw", action="store_true")
    c.add_argument("-o", "--output", help="a .json or .qasm file")

    c = command("convert", cmd_convert, "convert a circuit between .json and .qasm")
    c.add_argument("source")
    c.add_argument("target")

    c = command("draw", cmd_draw, "print a circuit diagram")
    c.add_argument("circuit")

    def simulation(c, output=True):
        c.add_argument("circuit", help="a .json or .qasm file")
        c.add_argument("--noise", help="for example 'depolarizing=0.01,readout=0.02'")
        c.add_argument("--shots", type=int)
        c.add_argument("--seed", type=int)
        c.add_argument("--observable", action="append", help="Pauli string, qubit 0 rightmost; may be repeated")
        if output:
            c.add_argument("--backend", default="auto",
                           choices=["auto", "statevector", "density_matrix", "trajectories", "mps", "tensor_network"])
            c.add_argument("-o", "--output", help="export to .json (everything) or .csv (outcomes)")

    c = command("run", cmd_run, "run a simulation")
    simulation(c)
    c.add_argument("--target-error", type=float, help="accuracy goal for expectation values, with --backend auto")
    c.add_argument("--trajectories", type=int)

    c = command("probs", cmd_probs, "show outcome probabilities")
    simulation(c)
    c.add_argument("--top", type=int, default=16)

    c = command("plan", cmd_plan, "explain which method the planner would use")
    simulation(c, output=False)
    c.add_argument("--target-error", type=float)

    c = command("optimize", cmd_optimize, "shorten a circuit without changing what it does")
    c.add_argument("circuit")
    c.add_argument("--level", type=int, default=2, choices=[0, 1, 2, 3])
    c.add_argument("-o", "--output")

    c = command("bench", cmd_bench, "run checked benchmarks")
    c.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16])
    c.add_argument("--depth", type=int, default=10)
    c.add_argument("--engines", nargs="+", default=["ketforge", "ketforge_fused", "aer", "qulacs"])
    c.add_argument("--repetitions", type=int, default=5)
    c.add_argument("-o", "--output", help="folder for one JSON file per run")

    c = command("example", cmd_example, "list or run examples")
    c.add_argument("name", nargs="?", help="an example name, or 'all'")

    command("verify", cmd_verify, "check this installation against independent oracles")
    command("calibrate", cmd_calibrate, "time the kernels on this machine for the planner")
    c = command("web", cmd_web, "open ketforge as a website on this computer")
    c.add_argument("--port", type=int, default=8000)
    c.add_argument("--no-browser", action="store_true", help="only print the address")
    command("info", cmd_info, "show versions, hardware and limits")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.function(args) or 0
    except (KetforgeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
