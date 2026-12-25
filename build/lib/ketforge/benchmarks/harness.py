"""Benchmark harness.

Every (engine, circuit) pair runs in its own process, so that peak memory and thread
pools do not leak between engines. Each run warms up, repeats at least five times,
and is compared with a reference state computed by a different engine. A timing counts
as valid only if that comparison passes. One JSON file is written per run.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

from ..circuit import Circuit
from ..errors import ValidationError
from . import circuits

#: Largest accepted 2-norm distance to the reference, up to a global phase.
TOLERANCE = {"double": 1e-10, "single": 1e-5}
MIN_REPETITIONS = 5


def thread_count() -> int:
    return int(os.environ.get("KETFORGE_BENCH_THREADS", os.cpu_count() or 1))


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment() -> dict:
    """Hardware and software record stored with every result."""
    from ..memory import physical_memory_bytes

    versions = {}
    for package in ("ketforge", "numpy", "scipy", "numba", "qiskit", "qiskit-aer", "qulacs", "cirq-core", "qsimcirq", "cupy"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return {
        "cpu": _cpu_name(), "logical_cores": os.cpu_count(), "threads": thread_count(),
        "memory_gib": round(physical_memory_bytes() / 1024**3, 1), "os": platform.platform(),
        "python": platform.python_version(), "packages": versions,
    }


def phase_distance(a: np.ndarray, b: np.ndarray) -> float:
    """min over phases of |a - e^(i t) b|, for normalized states."""
    a, b = np.asarray(a, dtype=np.complex128), np.asarray(b, dtype=np.complex128)
    overlap = np.vdot(b, a)
    phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
    return float(np.linalg.norm(a - phase * b))


def make_circuit(spec: dict) -> Circuit:
    """Build a circuit from ``{'family': ..., **arguments}`` or ``{'qasm': path}``."""
    if "qasm" in spec:
        from ..circuit.qasm import loads

        c = loads(Path(spec["qasm"]).read_text())
        out = c.empty_like(Path(spec["qasm"]).stem)
        out.operations = [op for op in c.operations if hasattr(op, "gate")]
        return out
    arguments = {k: v for k, v in spec.items() if k != "family"}
    if spec["family"] not in circuits.FAMILIES:
        raise ValidationError(f"unknown circuit family '{spec['family']}'")
    return circuits.FAMILIES[spec["family"]](**arguments)


def _peak_rss() -> int:
    """Peak resident memory of this process in bytes, 0 where it cannot be read."""
    try:
        import resource
    except ImportError:  # Windows
        return 0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _worker(job: dict) -> dict:
    """Measure one pair. Runs in a child process."""
    from .engines import ENGINES

    circuit = make_circuit(job["circuit"])
    engine = ENGINES[job["engine"]]()
    small = circuits.ghz(3)
    engine.run(engine.build(small))  # imports and compilation happen here
    baseline = _peak_rss()
    construction = []
    for _ in range(3):
        start = time.perf_counter()
        built = engine.build(circuit)
        construction.append(time.perf_counter() - start)
    for _ in range(job["warmups"]):
        engine.run(built)
    seconds, reported = [], []
    state = None
    for _ in range(job["repetitions"]):
        state = None  # free the previous output, so every repetition allocates alike
        start = time.perf_counter()
        state = engine.run(built)
        seconds.append(time.perf_counter() - start)
        if getattr(engine, "reported_seconds", None) is not None:
            reported.append(engine.reported_seconds)
    peak = _peak_rss()
    record = {
        "engine": job["engine"], "package": engine.package, "precision": engine.precision,
        "circuit": {"name": circuit.name, "spec": job["circuit"], "qubits": circuit.num_qubits,
                    "gates": circuit.num_gates, "multi_qubit_gates": circuit.num_multi_qubit_gates(),
                    "depth": circuit.depth()},
        "warmups": job["warmups"], "repetitions": len(seconds), "seconds": seconds,
        "median_seconds": statistics.median(seconds), "min_seconds": min(seconds), "max_seconds": max(seconds),
        "construction_seconds": statistics.median(construction),
        "engine_reported_median_seconds": statistics.median(reported) if reported else None,
        "peak_memory_bytes_above_baseline": max(0, peak - baseline),
    }
    if job.get("save_state"):
        np.save(job["save_state"], np.asarray(state, dtype=np.complex128))
    if job.get("reference"):
        error = phase_distance(state, np.load(job["reference"], mmap_mode="r"))
        record["error_vs_reference"] = error
        record["reference_engine"] = job["reference_engine"]
        record["valid"] = bool(error <= TOLERANCE[engine.precision])
    return record


def run_job(job: dict, timeout: float = 1800) -> dict:
    """Run a worker process and return its record, or a record of its failure."""
    env = dict(os.environ)
    threads = str(thread_count())
    env |= {"OMP_NUM_THREADS": threads, "NUMBA_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads}
    command = [sys.executable, "-m", "ketforge.benchmarks.harness", json.dumps(job)]
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"engine": job["engine"], "circuit": {"spec": job["circuit"]}, "valid": False, "failure": "timeout"}
    if p.returncode != 0:
        lines = p.stderr.strip().splitlines()
        return {"engine": job["engine"], "circuit": {"spec": job["circuit"]}, "valid": False,
                "failure": lines[-1] if lines else f"exit code {p.returncode}"}
    return json.loads(p.stdout.strip().splitlines()[-1])


#: Slow engines are skipped above these sizes, which the report states as "not run".
SIZE_LIMITS = {"ketforge_numpy": 16, "cirq": 20}


def run_suite(specs, engines, repetitions: int = 5, warmups: int = 1, output=None, progress=print) -> list[dict]:
    """Benchmark every engine on every circuit.

    The reference comes from Aer in double precision when it is installed, and from the
    NumPy kernels otherwise. The engine that made the reference is itself compared with
    ketforge's compiled kernels, so no engine is only compared with itself.
    """
    from .engines import available_engines

    if repetitions < MIN_REPETITIONS:
        raise ValidationError(f"at least {MIN_REPETITIONS} repetitions are required")
    present = available_engines()
    missing = [e for e in engines if e not in present]
    if missing:
        progress(f"not installed, skipped: {', '.join(missing)}")
    engines = [e for e in engines if e in present]
    primary = "aer" if "aer" in present else "ketforge_numpy"
    env, records = environment(), []
    folder = Path(output) if output else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for spec in specs:
            references = {}
            size = make_circuit(spec).num_qubits
            for name in (primary, "ketforge"):
                path = os.path.join(tmp, f"{name}.npy")
                r = run_job({"engine": name, "circuit": spec, "warmups": 0, "repetitions": 1, "save_state": path})
                if "failure" in r:
                    progress(f"reference {name} failed: {r['failure']}")
                else:
                    references[name] = path
            for engine in engines:
                if size > SIZE_LIMITS.get(engine, 64):
                    continue
                source = "ketforge" if engine == primary else primary
                if source not in references:
                    continue
                record = run_job({"engine": engine, "circuit": spec, "warmups": warmups, "repetitions": repetitions,
                                  "reference": references[source], "reference_engine": source})
                record |= {"environment": env, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "tolerance": TOLERANCE.get(record.get("precision"))}
                records.append(record)
                if folder:
                    label = spec.get("qasm") and Path(spec["qasm"]).stem or "_".join(str(v) for v in spec.values())
                    (folder / f"{label}__{engine}.json").write_text(json.dumps(record, indent=1))
                if "failure" in record:
                    progress(f"{engine:22s} failed: {record['failure']}")
                else:
                    c = record["circuit"]
                    progress(f"{c['name']:22s} {engine:22s} median {record['median_seconds']:10.6f} s "
                             f"[{record['min_seconds']:.6f}, {record['max_seconds']:.6f}]  "
                             f"error {record['error_vs_reference']:.1e}  {'ok' if record['valid'] else 'INVALID'}")
    return records


def default_specs(sizes, depth: int = 20) -> list[dict]:
    specs = []
    for n in sizes:
        specs += [{"family": "brickwork", "num_qubits": n, "depth": depth, "seed": 1},
                  {"family": "ghz", "num_qubits": n},
                  {"family": "qft", "num_qubits": n, "seed": 1},
                  {"family": "qaoa", "num_qubits": n, "layers": 2, "seed": 1}]
    return specs


def summarize(records) -> str:
    """Markdown table of median times in seconds. Invalid timings are marked, not hidden."""
    engines = list(dict.fromkeys(r["engine"] for r in records))
    rows: dict[str, dict] = {}
    for r in records:
        name = r["circuit"].get("name") or str(r["circuit"]["spec"])
        text = "failed" if "failure" in r else f"{r['median_seconds']:.3g}" + ("" if r["valid"] else " (invalid)")
        rows.setdefault(name, {})[r["engine"]] = text
    lines = ["| circuit | " + " | ".join(engines) + " |", "|" + "---|" * (len(engines) + 1)]
    lines += [f"| {name} | " + " | ".join(row.get(e, "not run") for e in engines) + " |" for name, row in rows.items()]
    return "\n".join(lines)


def load_records(folder) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*.json"))]


if __name__ == "__main__":
    print(json.dumps(_worker(json.loads(sys.argv[1]))))
