"""Write selected MQT Bench circuits as OpenQASM 2 files.

Needs ``pip install mqt.bench`` in a separate environment. The exported files are kept
in ``benchmarks/qasm`` so that benchmarks do not need the package.

Source: MQT Bench (https://www.cda.cit.tum.de/mqtbench/), MIT licence.
"""

import sys
from importlib.metadata import version
from pathlib import Path

from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import qasm2, transpile

NAMES = ["dj", "ghz", "graphstate", "qft", "qpeexact", "wstate", "vqe_real_amp", "vqe_su2", "ae", "randomcircuit"]
BASIS = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "rx", "ry", "rz", "cx", "cz", "cp", "swap", "p"]

out = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/qasm")
out.mkdir(parents=True, exist_ok=True)
for name in NAMES:
    for n in (8, 14, 20):
        try:
            circuit = get_benchmark(benchmark=name, level=BenchmarkLevel.ALG, circuit_size=n)
            circuit = transpile(circuit, basis_gates=BASIS, optimization_level=0, seed_transpiler=0)
            text = qasm2.dumps(circuit)
        except Exception as exc:  # noqa: BLE001 - report and continue with the others
            print(f"{name} {n}: skipped ({type(exc).__name__}: {exc})")
            continue
        header = f"// MQT Bench {version('mqt.bench')}, benchmark '{name}', {n} qubits, algorithm level, MIT licence\n"
        (out / f"mqt_{name}_{n}.qasm").write_text(header + text)
        print(name, n, dict(circuit.count_ops()))
