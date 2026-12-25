"""Adapters that run one ideal circuit on different simulators and return the state.

Each adapter has two steps. ``build`` translates the circuit and is timed separately.
``run`` simulates it and returns amplitudes in ketforge order (qubit 0 lowest).
External packages are imported only when their adapter is created.
"""

from __future__ import annotations

import importlib.util

import numpy as np

from ..backends import MPSBackend, StateVectorBackend
from ..circuit import Barrier, GateOp, Measure
from ..verification import external


def _gates(circuit):
    for op in circuit.operations:
        if isinstance(op, (Barrier, Measure)):
            continue
        if not isinstance(op, GateOp) or op.condition is not None:
            raise ValueError("benchmarks compare unitary circuits only")
        yield op


class KetforgeEngine:
    package = "ketforge"

    def __init__(self, name="ketforge", fusion=0, kernels="auto", dtype="complex128"):
        self.name, self.precision = name, "single" if dtype == "complex64" else "double"
        self.backend = StateVectorBackend(np.dtype(dtype), kernels, fusion)
        self.fusion = fusion

    def build(self, circuit):
        copy = circuit.empty_like()
        copy.operations = list(_gates(circuit))
        return copy

    def run(self, circuit):
        return self.backend.run(circuit, seed=0).state.data


class KetforgeMPS(KetforgeEngine):
    def __init__(self, name="ketforge_mps", cutoff=1e-16):
        self.name, self.precision, self.backend = name, "double", MPSBackend(cutoff=cutoff)

    def run(self, circuit):
        return self.backend.run(circuit, seed=0).state


class AerEngine:
    package = "qiskit-aer"

    def __init__(self, name="aer", precision="double", method="statevector", **options):
        from qiskit_aer import AerSimulator

        self.name, self.precision, self.method = name, precision, method
        self.simulator = AerSimulator(method=method, precision=precision, **options)

    def build(self, circuit):
        qc = external.to_qiskit(circuit)
        if self.method == "statevector":
            qc.save_statevector()
        else:
            qc.save_matrix_product_state()
        return qc

    def run(self, qc):
        # The circuit is run as given. Aer's own gate fusion is on, as it is by default.
        result = self.simulator.run(qc, shots=1).result()
        if not result.success:
            raise RuntimeError(result.status)
        self.reported_seconds = float(result.results[0].time_taken)
        data = result.data(0)
        return np.asarray(data["statevector"]) if self.method == "statevector" else data["matrix_product_state"]


class QulacsEngine:
    name, package, precision = "qulacs", "qulacs", "double"

    def build(self, circuit):
        import qulacs
        from qulacs import gate as g

        qc = qulacs.QuantumCircuit(circuit.num_qubits)
        for op in _gates(circuit):
            t, c, name = list(op.targets), list(op.controls), op.gate.name
            if name == "x" and len(c) == 1:
                qc.add_CNOT_gate(c[0], t[0])
            elif name == "z" and len(c) == 1:
                qc.add_CZ_gate(c[0], t[0])
            elif name in ("x", "y", "z", "h", "s", "t") and not c:
                getattr(qc, f"add_{name.upper()}_gate")(t[0])
            elif name == "swap" and not c:
                qc.add_SWAP_gate(*t)
            else:
                dense = g.DenseMatrix(t if len(t) > 1 else t[0], np.array(op.gate.matrix))
                for q in c:
                    dense.add_control_qubit(q, 1)
                qc.add_gate(dense)
        return qc

    def run(self, qc):
        import qulacs

        state = qulacs.QuantumState(qc.get_qubit_count())
        qc.update_quantum_state(state)
        return state.get_vector()


class CirqEngine:
    name, package, precision = "cirq", "cirq-core", "single"

    def build(self, circuit):
        return external.to_cirq(circuit)

    def run(self, built):
        import cirq

        circuit, qubits = built
        return cirq.Simulator(dtype=np.complex64).simulate(circuit, qubit_order=qubits[::-1]).final_state_vector


class QsimEngine(CirqEngine):
    name, package, precision = "qsim", "qsimcirq", "single"

    def run(self, built):
        import qsimcirq

        from ..benchmarks.harness import thread_count

        circuit, qubits = built
        options = qsimcirq.QSimOptions(cpu_threads=thread_count())
        return qsimcirq.QSimSimulator(options).simulate(circuit, qubit_order=qubits[::-1]).final_state_vector


ENGINES = {
    "ketforge": lambda: KetforgeEngine(),
    "ketforge_fused": lambda: KetforgeEngine("ketforge_fused", fusion=4),
    "ketforge_fused_single": lambda: KetforgeEngine("ketforge_fused_single", fusion=4, dtype="complex64"),
    "ketforge_numpy": lambda: KetforgeEngine("ketforge_numpy", kernels="numpy"),
    "aer": lambda: AerEngine(),
    "aer_single": lambda: AerEngine("aer_single", "single"),
    "qulacs": QulacsEngine,
    "qsim": QsimEngine,
    "cirq": CirqEngine,
    "ketforge_mps": KetforgeMPS,
    "aer_mps": lambda: AerEngine("aer_mps", method="matrix_product_state"),
}

_REQUIRES = {"aer": "qiskit_aer", "aer_single": "qiskit_aer", "aer_mps": "qiskit_aer",
             "qulacs": "qulacs", "qsim": "qsimcirq", "cirq": "cirq"}


def available_engines() -> list[str]:
    return [n for n in ENGINES if n not in _REQUIRES or importlib.util.find_spec(_REQUIRES[n])]
