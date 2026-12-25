"""Translation to Qiskit and Cirq, used only to compare results with ketforge."""

from __future__ import annotations

import numpy as np

from ..circuit import Barrier, GateOp, Measure


def to_qiskit(circuit, measure: bool = False):
    """Qiskit uses the same bit order (qubit 0 least significant)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate

    qc = QuantumCircuit(circuit.num_qubits, circuit.num_clbits if measure else 0)
    for op in circuit.operations:
        if isinstance(op, Barrier):
            continue
        if isinstance(op, Measure):
            if measure:
                qc.measure(op.qubit, op.clbit)
            continue
        if not isinstance(op, GateOp) or op.condition is not None:
            raise ValueError("only gates and final measurements are translated")
        _append_qiskit(qc, op, UnitaryGate)
    return qc


def _append_qiskit(qc, op, UnitaryGate):
    """Named methods where they exist, so simulators can use their fast paths."""
    key, q, a = (len(op.controls), op.gate.name), op.qubits, op.gate.params
    named = {
        (0, "id"): "id", (0, "x"): "x", (0, "y"): "y", (0, "z"): "z", (0, "h"): "h", (0, "s"): "s",
        (0, "sdg"): "sdg", (0, "t"): "t", (0, "tdg"): "tdg", (0, "sx"): "sx", (0, "sxdg"): "sxdg",
        (0, "rx"): "rx", (0, "ry"): "ry", (0, "rz"): "rz", (0, "p"): "p", (0, "u"): "u",
        (0, "swap"): "swap", (0, "iswap"): "iswap", (0, "rxx"): "rxx", (0, "ryy"): "ryy",
        (0, "rzz"): "rzz", (1, "x"): "cx", (1, "y"): "cy", (1, "z"): "cz", (1, "h"): "ch",
        (1, "rx"): "crx", (1, "ry"): "cry", (1, "rz"): "crz", (1, "p"): "cp",
        (2, "x"): "ccx", (1, "swap"): "cswap",
    }
    if key in named:
        getattr(qc, named[key])(*a, *q)
    else:
        qc.append(UnitaryGate(op.matrix()), list(q))


def qiskit_state(circuit) -> np.ndarray:
    from qiskit.quantum_info import Statevector

    return np.asarray(Statevector(to_qiskit(circuit)).data)


def to_cirq(circuit):
    """Cirq circuit on line qubits, where line qubit ``i`` is ketforge qubit ``i``."""
    import cirq

    qubits = cirq.LineQubit.range(circuit.num_qubits)
    ops = []
    for op in circuit.operations:
        if isinstance(op, (Barrier, Measure)):
            continue
        if not isinstance(op, GateOp) or op.condition is not None:
            raise ValueError("only gates are translated")
        # Cirq reads the first qubit as the most significant matrix bit.
        targets = [qubits[t] for t in reversed(op.targets)]
        name = op.gate.name
        fixed = {"x": cirq.X, "y": cirq.Y, "z": cirq.Z, "h": cirq.H, "s": cirq.S, "t": cirq.T,
                 "swap": cirq.SWAP, "iswap": cirq.ISWAP}
        gate = fixed.get(name) or cirq.MatrixGate(np.array(op.gate.matrix))
        operation = gate(*targets)
        ops.append(operation.controlled_by(*[qubits[c] for c in op.controls]) if op.controls else operation)
    return cirq.Circuit(ops), qubits


def cirq_state(circuit) -> np.ndarray:
    """Final state from Cirq in ketforge's bit order: the qubit order is reversed."""
    import cirq

    c, qubits = to_cirq(circuit)
    result = cirq.Simulator(dtype=np.complex128).simulate(c, qubit_order=qubits[::-1])
    return np.asarray(result.final_state_vector)
