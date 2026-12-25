"""The ``ketforge-circuit`` JSON format, version 1. Documented in docs/circuit_format.md."""

from __future__ import annotations

import json

import numpy as np

from ..errors import CircuitError
from ..gates import Gate
from .circuit import Circuit, Register
from .operations import Barrier, Condition, GateOp, IfElse, Measure, Reset, WhileLoop

FORMAT = "ketforge-circuit"
VERSION = 1


def _encode(op) -> dict:
    d: dict = {"op": "gate" if isinstance(op, GateOp) else op.name}
    if op.condition is not None:
        d["condition"] = {"bits": list(op.condition.bits), "value": op.condition.value}
    if isinstance(op, GateOp):
        d["name"] = op.gate.name
        d["targets"] = list(op.targets)
        if op.controls:
            d["controls"] = list(op.controls)
        if op.gate.params:
            d["params"] = list(op.gate.params)
        if op.gate.name == "unitary":
            d["matrix"] = [[[v.real, v.imag] for v in row] for row in op.gate.matrix.tolist()]
            if op.gate.label:
                d["label"] = op.gate.label
    elif isinstance(op, Measure):
        d["qubit"], d["clbit"] = op.qubit, op.clbit
    elif isinstance(op, Reset):
        d["qubit"] = op.qubit
    elif isinstance(op, Barrier):
        d["qubits"] = list(op.on)
    elif isinstance(op, IfElse):
        d["then"] = [_encode(o) for o in op.then_body]
        d["else"] = [_encode(o) for o in op.else_body]
    elif isinstance(op, WhileLoop):
        d["body"] = [_encode(o) for o in op.body]
        d["max_iterations"] = op.max_iterations
    return d


def _decode(d: dict):
    try:
        kind = d["op"]
        cond = d.get("condition")
        cond = Condition(tuple(cond["bits"]), int(cond["value"])) if cond else None
        if kind == "gate":
            matrix = d.get("matrix")
            if matrix is not None:
                matrix = np.array([[complex(re, im) for re, im in row] for row in matrix])
            gate = Gate(d["name"], tuple(d.get("params", ())), matrix, d.get("label"))
            return GateOp(gate, tuple(d["targets"]), tuple(d.get("controls", ())), condition=cond)
        if kind == "measure":
            return Measure(d["qubit"], d["clbit"], condition=cond)
        if kind == "reset":
            return Reset(d["qubit"], condition=cond)
        if kind == "barrier":
            return Barrier(tuple(d["qubits"]), condition=cond)
        if kind == "if":
            return IfElse(tuple(map(_decode, d["then"])), tuple(map(_decode, d["else"])), condition=cond)
        if kind == "while":
            return WhileLoop(tuple(map(_decode, d["body"])), int(d["max_iterations"]), condition=cond)
    except (KeyError, TypeError) as exc:
        raise CircuitError(f"malformed operation {d!r}: {exc}") from exc
    raise CircuitError(f"unknown operation kind '{kind}'")


def to_dict(circuit: Circuit) -> dict:
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": circuit.name,
        "num_qubits": circuit.num_qubits,
        "num_clbits": circuit.num_clbits,
        "registers": [
            {"name": r.name, "kind": r.kind, "offset": r.offset, "size": r.size}
            for r in circuit.registers.values()
        ],
        "metadata": circuit.metadata,
        "operations": [_encode(op) for op in circuit.operations],
    }


def from_dict(data: dict) -> Circuit:
    if data.get("format") != FORMAT:
        raise CircuitError("this is not a ketforge circuit file")
    if data.get("version") != VERSION:
        raise CircuitError(f"unsupported format version {data.get('version')}")
    circuit = Circuit(name=data.get("name", "circuit"))
    circuit.num_qubits = int(data["num_qubits"])
    circuit.num_clbits = int(data["num_clbits"])
    circuit.registers = {
        r["name"]: Register(r["name"], r["offset"], r["size"], r["kind"]) for r in data.get("registers", [])
    }
    circuit.metadata = dict(data.get("metadata", {}))
    for d in data["operations"]:
        circuit.add(_decode(d))  # add() validates every index
    return circuit


def dumps(circuit: Circuit, indent: int | None = 2) -> str:
    return json.dumps(to_dict(circuit), indent=indent)


def loads(text: str) -> Circuit:
    try:
        return from_dict(json.loads(text))
    except json.JSONDecodeError as exc:
        raise CircuitError(f"invalid JSON: {exc}") from exc


def save(circuit: Circuit, path) -> None:
    """Write a circuit as JSON."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps(circuit))


def load(path) -> Circuit:
    """Load a ``.json`` or ``.qasm`` file."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if str(path).endswith(".qasm"):
        from .qasm import loads as loads_qasm

        return loads_qasm(text)
    return loads(text)
