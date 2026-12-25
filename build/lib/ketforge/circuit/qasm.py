"""OpenQASM 2.0 import and export for the commonly used part of the language.

Import supports registers, the ``qelib1.inc`` gates, custom ``gate`` definitions,
``measure``, ``reset``, ``barrier`` and ``if``. ``opaque`` is rejected.
"""

from __future__ import annotations

import ast
import math
import operator
import re

from ..errors import CircuitError
from .circuit import Circuit
from .operations import Barrier, GateOp, Measure, Reset

# qasm name -> (number of controls, ketforge gate, function from parameters to parameters)
_IMPORT = {
    "id": (0, "id", None), "u0": (0, "id", lambda *_: ()),
    "x": (0, "x", None), "y": (0, "y", None), "z": (0, "z", None), "h": (0, "h", None),
    "s": (0, "s", None), "sdg": (0, "sdg", None), "t": (0, "t", None), "tdg": (0, "tdg", None),
    "sx": (0, "sx", None), "sxdg": (0, "sxdg", None),
    "rx": (0, "rx", None), "ry": (0, "ry", None), "rz": (0, "rz", None),
    "p": (0, "p", None), "u1": (0, "p", None),
    "u2": (0, "u", lambda phi, lam: (math.pi / 2, phi, lam)),
    "u3": (0, "u", None), "u": (0, "u", None), "U": (0, "u", None),
    "cx": (1, "x", None), "CX": (1, "x", None), "cy": (1, "y", None), "cz": (1, "z", None),
    "ch": (1, "h", None), "csx": (1, "sx", None), "crx": (1, "rx", None), "cry": (1, "ry", None),
    "crz": (1, "rz", None), "cp": (1, "p", None), "cu1": (1, "p", None), "cu3": (1, "u", None),
    "ccx": (2, "x", None), "ccz": (2, "z", None), "c3x": (3, "x", None), "c4x": (4, "x", None),
    "swap": (0, "swap", None), "cswap": (1, "swap", None), "iswap": (0, "iswap", None),
    "rxx": (0, "rxx", None), "ryy": (0, "ryy", None), "rzz": (0, "rzz", None),
}
_EXPORT = {
    (0, n): n for n in ("id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg",
                        "rx", "ry", "rz", "p", "swap", "rxx", "rzz")
}
_EXPORT |= {(0, "u"): "u3", (1, "x"): "cx", (1, "y"): "cy", (1, "z"): "cz", (1, "h"): "ch",
            (1, "sx"): "csx", (1, "rx"): "crx", (1, "ry"): "cry", (1, "rz"): "crz",
            (1, "p"): "cp", (1, "u"): "cu3", (2, "x"): "ccx", (1, "swap"): "cswap"}

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUNCTIONS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp,
              "ln": math.log, "sqrt": math.sqrt}


def _evaluate(text: str, names: dict) -> float:
    """Evaluate an arithmetic expression without ``eval``."""

    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return math.pi
            if node.id in names:
                return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -walk(node.operand) if isinstance(node.op, ast.USub) else walk(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
            return _FUNCTIONS[node.func.id](*map(walk, node.args))
        raise CircuitError(f"cannot evaluate QASM expression '{text}'")

    try:
        return walk(ast.parse(text.strip().replace("^", "**"), mode="eval").body)
    except SyntaxError as exc:
        raise CircuitError(f"cannot parse QASM expression '{text}'") from exc


def _split_args(text: str) -> list[str]:
    """Split on commas that are not inside parentheses."""
    parts, depth, current = [], 0, ""
    for ch in text:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    return [p.strip() for p in parts + [current] if p.strip()]


def _parse_call(statement: str):
    """'name(params) a, b' -> (name, params text, argument list)."""
    m = re.match(r"([A-Za-z_]\w*)\s*(.*)$", statement, re.S)
    if not m:
        raise CircuitError(f"cannot parse QASM statement '{statement}'")
    name, rest = m.group(1), m.group(2).strip()
    params = ""
    if rest.startswith("("):
        depth = 0
        for i, ch in enumerate(rest):
            depth += (ch == "(") - (ch == ")")
            if depth == 0:
                params, rest = rest[1:i], rest[i + 1:]
                break
    return name, params, _split_args(rest)


def loads(text: str) -> Circuit:
    """Parse OpenQASM 2.0 source."""
    text = re.sub(r"//[^\n]*", "", text)
    if not re.search(r"OPENQASM\s+2(\.0)?\s*;", text):
        raise CircuitError("only OpenQASM 2.0 is supported")
    definitions: dict[str, tuple] = {}

    def take_definition(m):
        name, params, qubits = _parse_call(m.group(1))
        body = [s.strip() for s in m.group(2).split(";") if s.strip()]
        definitions[name] = (_split_args(params), qubits, body)
        return ""

    text = re.sub(r"\bgate\s+([^{]*)\{([^}]*)\}", take_definition, text)
    circuit = Circuit(name="qasm")

    def operand(token):
        m = re.fullmatch(r"([A-Za-z_]\w*)\s*(?:\[\s*(\d+)\s*\])?", token)
        if not m or m.group(1) not in circuit.registers:
            raise CircuitError(f"unknown QASM operand '{token}'")
        register = circuit.registers[m.group(1)]
        return list(register) if m.group(2) is None else [register[int(m.group(2))]]

    def apply(name, values, qubits):
        if name in definitions:
            formal_params, formal_qubits, body = definitions[name]
            if len(values) != len(formal_params) or len(qubits) != len(formal_qubits):
                raise CircuitError(f"wrong number of arguments for gate '{name}'")
            names, lookup = dict(zip(formal_params, values)), dict(zip(formal_qubits, qubits))
            for statement in body:
                inner, inner_params, inner_args = _parse_call(statement)
                if inner == "barrier":
                    continue
                apply(inner, [_evaluate(p, names) for p in _split_args(inner_params)],
                      [lookup[a] for a in inner_args])
            return
        if name not in _IMPORT:
            raise CircuitError(f"unsupported QASM gate '{name}'")
        n_controls, gate, convert = _IMPORT[name]
        values = convert(*values) if convert else values
        circuit.gate(gate, qubits[n_controls:], qubits[:n_controls], tuple(values))

    def run(statement):
        if re.match(r"(OPENQASM|include)\b", statement):
            return
        m = re.fullmatch(r"(qreg|creg)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]", statement)
        if m:
            add = circuit.add_qubits if m.group(1) == "qreg" else circuit.add_clbits
            add(int(m.group(3)), m.group(2))
            return
        m = re.match(r"if\s*\(\s*(\w+)\s*==\s*(\d+)\s*\)\s*(.*)$", statement, re.S)
        if m:
            with circuit.when(circuit.registers[m.group(1)], int(m.group(2))):
                run(m.group(3).strip())
            return
        m = re.match(r"measure\s+(.+?)\s*->\s*(.+)$", statement, re.S)
        if m:
            circuit.measure(operand(m.group(1).strip()), operand(m.group(2).strip()))
            return
        name, params, args = _parse_call(statement)
        operands = [operand(a) for a in args]
        if name == "barrier":
            circuit.barrier(*[q for reg in operands for q in reg])
        elif name == "reset":
            circuit.reset([q for reg in operands for q in reg])
        elif name == "opaque":
            raise CircuitError("opaque gates cannot be simulated")
        else:
            values = [_evaluate(p, {}) for p in _split_args(params)]
            width = max(len(o) for o in operands)
            for i in range(width):  # whole-register operands broadcast
                apply(name, values, [o[i] if len(o) > 1 else o[0] for o in operands])

    for statement in text.split(";"):
        if statement.strip():
            run(statement.strip())
    return circuit


def dumps(circuit: Circuit) -> str:
    """Write OpenQASM 2.0. Raises if an operation has no standard QASM 2 name."""
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{circuit.num_qubits}];"]
    if circuit.num_clbits:
        lines.append(f"creg c[{circuit.num_clbits}];")
    for op in circuit.operations:
        if op.condition is not None:
            raise CircuitError("classical control is not exported to OpenQASM 2; use the JSON format")
        qubits = ",".join(f"q[{q}]" for q in op.qubits)
        if isinstance(op, GateOp):
            key = (len(op.controls), op.gate.name)
            if key not in _EXPORT:
                raise CircuitError(f"gate '{op.name}' has no OpenQASM 2 equivalent; use the JSON format")
            params = f"({','.join(repr(p) for p in op.gate.params)})" if op.gate.params else ""
            lines.append(f"{_EXPORT[key]}{params} {qubits};")
        elif isinstance(op, Measure):
            lines.append(f"measure q[{op.qubit}] -> c[{op.clbit}];")
        elif isinstance(op, (Reset, Barrier)):
            lines.append(f"{op.name} {qubits};")
        else:
            raise CircuitError(f"'{op.name}' cannot be exported to OpenQASM 2")
    return "\n".join(lines) + "\n"
