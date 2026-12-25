"""What the page asks for: one JSON request in, one JSON answer out.

Everything is computed by the normal ketforge engines. The page itself does no physics.
"""

from __future__ import annotations

import math

import numpy as np

from .. import noise as nz
from .. import simulate
from ..circuit import Circuit
from ..errors import ValidationError
from ..gates import library
from ..memory import format_bytes
from ..state import bitstring

MAX_QUBITS = 10
MAX_OPERATIONS = 400
MAX_SHOTS = 100_000

CHANNELS = {
    "depolarizing": nz.depolarizing, "bit_flip": nz.bit_flip, "phase_flip": nz.phase_flip,
    "amplitude_damping": nz.amplitude_damping, "phase_damping": nz.phase_damping,
}
BACKENDS = {
    "auto": "Automatic", "statevector": "State vector", "density_matrix": "Density matrix",
    "trajectories": "Quantum trajectories", "mps": "Matrix product state",
}


def _integer(value, low: int, high: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValidationError(f"{name} must be a whole number from {low} to {high}")
    return value


def _fraction(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValidationError(f"{name} must be between 0 and 1")
    return float(value)


def build_circuit(request: dict) -> Circuit:
    """Circuit from ``{"qubits": n, "operations": [{"name", "targets", "controls", "params"}]}``."""
    n = _integer(request.get("qubits"), 1, MAX_QUBITS, "the number of qubits")
    operations = request.get("operations", [])
    if not isinstance(operations, list) or len(operations) > MAX_OPERATIONS:
        raise ValidationError(f"the page accepts at most {MAX_OPERATIONS} gates")
    circuit = Circuit(n, name="web")
    for op in operations:
        if not isinstance(op, dict) or op.get("name") not in library.DEFINITIONS:
            raise ValidationError("unknown gate")
        params = [float(p) for p in op.get("params", [])]
        if not all(math.isfinite(p) for p in params):
            raise ValidationError("angles must be finite numbers")
        circuit.gate(op["name"], op.get("targets", []), op.get("controls", []), tuple(params))
    return circuit


def build_noise(request: dict):
    settings = request.get("noise") or {}
    kind, strength = settings.get("kind", "none"), _fraction(settings.get("strength", 0), "the noise strength")
    readout = _fraction(settings.get("readout", 0), "the readout error")
    if kind not in ("none", *CHANNELS):
        raise ValidationError("unknown kind of noise")
    model = nz.NoiseModel("web")
    if kind != "none" and strength > 0:
        model.add_channel(CHANNELS[kind](strength))
    if readout > 0:
        model.add_readout_error(nz.ReadoutError(readout))
    return None if model.is_trivial else model


def _angle(value: float) -> str:
    """``pi/4`` where the angle is a simple fraction of pi, else the number."""
    for denominator in (1, 2, 3, 4, 6, 8, 16):
        k = value / math.pi * denominator
        if abs(k - round(k)) < 1e-9 and round(k) != 0:
            top = {1: "pi", -1: "-pi"}.get(round(k), f"{round(k)}*pi")
            return top if denominator == 1 else f"{top}/{denominator}"
    return repr(value)


def python_code(circuit: Circuit, request: dict) -> str:
    """A script that repeats the page's simulation."""
    body = []
    for op in circuit.operations:
        name, controls = op.gate.name, op.controls
        method = "c" * len(controls) + name
        arguments = [_angle(p) for p in op.gate.params] + [str(q) for q in (*controls, *op.targets)]
        if hasattr(circuit, method):
            body.append(f"c.{method}({', '.join(arguments)})")
        else:
            extra = f", {list(controls)}" if controls or op.gate.params else ""
            extra += f", ({', '.join(_angle(p) for p in op.gate.params)},)" if op.gate.params else ""
            body.append(f'c.gate("{name}", {list(op.targets)}{extra})')
    lines = ["import ketforge as kf"]
    if any("pi" in line.split("(", 1)[-1] for line in body):
        lines.append("from math import pi")
    settings, passed = request.get("noise") or {}, ""
    kind, strength, readout = settings.get("kind", "none"), settings.get("strength", 0), settings.get("readout", 0)
    noisy = kind != "none" and strength > 0
    if noisy:
        lines.append("from ketforge import noise")
    lines += ["", f"c = kf.Circuit({circuit.num_qubits}, {circuit.num_qubits})", *body, "c.measure_all()", ""]
    if noisy or readout > 0:
        lines.append("model = kf.NoiseModel()")
        if noisy:
            lines.append(f"model.add_channel(noise.{kind}({strength}))")
        if readout > 0:
            lines.append(f"model.add_readout_error(kf.ReadoutError({readout}))")
        lines.append("")
        passed = ", model"
    backend = request.get("backend", "auto")
    chosen = "" if backend == "auto" else f', backend="{backend}"'
    lines += [f"r = kf.simulate(c{passed}, shots={request.get('shots', 1000)}, seed={request.get('seed', 1)}{chosen})",
              "print(r)"]
    return "\n".join(lines) + "\n"


def run(request: dict) -> dict:
    """Simulate the circuit on the page. Raises a ketforge error with a readable message."""
    if not isinstance(request, dict):
        raise ValidationError("the request must be a JSON object")
    circuit, model = build_circuit(request), build_noise(request)
    n = circuit.num_qubits
    shots = _integer(request.get("shots", 1000), 1, MAX_SHOTS, "the number of shots")
    seed = _integer(request.get("seed", 1), 0, 2**31, "the seed")
    backend = request.get("backend", "auto")
    if backend not in BACKENDS:
        raise ValidationError("unknown method")

    single = lambda letter, q: "I" * (n - 1 - q) + letter + "I" * q
    observables = {f"{letter}{q}": single(letter, q) for q in range(n) for letter in "XYZ"}
    label = str(request.get("observable") or "").strip().upper()
    if label:
        if len(label) != n or set(label) - set("IXYZ"):
            raise ValidationError(f"the observable needs {n} letters from I, X, Y and Z, one for each qubit")
        observables["asked"] = label

    measured = Circuit(n, n, name="web")
    measured.operations = list(circuit.operations)
    result = simulate(measured.measure_all(), model, shots, seed, backend=backend, observables=observables)

    exact = result.probabilities if result.state_exact else None
    if exact is None and result.state_exact and hasattr(result.state, "to_statevector"):
        p = result.state.to_statevector().probabilities()
        exact = {bitstring(i, n): float(v) for i, v in enumerate(p)}
    outcomes = {k: {"count": v} for k, v in result.counts.items()}
    for key, p in (exact or {}).items():
        if p > 1e-12:
            outcomes.setdefault(key, {"count": 0})["probability"] = float(p)
    rows = [{"bits": k, "count": v["count"], "probability": v.get("probability", 0.0 if exact else None)}
            for k, v in outcomes.items()]
    rows.sort(key=lambda r: (-(r["probability"] if exact else r["count"]), r["bits"]))

    values, errors = result.expectations, result.expectation_errors or {}
    plan = result.metadata.get("plan")
    return {
        "outcomes": rows[:16], "hidden_outcomes": max(0, len(rows) - 16), "shots": shots,
        "exact_probabilities": exact is not None,
        "bloch": [[float(np.clip(values[f"{a}{q}"], -1, 1)) for a in "XYZ"] for q in range(n)],
        "observable": {"label": label, "value": float(values["asked"]), "error": float(errors.get("asked", 0.0))}
        if label else None,
        "method": BACKENDS.get(result.backend, result.backend), "backend": result.backend,
        "reason": plan["reason"] if plan else "chosen by you", "accuracy": result.accuracy,
        "milliseconds": 1000 * result.runtime_seconds, "memory": format_bytes(result.memory_bytes),
        "gates": circuit.num_gates, "depth": circuit.depth(), "code": python_code(circuit, request),
    }
