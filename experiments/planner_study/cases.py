"""Random cases of the planner study, fixed by their seeds."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ketforge import Circuit, NoiseModel, noise as nz
from ketforge.backends import DensityMatrixBackend
from ketforge.backends.tensor_network import light_cone
from ketforge.benchmarks import circuits as bc
from ketforge.circuit import GateOp
from ketforge.errors import MemoryLimitError
from ketforge.observables import PauliString
from ketforge.verification.propagation import propagate

TRAINING = ("brickwork", "hardware_efficient", "qaoa")
HELD_OUT = ("ising", "random_pairs", "clifford", "ghz", "qft")
MAX_PREDICTED_SECONDS = 10.0
MAX_CONE = 11


@dataclass
class Case:
    name: str
    family: str
    split: str
    circuit: Circuit
    noise: NoiseModel
    observable: str
    eps: float
    parameters: dict
    exact: float | None = None
    reference: str | None = None


def middle_pair(n: int, letter: str = "Z") -> str:
    return "".join(letter if q in (n // 2, n // 2 - 1) else "I" for q in range(n - 1, -1, -1))


def clifford_circuit(n: int, depth: int, seed: int, all_to_all: bool) -> Circuit:
    """Random single-qubit Cliffords and CZ gates."""
    rng = np.random.default_rng(seed)
    c = Circuit(n, name="clifford")
    words = ((), ("h",), ("s",), ("h", "s"), ("s", "h"), ("h", "s", "h"))
    for layer in range(depth):
        for q in range(n):
            for g in words[rng.integers(6)]:
                c.gate(g, q)
        if all_to_all:
            order = [int(q) for q in rng.permutation(n)]
            pairs = list(zip(order[::2], order[1::2]))
        else:
            pairs = [(q, q + 1) for q in range(layer % 2, n - 1, 2)]
        for a, b in pairs:
            c.cz(a, b)
    return c


def propagate_forward(circuit: Circuit, label: str) -> str:
    """C P C^dagger for a Clifford circuit, up to sign: an observable with value +-1."""
    from ketforge.gates import controlled_matrix
    from ketforge.verification.propagation import adjoint_transfer

    letters = {q: "IXYZ".index(PauliString(label).letter(q)) for q in range(circuit.num_qubits)}
    for op in circuit.operations:
        u = controlled_matrix(op.gate.matrix, len(op.controls))
        transfer = adjoint_transfer([u.conj().T])
        local = sum(letters[q] << (2 * j) for j, q in enumerate(op.qubits))
        image = int(np.argmax(np.abs(transfer[:, local])))
        assert abs(abs(transfer[image, local]) - 1) < 1e-12, "not a Clifford gate"
        for j, q in enumerate(op.qubits):
            letters[q] = (image >> (2 * j)) & 3
    return "".join("IXYZ"[letters[q]] for q in range(circuit.num_qubits - 1, -1, -1))


def noise_model(kind: str, p: float) -> NoiseModel:
    m = NoiseModel(kind)
    if kind == "depolarizing":
        return m.add_channel(nz.depolarizing(p / 5), arity=1).add_channel(nz.depolarizing(p, 2), arity=2)
    if kind == "local_depolarizing":
        return m.add_channel(nz.depolarizing(p))
    if kind == "amplitude_damping":
        return m.add_channel(nz.amplitude_damping(p))
    if kind == "phase_damping":
        return m.add_channel(nz.phase_damping(p))
    if kind == "thermal":  # gate time 1, T1 = 1/p, T2 = 1.2 T1
        return m.add_channel(nz.thermal_relaxation(1 / p, 1.2 / p, 1.0))
    raise ValueError(kind)


def draw(family: str, index: int) -> Case:
    """The ``index``-th random draw of a family."""
    code = (TRAINING + HELD_OUT).index(family)
    rng = np.random.default_rng([2026, code, index])
    n = int(rng.integers(4, 21))
    seed = int(rng.integers(2**31))
    kind = str(rng.choice(["local_depolarizing", "amplitude_damping", "phase_damping", "thermal"]))
    p = float(10 ** rng.uniform(-3, math.log10(0.03)))
    eps = float(10 ** rng.uniform(math.log10(0.002), -1))
    depth = int(rng.integers(2, 13))
    observable = middle_pair(n)
    if family == "brickwork":
        c = bc.brickwork(n, depth, seed)
    elif family == "hardware_efficient":
        depth = max(1, depth // 2)
        c = bc.hardware_efficient(n, depth, seed)
    elif family == "qaoa":
        depth = max(1, depth // 3)
        c = bc.qaoa_ring(n, depth, seed)
    elif family == "ising":
        c = bc.ising_trotter(n, depth, float(rng.uniform(0.05, 0.4)), float(rng.uniform(0.5, 1.5)))
    elif family == "random_pairs":
        c = bc.random_pairs(n, depth, seed)
    elif family == "clifford":
        kind = "local_depolarizing" if kind != "phase_damping" else kind  # keeps the reference exact
        c = clifford_circuit(n, depth, seed, bool(rng.integers(2)))
        observable = propagate_forward(c, "I" * (n - 1) + "Z")
    elif family == "ghz":
        c = bc.ghz(n)
        observable = "X" * n
    elif family == "qft":
        c = bc.qft(n, seed)
        observable = middle_pair(n, "X")
    else:
        raise ValueError(family)
    return Case(f"{family}_{index:03d}", family, "training" if family in TRAINING else "held_out", c,
                noise_model(kind, p), observable, eps,
                {"n": n, "depth": depth, "noise": kind, "strength": p, "seed": seed})


def exact_value(case: Case) -> tuple[float, str] | None:
    """Reference value without sampling or truncation, or ``None`` if out of reach."""
    pauli = PauliString(case.observable)
    try:  # preferred, because it shares no code with the methods under test
        return propagate(case.circuit, pauli, case.noise, max_terms=20_000), "Pauli propagation"
    except MemoryLimitError:
        pass
    cone, active = light_cone(case.circuit, pauli.support)
    if len(active) <= MAX_CONE:
        where = {q: i for i, q in enumerate(active)}
        small = Circuit(len(active))
        small.operations = [GateOp(op.gate, tuple(where[q] for q in op.targets), tuple(where[q] for q in op.controls))
                            for op in cone.operations]
        label = "".join(pauli.letter(q) for q in reversed(active))
        r = DensityMatrixBackend().run(small, case.noise, observables=label, keep_state=False)
        return r.expectations[label], "density matrix of the light cone"
    try:
        return propagate(case.circuit, pauli, case.noise, max_terms=1_000_000), "Pauli propagation"
    except MemoryLimitError:
        return None


def admissible(case: Case, model) -> bool:
    """Apply the two exclusion rules and fill in the reference value."""
    runs = max(100, math.ceil((1.96 * 0.5 / case.eps) ** 2))
    n = case.circuit.num_qubits
    options = [model.trajectories(case.circuit, case.noise, runs).seconds,
               model.mps(case.circuit, case.noise, trajectories=runs).seconds]
    if n <= 13:
        options.append(model.density_matrix(case.circuit, case.noise).seconds)
    if min(options) > MAX_PREDICTED_SECONDS:
        return False
    found = exact_value(case)
    if found is None:
        return False
    case.exact, case.reference = found
    return True


def collect(families, per_family: int, model, log=lambda text: None) -> list[Case]:
    """The first ``per_family`` admissible draws of each family."""
    out = []
    for family in families:
        index = kept = 0
        while kept < per_family:
            case = draw(family, index)
            index += 1
            if admissible(case, model):
                out.append(case)
                kept += 1
        log(f"{family}: {kept} cases from {index} draws")
    return out
