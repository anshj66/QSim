"""Cost model: predicted run times from kernel timings measured on one machine.

``calibrate`` times each kernel over a range of sizes and stores the table as JSON. A
prediction counts how often a circuit calls each kernel and sums the interpolated
times. Nothing is timed during planning, so the same table always gives the same plan.

A table measured on the development machine ships with the package, so that planning
works right after installation. ``ketforge calibrate`` replaces it for your machine.
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..backends.base import CostEstimate
from ..memory import density_matrix_bytes, statevector_bytes
from . import features as ft

FORMAT_VERSION = 1
_REFERENCE = Path(__file__).with_name("reference_calibration.json")

SV_SIZES = (2, 6, 10, 13, 14, 15, 16, 18, 20, 22)
BATCH_QUBITS = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20)
BONDS = (1, 2, 4, 8, 16, 32, 64, 128)


def calibration_path() -> Path:
    """Where the table for this machine is stored."""
    if os.environ.get("KETFORGE_CALIBRATION"):
        return Path(os.environ["KETFORGE_CALIBRATION"])
    base = os.environ.get("XDG_CACHE_HOME") or os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
    return Path(base) / "ketforge" / "calibration.json"


# --- measuring ---------------------------------------------------------------

def _seconds(function, minimum: float = 1.5e-3, repeats: int = 3) -> float:
    """Fastest average time of one call, using enough calls per sample to beat the clock's noise.

    Other programs can only slow a kernel down, so the minimum is the cleanest estimate.
    """
    function()
    start = time.perf_counter()
    function()
    once = max(time.perf_counter() - start, 1e-7)
    inner = max(1, int(minimum / once))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(inner):
            function()
        samples.append((time.perf_counter() - start) / inner)
    return float(min(samples))


def _kernel_operations(m: int):
    """Representative gates for every kernel kind, at low, middle and high positions."""
    from ..circuit import GateOp
    from ..gates import Gate
    from ..state import random_unitary

    spots = sorted({0, m // 2, m - 1})
    u = Gate("u", (0.4, 0.5, 0.6))
    dense = {k: Gate("unitary", matrix=random_unitary(1 << k, k)) for k in (2, 3, 4)}
    wrap = lambda q, k: tuple((q + j) % m for j in range(k))
    yield "mat1", [GateOp(u, (q,)) for q in spots]
    yield "cmat1", [GateOp(u, (q,), ((q + 1) % m,)) for q in spots]
    for k in (2, 3, 4):
        if m >= k:
            yield f"mat{k}", [GateOp(dense[k], wrap(q, k)) for q in spots]
    yield "scale1", [GateOp(Gate("p", (0.3,)), (q,)) for q in spots]
    yield "scale2", [GateOp(Gate("p", (0.3,)), (q,), ((q + 1) % m,)) for q in spots]
    if m >= 3:
        yield "scale3", [GateOp(Gate("p", (0.3,)), (q,), wrap(q + 1, 2)) for q in spots]
    yield "x", [GateOp(Gate("x"), (q,)) for q in spots]
    yield "cx", [GateOp(Gate("x"), (q,), ((q + 1) % m,)) for q in spots]
    yield "swap", [GateOp(Gate("swap"), wrap(q, 2)) for q in spots]


def calibrate(save: bool = True, progress=None, passes: int = 3, pause: float = 5.0) -> "CostModel":
    """Time the kernels on this machine. Takes about half a minute.

    The whole table is measured ``passes`` times with a pause between, and the fastest
    value of each entry is kept. This filters out phases in which the machine is busy.
    """
    say = progress or (lambda text: None)
    best = None
    for i in range(passes):
        if i:
            time.sleep(pause)
        say(f"pass {i + 1} of {passes}")
        data = _calibrate_once()
        if best is None:
            best = data
            continue
        for group, kinds in data["tables"].items():
            for kind, rows in kinds.items():
                best["tables"][group][kind] = [[x, min(a, b)] for (x, a), (_, b) in zip(best["tables"][group][kind], rows)]
        best["overheads"] = {k: min(v, data["overheads"][k]) for k, v in best["overheads"].items()}
    model = CostModel(best, "calibrated on this machine")
    if save:
        path = calibration_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(best, indent=1))
        say(f"saved to {path}")
        set_cost_model(model)
    return model


def _calibrate_once() -> dict:
    from .. import noise as nz
    from ..backends.mps import MatrixProductState
    from ..backends.trajectories import BATCH_AMPLITUDES, TrajectoryBackend
    from ..benchmarks.harness import environment
    from ..kernels import apply_gate, get_kernels
    from ..observables import PauliString

    kernels = get_kernels("auto")
    rng = np.random.default_rng(0)

    def random_state(size):
        v = rng.standard_normal(size) + 1j * rng.standard_normal(size)
        return v / np.linalg.norm(v)

    table: dict[str, dict[str, list]] = {"kernel": {}, "batched": {}, "mps": {}}
    for m in SV_SIZES:
        state = random_state(1 << m)
        for kind, operations in _kernel_operations(m):
            times = [_seconds(lambda op=op: apply_gate(kernels, state, op.gate, op.targets, op.controls)) for op in operations]
            table["kernel"].setdefault(kind, []).append([m, float(np.mean(times))])

    backend = TrajectoryBackend()
    damping, damping2 = nz.amplitude_damping(0.05), nz.amplitude_damping(0.05).tensor(nz.amplitude_damping(0.05))
    # Probability 1 of a non-identity term, so that a batch of one is timed correctly too.
    never, always, always2 = nz.depolarizing(1e-300), nz.depolarizing(1.0), nz.depolarizing(1.0, 2)
    for n in BATCH_QUBITS:
        dim = 1 << n
        size = max(1, BATCH_AMPLITUDES // dim)
        states = np.concatenate([random_state(dim) for _ in range(size)])
        original = states.copy()
        generator = np.random.default_rng(1)

        def sample(channel, qubits):
            backend._sample_channel(states, dim, channel, qubits, generator.random(size))

        rows = {
            "select": lambda: sample(never, (n // 2,)),
            "mixed1": lambda: sample(always, (n // 2,)),
            "mixed2": lambda: sample(always2, (0, n - 1)),
            "kraus1": lambda: sample(damping, (n // 2,)),
            "kraus2": lambda: sample(damping2, (0, n - 1)),
            "pauli": lambda: backend._expectations(states, dim, PauliString("Z" * n)),
        }
        for kind, function in rows.items():
            states[:] = original
            table["batched"].setdefault(kind, []).append([n, _seconds(function)])

    unitary = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))[0]
    local = unitary[:2, :2]
    z = np.diag([1.0, -1.0])
    for chi in BONDS:
        def chain():
            """Four sites whose bonds have dimension chi, centred on site 1."""
            mps = MatrixProductState(4, max_bond=chi)
            shape = lambda l, r: rng.standard_normal((l, 2, r)) + 1j * rng.standard_normal((l, 2, r))
            mps.tensors = [shape(1, chi), shape(chi, chi), shape(chi, chi), shape(chi, 1)]
            mps.tensors[1] /= np.linalg.norm(mps.tensors[1])
            mps.centre = 1
            return mps

        base = chain()

        def fresh(action):
            def call():
                mps = base.copy()
                action(mps)
            return call

        entries = {
            "block2": fresh(lambda s: s._apply_block(unitary, 1, 2)),
            "move": fresh(lambda s: s._move_centre(2)),
            "local": fresh(lambda s: s.apply_1q(local, 1)),
            "kraus": fresh(lambda s: s.apply_kraus(damping.kraus, 1, 0.5)),
            "transfer": fresh(lambda s: s._transfer({1: z})),
        }
        for kind, function in entries.items():
            table["mps"].setdefault(kind, []).append([math.log2(chi), _seconds(function)])

    data = {"format": FORMAT_VERSION, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "machine": environment(), "corrections": {}, "overheads": {}, "tables": table}
    data["overheads"] = _measure_overheads(CostModel(data))
    return data


def _measure_overheads(model: "CostModel") -> dict:
    """Seconds per circuit step that the kernel tables miss: dispatch, noise lookup, random numbers.

    Measured on a tiny circuit, where kernels take almost no time.
    """
    from .. import noise as nz
    from ..backends import DensityMatrixBackend, StateVectorBackend, TrajectoryBackend
    from ..backends.density_matrix import merged_superoperator
    from ..benchmarks.circuits import brickwork

    c = brickwork(4, 12, 1)
    noise = nz.NoiseModel().add_channel(nz.amplitude_damping(0.01))
    f = ft.extract(c, noise)
    steps = f.num_gates + f.num_channels
    label = "ZZII"
    runs = {
        "statevector": (lambda: StateVectorBackend().run(c, observables=label, seed=0), f.num_gates, model.statevector(c)),
        "density_matrix": (lambda: DensityMatrixBackend().run(c, noise, observables=label, seed=0), steps,
                           model.density_matrix(c, noise)),
        "trajectories": (lambda: TrajectoryBackend().run(c, noise, observables=label, seed=0, trajectories=50), steps,
                         model.trajectories(c, noise, 50)),
    }
    out = {name: max(0.0, _seconds(run) - e.seconds) / count for name, (run, count, e) in runs.items()}
    one = next(op for op in c.operations if len(op.qubits) == 1)
    two = next(op for op in c.operations if len(op.qubits) == 2)
    out["merge1"] = _seconds(lambda: merged_superoperator(one, noise.channels_for(one)))
    out["merge2"] = _seconds(lambda: merged_superoperator(two, noise.channels_for(two)))
    return out


# --- predicting ---------------------------------------------------------------

class CostModel:
    """Interpolates a calibration table. All times are in seconds."""

    def __init__(self, data: dict, source: str = "given"):
        if data.get("format") != FORMAT_VERSION:
            raise ValueError("unsupported calibration format; run 'ketforge calibrate' again")
        self.data, self.source = data, source
        self.corrections = dict(data.get("corrections", {}))
        self.overheads = dict(data.get("overheads", {}))
        self._tables = {
            group: {kind: (np.array([p[0] for p in rows], dtype=float), np.log(np.array([p[1] for p in rows], dtype=float)))
                    for kind, rows in kinds.items()}
            for group, kinds in data["tables"].items()
        }
        self._cache: dict = {}

    @classmethod
    def load(cls, path, source=None) -> "CostModel":
        return cls(json.loads(Path(path).read_text()), source or f"loaded from {path}")

    def with_corrections(self, corrections: dict) -> "CostModel":
        """The same table with a multiplicative factor per method."""
        return CostModel(self.data | {"corrections": dict(corrections)}, self.source)

    def _lookup(self, group: str, kind: str, x: float, growth: float) -> float:
        """Interpolate log(time) in x, and extrapolate with 2^growth per unit of x."""
        key = (group, kind, x)
        if key not in self._cache:
            xs, logs = self._tables[group][kind]
            if x > xs[-1]:
                value = logs[-1] + growth * math.log(2) * (x - xs[-1])
            else:
                value = float(np.interp(x, xs, logs))
            self._cache[key] = math.exp(value)
        return self._cache[key]

    def gate(self, key, m: float) -> float:
        """One gate of the given kind (see :func:`features.gate_kind`) on 2^m amplitudes."""
        kind, shift, factor = key
        return factor * self._lookup("kernel", kind, max(m - shift, 0), 1.0)

    def batched(self, kind: str, n: int) -> float:
        return self._lookup("batched", kind, n, 1.0)

    def tensor(self, kind: str, left: float, right: float) -> float:
        """One MPS step between bonds of dimension ``left`` and ``right``."""
        factor = 1.0
        if kind.startswith("block") and kind != "block2":
            factor, kind = 4.0 ** (int(kind[5:]) - 2), "block2"
        # Factorizations cost about left * right * min(left, right).
        chi = (left * right * min(left, right)) ** (1 / 3)
        return factor * self._lookup("mps", kind, math.log2(max(chi, 1.0)), 2.0 if kind == "local" else 3.0)

    # --- backends -----------------------------------------------------------

    # Pass ``features`` when several estimates share a circuit; reading it again takes time.

    def statevector(self, circuit, features=None) -> CostEstimate:
        f = features or ft.extract(circuit)
        n = circuit.num_qubits
        seconds = sum(count * self.gate(key, n) for key, count in f.gates.items())
        seconds += f.num_gates * self.overheads.get("statevector", 0.0)
        return CostEstimate("statevector", seconds * self.corrections.get("statevector", 1.0), statevector_bytes(n),
                            complexity=f"{f.num_gates} gates on 2^{n} amplitudes")

    def density_matrix(self, circuit, noise=None, features=None) -> CostEstimate:
        f = features or ft.extract(circuit, noise)
        n = circuit.num_qubits
        seconds = sum(count * self.gate(key, 2 * n) for key, count in f.density.items())
        seconds += (f.num_gates + f.num_channels) * self.overheads.get("density_matrix", 0.0)
        seconds += sum(count * self.overheads.get(f"merge{width}", 0.0) for width, count in f.merges.items())
        return CostEstimate("density_matrix", seconds * self.corrections.get("density_matrix", 1.0),
                            density_matrix_bytes(n),
                            complexity=f"{sum(f.density.values())} kernel calls on 4^{n} entries")

    def trajectory_batch(self, features, n: int, size: int, observable_terms: int = 0) -> float:
        """Seconds for one batch of ``size`` trajectories."""
        from ..backends.trajectories import BATCH_AMPLITUDES

        full = max(1, BATCH_AMPLITUDES >> n)
        share = size / full
        m = math.log2(size) + n
        seconds = sum(count * self.gate(key, m) for key, count in features.gates.items())
        # Batched kernels were timed on full batches; part of that time is a fixed call cost.
        fixed = self.batched("select", BATCH_QUBITS[-1])
        scale = lambda t: fixed + max(t - fixed, 0) * share if full > 1 else t
        for channel, count in features.channels.items():
            if channel.kraus:
                seconds += count * scale(self.batched("kraus1" if channel.width == 1 else "kraus2", n))
            else:
                select = scale(self.batched("select", n))
                apply = scale(self.batched("mixed1" if channel.width == 1 else "mixed2", n))
                seconds += count * (select + channel.probability * max(apply - select, 0))
        seconds += (features.num_gates + features.num_channels) * self.overheads.get("trajectories", 0.0)
        return seconds + observable_terms * scale(self.batched("pauli", n))

    def trajectories(self, circuit, noise=None, trajectories: int = 1000, observable_terms: int = 1,
                     features=None) -> CostEstimate:
        from ..backends.trajectories import BATCH_AMPLITUDES

        f = features or ft.extract(circuit, noise)
        n = circuit.num_qubits
        full = max(1, BATCH_AMPLITUDES >> n)
        batches, rest = divmod(int(trajectories), full)
        seconds = batches * self.trajectory_batch(f, n, full, observable_terms) if batches else 0.0
        if rest:
            seconds += self.trajectory_batch(f, n, rest, observable_terms)
        size = min(full, trajectories)
        return CostEstimate("trajectories", seconds * self.corrections.get("trajectories", 1.0),
                            size * statevector_bytes(n), sampling_error=1 / math.sqrt(trajectories),
                            complexity=f"{trajectories} trajectories x {f.num_gates + f.num_channels} steps on 2^{n} amplitudes")

    def work_seconds(self, work) -> float:
        """Price a list of ``(kind, left bond, right bond)`` steps."""
        return sum(self.tensor(kind, left, right) for kind, left, right in work) * self.corrections.get("mps", 1.0)

    def mps(self, circuit, noise=None, *, trajectories=None, max_bond=None, cutoff=0.0,
            assume: str = "structure") -> CostEstimate:
        """Cost from a bond-dimension profile that is known before running.

        assume : ``'structure'`` uses an upper bound from gate positions and operator
            Schmidt ranks. ``'volume'`` assumes the largest possible bonds. ``'product'``
            assumes no entanglement, which gives a lower bound on the time.
        """
        work, peak, memory = ft.mps_work(circuit, noise, max_bond, assume)
        runs = trajectories or 1
        return CostEstimate("mps", runs * self.work_seconds(work), int(memory),
                            sampling_error=1 / math.sqrt(runs) if trajectories else 0.0,
                            complexity=f"{runs} run(s), bond dimension at most {peak:.0f}",
                            details={"bond_bound": float(peak), "assumption": assume})


_current: CostModel | None = None


def get_cost_model() -> CostModel:
    """This machine's table if one was measured, otherwise the shipped reference table."""
    global _current
    if _current is None:
        path = calibration_path()
        if path.exists():
            try:
                _current = CostModel.load(path, "calibrated on this machine")
            except (ValueError, KeyError, OSError):
                _current = None
        if _current is None:
            _current = CostModel.load(
                _REFERENCE, "shipped reference table, measured on another machine; run 'ketforge calibrate'")
    return _current


def set_cost_model(model: CostModel | None) -> None:
    """Use a given model, or ``None`` to load it from disk again."""
    global _current
    _current = model
