"""The contract every simulation backend implements, and the structured result it returns."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..errors import UnsupportedError, ValidationError
from ..memory import format_bytes
from ..observables import as_observable
from ..state import bitstring


@dataclass(frozen=True)
class Support:
    """Whether a backend can run a circuit. Truthy when it can."""

    ok: bool
    reason: str = ""

    def __bool__(self):
        return self.ok


@dataclass(frozen=True)
class CostEstimate:
    """Predicted cost of a run. ``seconds`` comes from this machine's calibration."""

    backend: str
    seconds: float
    memory_bytes: int
    sampling_error: float = 0.0
    truncation_error: float = 0.0
    complexity: str = ""
    details: dict = field(default_factory=dict)


@dataclass
class Result:
    """Everything a run produced, with its accuracy stated explicitly.

    ``state_exact``
        The evolution had no truncation and no trajectory sampling, so ``state``,
        ``probabilities`` and ``expectations`` are exact up to rounding.
    ``exact``
        Nothing in the result is sampled or truncated. Always ``False`` when
        ``counts`` is present, because counts are random samples.
    ``sampling_error``
        Largest standard error among the sampled quantities, 0 if none are sampled.
    ``truncation_error``
        Estimated infidelity caused by discarding singular values, 0 if none were.
    ``numerical_error``
        Estimated rounding error of the state in 2-norm. An estimate, not a bound.
    """

    backend: str
    num_qubits: int
    precision: str
    seed: int | None
    runtime_seconds: float
    memory_bytes: int
    state: object = None
    counts: dict[str, int] | None = None
    shots: int | None = None
    probabilities: dict[str, float] | None = None
    expectations: dict[str, float] | None = None
    expectation_errors: dict[str, float] | None = None
    sampling_error: float = 0.0
    truncation_error: float = 0.0
    numerical_error: float = 0.0
    state_exact: bool = True
    metadata: dict = field(default_factory=dict)

    @property
    def exact(self) -> bool:
        return (self.state_exact and self.counts is None and self.sampling_error == 0.0
                and not self.metadata.get("sampled_outcomes"))

    @property
    def accuracy(self) -> str:
        """One-line description of what kind of answer this is."""
        parts = []
        if self.metadata.get("trajectories"):
            parts.append(f"average over {self.metadata['trajectories']} random trajectories")
        if not self.state_exact and self.truncation_error > 0:
            parts.append(f"truncated state, estimated infidelity {self.truncation_error:.2e}")
        if self.counts is not None:
            parts.append("sampled counts")
        if self.metadata.get("sampled_outcomes") and self.counts is None:
            parts.append("state for one sampled measurement record")
        if not parts:
            return "exact up to floating-point rounding"
        return ("approximate: " if not self.state_exact else "exact evolution, ") + ", ".join(parts)

    def expectation(self, name) -> float:
        return self.expectations[name if isinstance(name, str) else observable_name(name)]

    def most_frequent(self) -> str:
        if not self.counts:
            raise ValidationError("this result has no counts")
        return max(sorted(self.counts), key=self.counts.get)

    def to_dict(self) -> dict:
        """JSON-friendly summary. The state itself is left out."""
        return {
            "backend": self.backend, "num_qubits": self.num_qubits, "precision": self.precision,
            "seed": self.seed, "shots": self.shots, "exact": self.exact,
            "state_exact": self.state_exact, "accuracy": self.accuracy,
            "runtime_seconds": self.runtime_seconds, "memory_bytes": self.memory_bytes,
            "sampling_error": self.sampling_error, "truncation_error": self.truncation_error,
            "numerical_error": self.numerical_error, "counts": self.counts,
            "probabilities": self.probabilities, "expectations": self.expectations,
            "expectation_errors": self.expectation_errors,
            "metadata": {k: v for k, v in self.metadata.items() if _is_plain(v)},
        }

    def __repr__(self):
        lines = [f"Result({self.backend}, {self.num_qubits} qubits, {self.precision})",
                 f"  accuracy: {self.accuracy}",
                 f"  errors: sampling {self.sampling_error:.2e}, truncation {self.truncation_error:.2e}, "
                 f"rounding {self.numerical_error:.2e}",
                 f"  cost: {self.runtime_seconds * 1e3:.2f} ms, {format_bytes(self.memory_bytes)}, seed {self.seed}"]
        if self.counts:
            top = sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
            lines.append("  counts: " + ", ".join(f"{k}: {v}" for k, v in top) + (" ..." if len(self.counts) > 8 else ""))
        for name, value in (self.expectations or {}).items():
            err = (self.expectation_errors or {}).get(name, 0.0)
            lines.append(f"  <{name}> = {value:.6f}" + (f" +- {err:.6f}" if err else ""))
        return "\n".join(lines)


def _is_plain(value) -> bool:
    if isinstance(value, (str, int, float, bool, type(None))):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_plain(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_plain(v) for k, v in value.items())
    return False


def observable_name(observable) -> str:
    return getattr(observable, "label", None) or repr(observable)


def normalize_observables(observables) -> dict:
    """Accept one observable, a list, or a dict of names to observables."""
    if observables is None or (isinstance(observables, (dict, list, tuple)) and not observables):
        return {}
    if isinstance(observables, dict) and all(
        isinstance(v, (int, float, complex)) for v in observables.values()
    ):
        observables = [observables]  # a single {label: coefficient} sum
    if isinstance(observables, dict):
        return {name: as_observable(o) for name, o in observables.items()}
    if not isinstance(observables, (list, tuple)):
        observables = [observables]
    return {(o if isinstance(o, str) else observable_name(as_observable(o))): as_observable(o) for o in observables}


def resolve_seed(seed) -> int:
    """Turn ``None`` into a fresh recorded seed, so that every run can be repeated."""
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, np.uint32)[0])
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValidationError("seed must be a non-negative integer or None")
    return int(seed)


def rounding_estimate(dtype, num_gates: int, drift: float = 0.0) -> float:
    """Machine epsilon times sqrt(gates), or the measured norm drift if that is larger."""
    return float(max(np.finfo(dtype).eps * math.sqrt(num_gates + 1), abs(drift)))


def register_string(value: int, num_clbits: int) -> str:
    return bitstring(value, num_clbits)


class Backend(ABC):
    """Interface shared by all engines.

    ``run`` returns a :class:`Result`. ``supports`` never raises: it explains.
    """

    name = "backend"

    @abstractmethod
    def supports(self, circuit, noise=None) -> Support:
        """Whether this backend can run the circuit, with a reason if it cannot."""

    @abstractmethod
    def estimate(self, circuit, noise=None, **options) -> CostEstimate:
        """Predicted time, memory and error. Does not run the circuit."""

    @abstractmethod
    def run(self, circuit, noise=None, shots=None, seed=None, **options) -> Result:
        """Simulate the circuit."""

    def _require_support(self, circuit, noise) -> None:
        support = self.supports(circuit, noise)
        if not support:
            raise UnsupportedError(f"the {self.name} backend cannot run this circuit: {support.reason}")


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.seconds = time.perf_counter() - self.start
