"""Choose a simulation method for a circuit, a noise model and an accuracy target.

For noisy expectation values the planner splits the allowed error ``eps`` as

    truncation bias + z * sigma / sqrt(R)  <=  eps

and minimizes ``R * (time per trajectory)`` over the engines and the MPS cutoffs. A
density matrix has neither error term, so it competes on time alone. ``sigma`` and the
bias come from a short pilot run. Times come from the calibration table, never from a
clock, so the same circuit, configuration and seed always produce the same plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.special import ndtri, stdtrit

from ..backends import DensityMatrixBackend, MPSBackend, StateVectorBackend, TrajectoryBackend
from ..backends.base import CostEstimate, Result, normalize_observables, resolve_seed
from ..circuit import GateOp
from ..errors import MemoryLimitError, ValidationError
from ..memory import format_bytes, get_memory_limit
from ..observables import PauliSum, observable_bound
from . import features as ft
from .cost import get_cost_model


@dataclass(frozen=True)
class PlannerConfig:
    """Settings of the planner. The three switches exist for the ablation study.

    confidence : probability that each sampled value lands within the target error.
    pilot_trajectories : size of the first pilot stage. Its samples are reused.
    probe_trajectories : trajectories per cutoff when measuring MPS truncation.
    cutoffs : MPS cutoffs to consider, tightest first.
    prior_weight : pseudo-samples of worst-case variance mixed into the pilot estimate.
        This protects against a pilot that saw no noise event by chance.
    default_error : target used for noisy expectation values if none is given.
    exact_slack_seconds : extra time worth paying for an exact answer. The study sets it
        to 0, because it asks for the fastest method only.
    """

    confidence: float = 0.95
    pilot_trajectories: int = 100
    probe_trajectories: int = 4
    cutoffs: tuple = (1e-10, 1e-7, 1e-5, 1e-4, 1e-3)
    prior_weight: float = 2.0
    default_error: float = 0.01
    exact_slack_seconds: float = 0.05
    use_pilot: bool = True
    use_entanglement: bool = True
    adaptive_allocation: bool = True


@dataclass(frozen=True)
class Candidate:
    """One method considered by the planner."""

    backend: str
    feasible: bool
    estimate: CostEstimate | None = None
    trajectories: int | None = None
    options: dict = field(default_factory=dict)
    truncation_bias: float = 0.0
    note: str = ""


@dataclass(frozen=True)
class Plan:
    backend: str
    options: dict
    trajectories: int | None
    seed: int
    target_error: float | None
    confidence: float
    predicted: CostEstimate
    error_budget: dict
    candidates: tuple[Candidate, ...]
    reason: str
    pilot: dict = field(default_factory=dict)
    calibration: str = ""

    def explain(self) -> str:
        """Human-readable account of the decision."""
        lines = [f"Use {self.backend}: {self.reason}"]
        if self.trajectories:
            lines.append(f"  trajectories: {self.trajectories}")
        if self.target_error is not None:
            b = self.error_budget
            lines.append(f"  error target {self.target_error:g} at {self.confidence:.0%} confidence: "
                         f"sampling {b.get('sampling', 0):.2e}, truncation {b.get('truncation', 0):.2e}")
        lines.append("  options considered:")
        for c in self.candidates:
            if c.estimate is None:
                lines.append(f"    {c.backend:15s} not used: {c.note}")
                continue
            text = (f"    {c.backend:15s} {c.estimate.seconds:9.3g} s, {format_bytes(c.estimate.memory_bytes)}"
                    + (f", {c.trajectories} trajectories" if c.trajectories else "")
                    + (f", cutoff {c.options['cutoff']:g}" if c.options.get("cutoff") else ""))
            lines.append(text + ("" if c.feasible else "  (not used)") + (f"  [{c.note}]" if c.note else ""))
        lines.append(f"  cost model: {self.calibration}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "backend": self.backend, "options": dict(self.options), "trajectories": self.trajectories,
            "seed": self.seed, "target_error": self.target_error, "confidence": self.confidence,
            "predicted_seconds": float(self.predicted.seconds), "predicted_memory_bytes": int(self.predicted.memory_bytes),
            "error_budget": {k: float(v) for k, v in self.error_budget.items()}, "reason": self.reason,
            "pilot": {k: v for k, v in self.pilot.items() if k != "seconds"},  # wall time is not reproducible
            "candidates": [
                {"backend": c.backend, "feasible": c.feasible, "trajectories": c.trajectories,
                 "seconds": float(c.estimate.seconds) if c.estimate else None,
                 "memory_bytes": int(c.estimate.memory_bytes) if c.estimate else None,
                 "options": dict(c.options), "truncation_bias": float(c.truncation_bias), "note": c.note}
                for c in self.candidates],
            "calibration": self.calibration,
        }


class _WorkLimit(Exception):
    """Raised inside a probe when its predicted cost exceeds the allowance."""


class _Meter:
    """Stands in for the MPS work log and adds up predicted seconds."""

    def __init__(self, model, limit):
        self.model, self.limit, self.total = model, limit, 0.0
        self.factor = model.corrections.get("mps", 1.0)

    def append(self, step):
        self.total += self.factor * self.model.tensor(*step)
        if self.total > self.limit:
            raise _WorkLimit


@dataclass
class _Probe:
    cutoff: float
    seconds: float  # predicted, per trajectory
    values: np.ndarray  # (trajectories, observables)
    infidelity: float
    peak_bond: int
    memory: int
    bias: float = 0.0


class _Sampler:
    """Trajectories of one engine, collected in stages and pooled.

    The variance estimate mixes in ``prior_weight`` pseudo-samples of worst-case variance.
    Their influence fades as real samples come in, so the total is re-estimated after
    each stage.
    """

    def __init__(self, engine, circuit, noise, named, seed, config):
        self.engine, self.circuit, self.noise, self.named = engine, circuit, noise, named
        self.seed, self.config = seed, config
        self.bounds = np.array([observable_bound(o) for o in named.values()])
        self.count, self.stages, self.seconds, self.infidelity = 0, 0, 0.0, 0.0
        self.mean = np.zeros(len(named))
        self.scatter = np.zeros(len(named))  # sum of squared deviations from the mean
        self.last = None

    def extend(self, runs: int) -> None:
        r = self.engine.run(self.circuit, self.noise, None, _derive(self.seed, 100 + self.stages),
                            observables=self.named, trajectories=int(runs))
        mean = np.array([r.expectations[k] for k in self.named])
        variance = np.array([r.metadata["variance"][k] for k in self.named])
        n, m = self.count, int(runs)
        shift = mean - self.mean
        self.scatter += (m - 1) * variance + shift**2 * n * m / (n + m)
        self.mean += shift * m / (n + m)
        self.infidelity += (r.truncation_error - self.infidelity) * m / (n + m)
        self.count, self.stages, self.seconds, self.last = n + m, self.stages + 1, self.seconds + r.runtime_seconds, r

    @property
    def variance(self) -> np.ndarray:
        return self.scatter / max(self.count - 1, 1)

    def quantile(self) -> float:
        return float(stdtrit(max(self.count - 1, 1), 0.5 + self.config.confidence / 2))

    def cautious_variance(self) -> float:
        kappa = self.config.prior_weight
        return float(((self.count * self.variance + kappa * self.bounds**2) / (self.count + kappa)).max())

    def needed(self, room: float, cautious: bool = True) -> int:
        """Total number of trajectories for a statistical error of ``room``."""
        v = self.cautious_variance() if cautious else float(self.variance.max())
        return max(self.config.pilot_trajectories, math.ceil(self.quantile() ** 2 * v / room**2))

    def next_stage(self, room: float) -> int:
        """Aim for the plain estimate first, and let the next look decide about the rest."""
        target = max(1.05 * self.needed(room, cautious=False), 1.5 * self.count)
        return min(self.needed(room), math.ceil(target)) - self.count

    def finish(self, room: float) -> Result:
        while self.count < self.needed(room):
            self.extend(self.next_stage(room))
        r, names = self.last, list(self.named)
        r.expectations = dict(zip(names, map(float, self.mean)))
        r.expectation_errors = dict(zip(names, map(float, np.sqrt(self.variance / self.count))))
        r.sampling_error = max(r.expectation_errors.values())
        r.truncation_error, r.runtime_seconds = float(self.infidelity), self.seconds
        r.metadata |= {"trajectories": self.count, "variance": dict(zip(names, map(float, self.variance))),
                       "sampling_stages": self.stages}
        return r


def _derive(seed: int, stream: int) -> int:
    """An independent seed for one stage of a plan."""
    return int(np.random.SeedSequence([seed, stream]).generate_state(1, np.uint32)[0])


class Planner:
    """Plans and runs simulations.

    >>> plan = Planner().plan(circuit, noise, observables="ZZI", target_error=0.02)
    >>> print(plan.explain())
    """

    def __init__(self, config: PlannerConfig | None = None, cost_model=None, **changes):
        self.config = replace(config or PlannerConfig(), **changes)
        self.model = cost_model or get_cost_model()
        if not 0 < self.config.confidence < 1 or self.config.pilot_trajectories < 10:
            raise ValidationError("confidence must be in (0, 1) and the pilot needs at least 10 trajectories")

    # --- public -------------------------------------------------------------

    def plan(self, circuit, noise=None, shots=None, seed=None, *, target_error=None, observables=None) -> Plan:
        """Decide without running the full simulation. Pilot runs may take place."""
        return self._plan(circuit, noise, shots, seed, target_error, normalize_observables(observables))[0]

    def run(self, circuit, noise=None, shots=None, seed=None, *, target_error=None, observables=None) -> Result:
        """Plan, run, and attach the plan as ``result.metadata['plan']``."""
        named = normalize_observables(observables)
        plan, sampler = self._plan(circuit, noise, shots, seed, target_error, named)
        noise = None if noise is None or noise.is_trivial else noise
        run_seed = _derive(plan.seed, 3)
        if sampler is not None:
            result = sampler.finish(plan.error_budget["sampling"])
        elif plan.backend == "statevector":
            result = StateVectorBackend(**plan.options).run(circuit, None, shots, run_seed, observables=named)
        elif plan.backend == "density_matrix":
            result = DensityMatrixBackend().run(circuit, noise, shots, run_seed, observables=named)
        else:
            engine = TrajectoryBackend() if plan.backend == "trajectories" else MPSBackend(**plan.options)
            extra = {} if shots is not None or not plan.trajectories else {"trajectories": plan.trajectories}
            result = engine.run(circuit, noise, shots, run_seed, observables=named, **extra)
        result.seed = plan.seed
        result.metadata["plan"] = plan.to_dict()
        return result

    # --- planning ---------------------------------------------------------------

    def _plan(self, circuit, noise, shots, seed, target_error, named):
        if target_error is not None and not target_error > 0:
            raise ValidationError("target_error must be positive")
        if target_error is not None and not named:
            raise ValidationError("target_error refers to expectation values, so observables are needed")
        seed = resolve_seed(seed)
        noise = None if noise is None or noise.is_trivial else noise
        gate_noise = noise is not None and any(
            noise.channels_for(op) for op in ft._walk(circuit.operations) if isinstance(op, GateOp))
        dynamic = circuit.terminal_measurements() is None
        if shots is None and named and (gate_noise or dynamic):
            return self._plan_expectations(circuit, noise, seed, target_error or self.config.default_error, named)
        return self._plan_single(circuit, noise, shots, seed, gate_noise, dynamic, target_error), None

    def _candidate(self, backend, circuit, noise, estimate) -> Candidate:
        support = backend.supports(circuit, noise)
        if not support:
            return Candidate(backend.name, False, None, note=support.reason)
        if estimate.memory_bytes > get_memory_limit():
            return Candidate(backend.name, False, None,
                             note=f"needs up to {format_bytes(estimate.memory_bytes)}, above the memory limit")
        return Candidate(backend.name, True, estimate)

    def _finish(self, chosen, candidates, seed, target_error, budget, reason, pilot=None) -> Plan:
        return Plan(chosen.backend, dict(chosen.options), chosen.trajectories, seed, target_error,
                    self.config.confidence, chosen.estimate, budget, tuple(candidates), reason, pilot or {},
                    self.model.source)

    def _plan_single(self, circuit, noise, shots, seed, gate_noise, dynamic, target_error) -> Plan:
        """States, counts, and noiseless expectation values: no averaging is needed."""
        model, runs = self.model, shots if (gate_noise or dynamic) else None
        read = ft.extract(circuit, noise)
        candidates = []
        if noise is None:
            candidates.append(self._candidate(StateVectorBackend(), circuit, None, model.statevector(circuit, read)))
        candidates.append(self._candidate(DensityMatrixBackend(), circuit, noise,
                                          model.density_matrix(circuit, noise, read)))
        if shots is not None and noise is not None:
            c = self._candidate(TrajectoryBackend(), circuit, noise, model.trajectories(circuit, noise, shots, 0, read))
            candidates.append(replace(c, note="one trajectory per shot") if c.feasible else c)
        support = MPSBackend().supports(circuit, noise)
        if not support:
            candidates.append(Candidate("mps", False, None, note=support.reason))
        elif gate_noise and shots is None:
            candidates.append(Candidate("mps", False, None, note="a noisy state needs a density matrix"))
        else:
            assume = "structure" if self.config.use_entanglement else "volume"
            c = self._candidate(MPSBackend(), circuit, noise, model.mps(circuit, noise, trajectories=runs, assume=assume))
            if c.feasible:
                c = replace(c, note=f"exact, bond dimension at most {c.estimate.details['bond_bound']:.0f}")
            candidates.append(c)
        possible = [c for c in candidates if c.feasible]
        if possible:
            # An evolution without random trajectories is worth a little extra time.
            slack = lambda c: 0.0 if runs and c.backend in ("trajectories", "mps") else self.config.exact_slack_seconds
            best = min(possible, key=lambda c: (max(0.0, c.estimate.seconds - slack(c)), c.estimate.seconds))
            fastest = min(possible, key=lambda c: c.estimate.seconds)
            others = ("the only method that can run this" if len(possible) == 1 else "lowest predicted time"
                      if best is fastest else "no random trajectories, and nearly as fast")
            kind = "sampled counts from " if shots is not None else ""
            exact = "independent trajectories" if best.backend == "trajectories" else "an exact simulation"
            return self._finish(best, candidates, seed, target_error, {"sampling": 0.0, "truncation": 0.0},
                                f"{others}; {kind}{exact}")
        # Nothing exact fits. A truncated MPS may still work if the state is weakly entangled.
        if support and not gate_noise and not dynamic:
            probe = self._probe(circuit, noise, {}, 1e-10, 1, seed, limit=120.0)
            if probe is not None:
                estimate = CostEstimate("mps", probe.seconds, probe.memory, truncation_error=probe.infidelity,
                                        complexity=f"bond dimension {probe.peak_bond}")
                c = Candidate("mps", True, estimate, options={"cutoff": 1e-10},
                              note=f"approximate, estimated infidelity {probe.infidelity:.1e}")
                return self._finish(c, candidates[:-1] + [c], seed, target_error,
                                    {"sampling": 0.0, "truncation": 2 * math.sqrt(probe.infidelity)},
                                    "no exact method fits in memory, but the state is weakly entangled; "
                                    "the result is approximate and is labelled so")
        details = "; ".join(f"{c.backend}: {c.note}" for c in candidates)
        raise MemoryLimitError(f"no method can simulate this circuit within {format_bytes(get_memory_limit())}. {details}")

    def _plan_expectations(self, circuit, noise, seed, eps, named):
        """Noisy (or randomly branching) expectation values with an error target."""
        cfg, model = self.config, self.model
        bounds = np.array([observable_bound(o) for o in named.values()])
        terms = sum(len(o.terms) if isinstance(o, PauliSum) else 1 for o in named.values())
        z = float(ndtri(0.5 + cfg.confidence / 2))
        base = {"sampling": 0.0, "truncation": 0.0}

        read = ft.extract(circuit, noise)
        exact = self._candidate(DensityMatrixBackend(), circuit, noise, model.density_matrix(circuit, noise, read))
        worst = max(1, math.ceil((z * bounds.max() / eps) ** 2))
        sampled = self._candidate(TrajectoryBackend(), circuit, noise, model.trajectories(circuit, noise, worst, terms, read))
        per_sv = sampled.estimate.seconds / worst if sampled.feasible else math.inf
        support = MPSBackend().supports(circuit, noise)
        # Two lower bounds on the time of an MPS trajectory: a quick one, and a full walk
        # through the circuit without entanglement if the quick one does not settle it.
        floor = math.inf
        if support:
            floor = read.num_multi_qubit_gates * model.work_seconds([("block2", 1, 1)])
            if floor < per_sv:
                floor = model.mps(circuit, noise, assume="product").seconds
        pilot_size = min(cfg.pilot_trajectories, worst)

        def plan(chosen, others, reason, budget=base, pilot=None):
            order = ["density_matrix", "trajectories", "mps"]
            everything = sorted([chosen, *others], key=lambda c: order.index(c.backend))
            return self._finish(chosen, everything, seed, eps, budget, reason, pilot)

        no_mps = Candidate("mps", False, None, note=support.reason or "not evaluated")
        if not cfg.use_pilot:
            return self._without_pilot(circuit, noise, eps, terms, worst, exact, sampled, support, plan), None

        # 1. If the density matrix costs less than a pilot, there is nothing to explore.
        if exact.feasible and exact.estimate.seconds - cfg.exact_slack_seconds <= pilot_size * min(per_sv, floor):
            rest = [replace(sampled, trajectories=worst, note="worst case, no pilot run")] if sampled.feasible else [sampled]
            skipped = replace(no_mps, note=support.reason or "even an unentangled run would cost more")
            return plan(exact, rest + [skipped], "exact, and about as cheap as a pilot run of any sampling method"), None

        # 2. Probe MPS only if it could beat a state-vector trajectory.
        probes: list[_Probe] = []
        note = support.reason
        if support and cfg.use_entanglement and floor < per_sv:
            probes = self._probe_ladder(circuit, noise, named, bounds, seed, per_sv, eps)
            note = "" if probes else "entanglement makes each trajectory slower than the state vector"
        elif support and cfg.use_entanglement:
            note = "even an unentangled run would cost more than a state-vector trajectory"
        elif support:
            volume = model.mps(circuit, noise, assume="volume")
            if volume.seconds < per_sv and volume.memory_bytes <= get_memory_limit():
                probes = [p for p in [self._probe(circuit, noise, named, 1e-10, cfg.probe_trajectories, seed, math.inf)] if p]
            note = "assumed volume-law entanglement"

        # 3. The best cutoff minimizes time / (eps - bias)^2, because R grows like 1/(eps - bias)^2.
        best = None
        for p in probes:
            room = eps - p.bias if cfg.adaptive_allocation else eps / 2
            if p.bias < (eps if cfg.adaptive_allocation else eps / 2) and room > 0.05 * eps:
                score = p.seconds / room**2
                if best is None or score < best[0]:
                    best = (score, p, room)
        use_mps = best is not None and best[0] < per_sv / eps**2
        if not sampled.feasible and not use_mps:
            if exact.feasible:
                return plan(exact, [sampled, replace(no_mps, note=note)], "the only method that can run this"), None
            raise MemoryLimitError(f"no method can reach this target. density_matrix: {exact.note}; "
                                   f"trajectories: {sampled.note}; mps: {note or 'too entangled'}")

        # 4. Pilot run for the variance, on the engine that would do the sampling.
        if use_mps:
            _, probe, room = best
            engine, per_run, bias = MPSBackend(cutoff=probe.cutoff), probe.seconds, probe.bias
        else:
            engine, per_run, bias, room = TrajectoryBackend(), per_sv, 0.0, eps
        sampler = _Sampler(engine, circuit, noise, named, seed, cfg)
        sampler.extend(pilot_size)
        time_exact = exact.estimate.seconds - cfg.exact_slack_seconds if exact.feasible else math.inf
        for _ in range(3):
            # Extend the pilot while the cautious and the plain estimate disagree on the winner.
            # The samples count towards the result, so only a switch to the exact method wastes them.
            low = (sampler.needed(room, cautious=False) - sampler.count) * per_run
            high = (sampler.needed(room) - sampler.count) * per_run
            if not low <= time_exact < high:
                break
            sampler.extend(sampler.next_stage(room))
        remaining = (sampler.needed(room) - sampler.count) * per_run

        def candidate(name, room, seconds, memory, options=None, bias=0.0, note=""):
            runs = sampler.needed(room)
            error = sampler.quantile() * math.sqrt(sampler.cautious_variance() / runs)
            e = CostEstimate(name, runs * seconds, int(memory), error, bias)
            return Candidate(name, True, e, runs, options or {}, bias, note)

        sv = candidate("trajectories", eps, per_sv, sampled.estimate.memory_bytes) if sampled.feasible else sampled
        if probes:
            p = best[1] if best else probes[0]
            mps = candidate("mps", best[2] if best else max(eps - p.bias, 0.05 * eps), p.seconds, p.memory,
                            {"cutoff": p.cutoff}, p.bias,
                            f"bond dimension {p.peak_bond}" + ("" if best else ", truncation bias too large"))
        else:
            mps = replace(no_mps, note=note)
        info = {"trajectories": sampler.count, "engine": engine.name, "sigma": float(math.sqrt(sampler.variance.max())),
                "sigma_used": math.sqrt(sampler.cautious_variance()), "seconds": sampler.seconds, "probes": len(probes)}
        # 5. The pilot is already paid for, so compare what remains with the exact method.
        if time_exact < remaining:
            return plan(exact, [sv, mps], "exact, and faster than the trajectories this error target needs",
                        pilot=info), None
        chosen, others = (mps, [exact, sv]) if use_mps else (sv, [exact, mps])
        budget = {"sampling": room, "truncation": bias}
        why = ("weak entanglement makes MPS trajectories the cheapest" if use_mps
               else "fewer predicted seconds than " + ("the density matrix" if exact.feasible else "any other feasible method"))
        return plan(chosen, others, why, budget, info), sampler

    def _without_pilot(self, circuit, noise, eps, terms, worst, exact, sampled, support, plan):
        """Ablation: worst-case variance and a-priori bond bounds only."""
        options = []
        if exact.feasible:
            options.append(exact)
        if sampled.feasible:
            options.append(replace(sampled, trajectories=worst, note="worst-case variance"))
        if support:
            assume = "structure" if self.config.use_entanglement else "volume"
            e = self.model.mps(circuit, noise, trajectories=worst, assume=assume)
            if e.memory_bytes <= get_memory_limit():
                options.append(Candidate("mps", True, e, worst, {"cutoff": 1e-10}, note="worst-case variance and bonds"))
        if not options:
            raise MemoryLimitError(f"no method can reach this target. density_matrix: {exact.note}; trajectories: {sampled.note}")
        best = min(options, key=lambda c: c.estimate.seconds)
        budget = {"sampling": 0.0 if best.backend == "density_matrix" else eps, "truncation": 0.0}
        return plan(best, [c for c in options if c is not best], "lowest predicted time without a pilot run", budget)

    # --- MPS probes -----------------------------------------------------------------

    def _probe(self, circuit, noise, named, cutoff, count, seed, limit) -> _Probe | None:
        """Run a few MPS trajectories, or give up once their predicted cost passes ``limit``."""
        backend = MPSBackend(cutoff=cutoff)
        meter = _Meter(self.model, limit)
        values, infidelity, peak, memory = [], 0.0, 1, 0
        terminal = circuit.terminal_measurements()
        try:
            for stream in np.random.SeedSequence(_derive(seed, 1)).spawn(count):
                mps, _ = backend._trajectory(circuit, noise, terminal, np.random.default_rng(stream), meter)
                values.append([mps.mps_expectation(o) for o in named.values()])
                infidelity += mps.truncation_error / count
                peak, memory = max(peak, mps.peak_bond), max(memory, mps.nbytes)
        except (_WorkLimit, MemoryLimitError):
            return None
        return _Probe(cutoff, meter.total / count, np.array(values), infidelity, peak, memory)

    def _probe_ladder(self, circuit, noise, named, bounds, seed, per_sv, eps) -> list[_Probe]:
        """Probe cutoffs from tight to loose, with the same random numbers for each.

        Differences between cutoffs on identical trajectories measure the truncation
        bias with little noise. The tightest cutoff that finishes is the reference, and
        its own bias is bounded through its infidelity.
        """
        count = self.config.probe_trajectories
        # An MPS trajectory is useful only if it beats a state-vector trajectory.
        limit = count * per_sv if math.isfinite(per_sv) else 60.0
        done: list[_Probe] = []
        for cutoff in self.config.cutoffs:
            p = self._probe(circuit, noise, named, cutoff, count, seed, limit)
            if p is None:
                continue
            if not done:
                p.bias = float(2 * bounds.max() * math.sqrt(p.infidelity))
            else:
                reference = done[0]
                d = p.values - reference.values
                spread = np.abs(d.mean(axis=0)) + 2 * d.std(axis=0, ddof=1) / math.sqrt(count)
                p.bias = float(spread.max() + min(reference.bias, 2 * bounds.max() * math.sqrt(reference.infidelity)))
            done.append(p)
            # Looser cutoffs cannot help once the bias uses up the budget or bonds are tiny.
            if p.bias > eps or p.peak_bond <= 2 or (len(done) > 1 and p.seconds > 0.95 * done[-2].seconds):
                break
        return done
