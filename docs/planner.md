# Planner and research study

## What the planner does

For a noisy expectation value with target error `eps`, three methods compete:

- **Density matrix**: exact, cost fixed by the circuit.
- **Trajectories**: cost `R * t`, with `R = (z sigma / eps)^2` runs.
- **MPS trajectories**: the same, but truncation adds a bias `b`, so
  `R = (z sigma / (eps - b))^2`. A looser cutoff makes each run cheaper and `R` larger.

Steps:

1. **Count kernel calls** and price them with the calibration table.
2. **Stop early** if the density matrix costs less than a 100-trajectory pilot.
3. **Probe MPS**, only if it could beat a state-vector trajectory. Four trajectories run at
   each cutoff with the same random numbers. The differences measure the bias, and the
   bond dimensions give the cost. A probe stops once it stops being competitive.
4. **Run a pilot** of 100 trajectories to estimate `sigma`. These samples count towards the
   final answer. Two pseudo-samples of worst-case variance guard against a lucky pilot.
5. **Choose** the smallest predicted remaining time. By default the planner pays up to 50 ms
   extra for an exact answer (`exact_slack_seconds`).
6. **Sample in stages.** After each stage the variance is estimated again, so sampling
   stops as soon as the target is met.

The choice depends on predicted times, never on a clock. The same circuit, noise, target,
seed and calibration table therefore give the same plan. Methods above the memory limit
are never chosen. `plan.explain()` lists every option with its reason.

For ideal circuits the planner compares the state vector with an MPS whose bond dimension
is bounded in advance from the gate positions.

## The study

**Hypothesis:** a cost model calibrated on a machine, combined with a short pilot run for
each circuit, can select the fastest simulation method that satisfies a specified accuracy
target in at least 90% of tested cases.

The plan was fixed before the data were collected. It is in
`experiments/planner_study/PREREGISTRATION.md`, with every later change.

### Result

**The hypothesis holds on this machine and these circuits.** On 100 cases from five circuit
families that were not used for tuning, the planner chose the fastest method and met the
accuracy target in 96 (95% interval 90% to 98%). All 100 results were within the target. Of
those, 72 were sampled and 28 were exact.

**The planner is still not the best choice for small circuits.** Its pilot runs and
bookkeeping cost a few milliseconds. When the whole simulation takes a millisecond, a
simple rule that is sometimes wrong finishes sooner.

![Planner study](images/planner_study.png)

*Planner against simpler rules on 100 held-out noisy circuits. (a) Slowdown against the
fastest valid method, geometric mean with 95% bootstrap interval; every case counts equally.
(b) Total time for all cases; large cases dominate. (c) The planner's slowdown in each
case, against the time of the fastest method. Orange diamonds and bars are the planner with
one part removed. The asterisk marks a rule that could not finish 10 of the 100 cases.*

| Policy | Fastest method chosen | Geometric mean slowdown | Total time | Peak memory |
|---|---|---|---|---|
| **Planner** | 96% | 1.70 [1.57, 1.86] | 31.6 s | 256 MiB |
| Aer's automatic rule | 73% | 1.31 [1.21, 1.44] | 82.4 s | 256 MiB |
| Two size thresholds (8 and 15 qubits) | 67% | 1.40 [1.26, 1.59] | 39.1 s | 1 MiB |
| One size threshold (8 qubits) | 63% | 1.51 [1.33, 1.73] | 93.2 s | 8 MiB |
| Always trajectories | 64% | 2.50 [1.99, 3.25] | 101.4 s | 8 MiB |
| Always density matrix (90 cases) | 32% | 2.36 [1.89, 2.96] | 75.0 s | 4 GiB |
| Oracle: always the fastest | 100% | 1 | 24.8 s | |

Read against the registered criterion (lower geometric mean slowdown, with an interval that
excludes equality):

- The planner **beats** "always density matrix" and "always trajectories".
- It **does not beat** the single size threshold. The threshold took 0.88 times the
  planner's time, with an interval from 0.76 to 1.04, which leaves the question open.
- It is **slower** than two thresholds (0.82 [0.72, 0.95]) and Aer's rule (0.77 [0.69, 0.86]).

In total time the order reverses: the planner needed 27% more than the oracle, and Aer's rule
232% more. A few long cases decide that sum. In the 31 cases that take at least 50 ms, the
planner always chose the fastest method, and its mean slowdown was 1.24. That subset was
not planned in advance, so treat it as a hint.

Two points favour the baselines. Aer's rule was told how many trajectories the target
needs, which a user would not know. The size thresholds were tuned on this same machine.

### What each part contributes

Time relative to the full planner, both computed from the same measured times:

| Part removed | Time ratio | Total time | Choices changed |
|---|---|---|---|
| Pilot run | 2.06 [1.64, 2.60] | 240 s instead of 28 s | 48 of 100 |
| Entanglement data | 1.13 [1.07, 1.22] | 83 s instead of 28 s | 4 |
| Adaptive error split | 1.02 [0.99, 1.06] | 40 s instead of 28 s | 0 |

The pilot matters most. The other two act only when MPS wins, which happened in 4 of the 100
cases, so this study says little about them.

### Limits of the study

- One machine with two cores, whose speed changes by a factor of two at times. The fastest
  of three passes was used for every policy.
- 4 to 19 qubits, one Pauli observable per circuit, one-qubit noise channels, and circuits
  short enough to finish in about 10 s with the best method.
- Only cases with a computable exact reference were kept: 82 by Pauli propagation, 18 by
  the density matrix of the light cone.
- Methods that ketforge lacks could win some cases. Stabilizer simulation, for
  example, is built for the Clifford circuits.
- "Within the target" is a statistical goal of 95%. The planner's safety margin makes it
  stricter in practice: about 99% by calculation.

**No claim of novelty.** Method selection by cost models exists in earlier work and in Aer.
The literature check for this project was not exhaustive.

### Reproduce

```bash
pip install ".[oracles]"
cd experiments/planner_study
rm -r results                   # otherwise finished passes are reused
python measure.py training      # 5 minutes on two cores
python measure.py held_out      # 15 minutes
python analyze.py
python figures.py planner_study.png
```

Everything except the times is deterministic. The raw data of all three passes are in
`experiments/planner_study/results`.
