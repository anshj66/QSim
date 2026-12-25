# Planner study: plan fixed before data collection

Written before any case was measured. Later changes are listed at the end, with reasons.

## Hypothesis

A cost model calibrated on a machine, combined with a short pilot run for each circuit,
can select the fastest simulation method that satisfies a specified accuracy target in
at least 90% of tested cases.

## Task

Estimate one expectation value of a noisy circuit so that the result is within `eps` of
the exact value with 95% confidence. Three methods compete, all implemented in ketforge:

- `density_matrix`: exact.
- `trajectories`: state-vector trajectories, `R` of them.
- `mps`: matrix-product trajectories with a cutoff on the discarded weight.

Double precision everywhere, two threads.

## Cases

Drawn at random with fixed seeds by `cases.py`. No case is chosen by hand.

- Training families, used only to fit one correction factor per method and to tune the
  baselines: Haar-random brickwork, hardware-efficient ladder, QAOA on a ring.
- Held-out families, used only for the reported results: transverse-field Ising Trotter
  steps, random all-to-all pairs, random Clifford circuits (neighbours or all-to-all),
  GHZ parity, and QFT.
- Varied: 4 to 20 qubits, depth, connectivity, noise channel (depolarizing, amplitude
  damping, phase damping, thermal relaxation), noise strength 0.001 to 0.03, and `eps`
  from 0.02 to 0.1.

A drawn case is dropped only for one of these reasons, all decided without running the
planner: no exact reference value can be computed, or the uncorrected cost model predicts
more than 20 s for even the cheapest method (with sigma = 0.5 and the a-priori bond bound).

The exact reference comes from Heisenberg-picture Pauli propagation, or from a density
matrix of the observable's light cone.

## Measurements for every case

- Time of the density matrix, if it fits in the 8 GiB limit and is predicted under 60 s.
- Time per trajectory for the state vector, and for MPS at each cutoff. An MPS probe stops
  when it costs three times a state-vector trajectory.
- The standard deviation of single trajectories, and the truncation bias at each cutoff
  from trajectories with common random numbers.
- An end-to-end run of the planner: wall time, estimate, memory.

Time to target of a sampling method: time per trajectory times
`max(100, (1.96 sigma / (eps - bias))^2)`. The fastest method is the one with the smallest
time to target. This is the oracle that tries everything and pays nothing for trying.

## Policies compared

1. Planner.
2. Always density matrix.
3. Always trajectories, with the same pilot rule for the number of trajectories.
4. Qubit threshold: density matrix up to `n0` qubits, trajectories above. `n0` is tuned on
   the training families.
5. Two thresholds: density matrix, then trajectories, then MPS. Tuned on training families.
   This is a stronger version of the simple baseline.
6. Aer automatic: the method Qiskit Aer picks for the same circuit, noise and number of
   shots, executed by ketforge's engine for that method.
7. Oracle.

Ablations of the planner: no pilot; no entanglement features; fixed half-half split of the
error budget.

## Outcomes

- Primary: share of held-out cases in which the planner picks the fastest method and its
  result is within `eps`. The hypothesis is supported if this share is at least 90%. The
  95% Wilson interval is reported.
- Secondary: share of cases within 1.25 times the fastest time; geometric mean, median and
  worst slowdown against the oracle, with pilot costs included; share of results within
  `eps`; memory.
- The planner is called better than a baseline only if its geometric mean slowdown is
  lower and the 95% bootstrap interval of the ratio excludes 1.

A negative result is reported as such. No claim of novelty is made: cost-based method
selection exists in earlier work, and the literature check is not exhaustive.

## Amendments made after the training cases and before any held-out case

The training families were run once with a first version of the code. No held-out case had
been drawn, simulated or looked at. That run led to these changes:

1. **Wider targets.** `eps` now goes from 0.002 to 0.1, not 0.02 to 0.1. With loose targets
   the minimum of 100 trajectories was almost always enough, the density matrix almost never
   won, and the choice was too easy to test anything.
2. **Fastest of three passes.** The cloud machine used here switches between two speeds that differ
   by a factor of about two, for seconds to minutes. Every case is now timed in three passes
   over the whole set, and the smallest time of each quantity is kept, for all methods and
   policies alike. The calibration table does the same.
3. **Smaller cases.** The limit on the cheapest predicted time went from 20 s to 10 s, to
   pay for the extra passes.
4. **Planner.** It now samples in stages and re-estimates the variance after each one. Its
   cost model gained a fixed cost per circuit step. Both were tuned on training families.
   In the study it chooses on speed alone; by default it also pays up to 50 ms extra for
   an exact answer.
5. **Correction factor for trajectories.** It is fitted at the number of trajectories that
   the target needs, not at a fixed large number.
6. **Aer's choice.** The first version ran a circuit prefix that left qubits idle, and Aer
   drops idle qubits, so the recorded choice was wrong. The prefix now touches every qubit.
7. **References** try Pauli propagation first, so that most reference values share no code
   with the methods under test.
8. **An MPS cutoff** is given up when its predicted cost passes three state-vector
   trajectories, instead of its measured cost. This makes everything but the times repeatable.

The hypothesis, the policies, the ablations, the families and the primary outcome did not
change.

## Deviations after the held-out data were seen

1. **An error in the first analysis.** The code gave the sampling baselines the smallest
   sufficient number of trajectories for free. The plan above says that they use the
   planner's pilot rule. The code now follows the plan, and `analyze.py` prints both
   versions. The correction favours the planner: against the single threshold the time
   ratio moves from 0.80 [0.69, 0.95] to 0.88 [0.76, 1.04]. The planner still does not beat
   the thresholds or Aer's rule on the registered measure.
2. **An extra table** for the 31 cases whose fastest method takes at least 50 ms was not
   planned. It is exploratory.

No case was dropped, and the planner was not changed after the held-out run.
