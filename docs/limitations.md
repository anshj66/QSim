# Known limitations

**Size.** Memory sets the limit. In double precision, 28 qubits need 4 GiB as a state vector
and 14 qubits need 4 GiB as a density matrix. Matrix product states go further only while
entanglement stays low.

**Rounding.** `numerical_error` is an estimate. It is not a proven bound.

**Matrix product states**
- `truncation_error` multiplies local errors as if they were independent. The rigorous
  bound is `state_error_bound`, which is usually far larger. It does not apply after a
  measurement or a noise step.
- Noise works for one-qubit channels. `if_else` and `while_loop` are not supported.
- Long-range gates cost many SWAPs.

**Tensor networks.** Contraction order comes from a greedy search. It is meant for small
circuits and single amplitudes. Specialized contractors find better orders.

**Trajectories.** A rare noise event may never appear in a small sample, and the reported
standard error is then too small. The planner adds a safety term, but its 95% target is
statistical, not guaranteed.

**GPU.** The CuPy kernels were never run on a GPU, because none was available during
development. Their logic is tested by running the same code with NumPy. Treat GPU
support as experimental. The density-matrix, trajectory and MPS engines use the CPU only.

**Planner**
- Times are predictions from a table. The shipped table was measured on one two-core
  machine, so run `ketforge calibrate` on yours.
- Without a target error it aims for 0.01.
- Planning costs a few milliseconds. For very small circuits, naming a backend is faster.
- It does not know about specialized methods for Clifford circuits.

**Routing.** SABRE is a heuristic, so the number of SWAPs is not optimal. Structured control
flow and gates on more than three qubits must be decomposed first.

**OpenQASM.** Version 2 only, and export of standard gates only.

**Algorithms.** They run on small instances. Nothing here demonstrates a practical quantum
advantage, and the option-pricing example is a toy.
