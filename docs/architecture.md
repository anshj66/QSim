# Architecture

```
circuit/       operations, builder, JSON and OpenQASM files
gates/         matrices of the standard gates, immutable Gate objects
kernels/       numpy_kernels, numba_kernels, cupy_kernels: update amplitudes in place
state/         StateVector, DensityMatrix, common states
measurement/   sampling and collapse
noise/         channels, noise models, readout error
observables/   Pauli strings, expectation values, entanglement measures
backends/      statevector, density_matrix, trajectories, mps, tensor_network
optimization/  gate cancellation, merging, fusion
routing/       coupling maps, SABRE-style routing
planner/       features, calibrated cost model, method choice
algorithms/    thirteen algorithms
verification/  oracles, equivalence tests, symbolic proofs, adapters to other simulators
benchmarks/    circuit families and the checked harness
visualization/ text diagrams, optional Matplotlib plots
web/           local website: page, JSON interface, standard-library server
examples/, cli/
```

Imports point downwards only: kernels know nothing about circuits, and circuits know
nothing about backends. The kernel modules are called `numpy_kernels` and so on, because a
package folder named `numpy` could shadow the real one.

## One kernel, several uses

A gate on target `t` touches pairs of amplitudes that differ in bit `t`. The same kernels
therefore serve three engines:

- **State vector.** `2^n` amplitudes.
- **Density matrix.** `rho` is stored as a vector of `4^n` entries. `U rho U^dagger` is `U` on
  the row bits and its conjugate on the column bits. A one-qubit channel is a 4x4 matrix
  on one row bit and one column bit.
- **Trajectories.** Many state vectors stored back to back. One kernel call updates them
  all, because the batch index looks like extra high qubits.

`apply_gate` picks a special case where one exists: X and SWAP exchange amplitudes without
arithmetic, and diagonal gates multiply only the entries that change.

Numba compiles serial and parallel versions. The parallel one starts at `2^15` amplitudes.
The multi-qubit kernel gathers 64 groups of amplitudes at a time, with real and imaginary parts
apart, so that the CPU's vector units can work on them.

## Backend contract

```python
class Backend:
    def supports(self, circuit, noise=None) -> Support       # never raises, gives a reason
    def estimate(self, circuit, noise=None, **options) -> CostEstimate
    def run(self, circuit, noise=None, shots=None, seed=None, **options) -> Result
```

A backend rejects what it cannot do exactly as asked. It never drops noise or
approximates silently.

## Matrix product states

The chain is kept in mixed canonical form, with one centre site. Two-site gates are applied
at the centre, followed by a singular value decomposition. In this form the discarded
weight is the squared error of the step. Distant qubits are moved together by SWAPs and
moved back.

## Decisions worth knowing

- **Little-endian order** makes bit tricks simple and matches Qiskit.
- **Dynamic circuits** share work: shots with the same measurement record share one state.
- **Noise twice.** The density matrix applies superoperators, and trajectories sample Kraus
  operators. The two share no noise code, so each checks the other.
- **Merged noise.** From 7 qubits on, the density matrix applies a gate and its noise as one
  superoperator. The tests run the oracle comparison with merging forced on and off.
- **Memory guard.** Every large allocation passes `memory.check_allocation` first.
- **Seeds.** A missing seed is drawn once and stored in the result, so any run can be repeated.
