# Backends compared

| | State vector | Density matrix | Trajectories | MPS | Tensor network |
|---|---|---|---|---|---|
| Name | `statevector` | `density_matrix` | `trajectories` | `mps` | `tensor_network` |
| Stores | `2^n` amplitudes | `4^n` entries | `2^n` per trajectory | `n` tensors, `2 chi^2` each | the circuit's tensors |
| Memory at 20 qubits | 16 MiB | 16 TiB | 16 MiB | small if `chi` is small | depends on the order |
| Noise | no | exact | sampled | sampled, one-qubit channels | no |
| Exact | yes | yes | no, error `1/sqrt(R)` | yes until something is truncated | yes |
| Mid-circuit measurement | yes | yes, exactly | yes | yes | no |
| Control flow | conditions, if, while | same | same | conditions only | no |
| Best for | ideal circuits up to about 26 qubits | noise up to about 11 qubits | noise on more qubits | wide circuits with low entanglement | single amplitudes, shallow circuits |

## Options

```python
kf.StateVectorBackend(dtype="complex64", fusion=4)     # half the memory, gates merged into 4-qubit blocks
kf.StateVectorBackend(device="gpu")                    # needs CuPy; falls back to the CPU and says so
kf.MPSBackend(max_bond=64, cutoff=1e-10)               # allow truncation
kf.TrajectoryBackend().run(circuit, noise, trajectories=5000, observables="ZZ", seed=1)
```

Use fusion for deep circuits on 16 or more qubits. On small or sparse circuits, merging
costs more time than it saves.

## Approximation controls for MPS

- `max_bond=None, cutoff=0` (the default) keeps everything, so the result is exact.
- `cutoff=w` drops singular values whose squared sum is at most `w` at each step.
- `max_bond=chi` never keeps more than `chi` values.

A result with any truncation has `state_exact = False`. `result.truncation_error` estimates
the infidelity, and `metadata["state_error_bound"]` holds the rigorous bound for circuits
without noise or measurement. On the 12-qubit random circuit of `ketforge example mps`, you
can compare the estimate with the true fidelity.

## The result object

| Field | Meaning |
|---|---|
| `state`, `counts`, `probabilities`, `expectations` | what was computed |
| `backend`, `precision`, `seed` | how to repeat it |
| `runtime_seconds`, `memory_bytes` | what it cost |
| `exact`, `state_exact`, `accuracy` | what kind of answer it is |
| `sampling_error`, `truncation_error`, `numerical_error` | how far off it may be |

Counts are random samples, so a result with counts is never marked `exact`, even when the
evolution was.
