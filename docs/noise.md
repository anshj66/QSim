# Noise guide

A noise model is a list of rules. Circuits stay clean, so the same circuit can run with
different noise.

```python
import ketforge as kf
from ketforge import noise

model = kf.NoiseModel()
model.add_channel(noise.depolarizing(0.001), arity=1)
model.add_channel(noise.depolarizing(0.01, 2), arity=2)
model.add_channel(noise.amplitude_damping(0.002), gates=["cx", "cz"])
model.add_channel(noise.phase_flip(0.05), gates="h", qubits=3)
model.add_readout_error(kf.ReadoutError(p1_given_0=0.01, p0_given_1=0.03))
```

Every matching rule is applied right after its gate, in the order the rules were added.
A one-qubit channel on a two-qubit gate acts on both qubits independently. To put noise on
an idle qubit, add an `id` gate there.

| Channel | Physical picture |
|---|---|
| `bit_flip(p)` | X error with probability `p` |
| `phase_flip(p)` | Z error |
| `bit_phase_flip(p)` | Y error |
| `depolarizing(p, k)` | a random non-identity Pauli on `k` qubits with probability `p` |
| `amplitude_damping(g)` | decay from 1 to 0 with probability `g` |
| `phase_damping(l)` | loss of coherence without energy loss |
| `thermal_relaxation(t1, t2, time, excited_population)` | both, set by physical times |
| `ReadoutError(p1_given_0, p0_given_1)` | wrong record of a correct measurement |

Any other channel: `noise.KrausChannel([K0, K1, ...])`. Its completeness is checked.
Channels can be combined with `compose` and `tensor`, and they report `process_fidelity`
and `average_gate_fidelity`.

## Exact or sampled

- `density_matrix` is exact and needs `16 * 4^n` bytes: 16 MiB at 10 qubits, 4 GiB at 14.
- `trajectories` needs `2^n` memory and has a statistical error that falls as `1/sqrt(R)`.
  Every result carries that error.
- `mps` also samples trajectories. It supports one-qubit channels only.

```python
r = kf.simulate(circuit, model, backend="trajectories", trajectories=5000, seed=1,
                observables="ZZ")
r.expectations["ZZ"], r.expectation_errors["ZZ"]
```

## Limits of the model

Noise is Markovian and attached to gates. Crosstalk, leakage out of the qubit space, slow
drifts and correlated noise in time are not modelled. The default parameters describe no
particular device.
