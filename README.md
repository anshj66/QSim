# ketforge

A quantum circuit simulator written from scratch in Python. It covers pure states, noise,
measurement, 13 algorithms and tensor networks, and it states how accurate every result is.

- **No wrappers.** All the simulation code is in this repository. Qiskit, Cirq, qsim and Qulacs
  are used only to check it.
- **Honest results.** Every result says whether it is exact, sampled or truncated, and
  estimates its error.
- **Runs on a laptop.** It needs Python, NumPy, SciPy and Numba. No GPU, account or paid
  service.

## Install

```bash
pip install .
ketforge verify
```

If Windows does not recognize `ketforge`, write `python -m ketforge` instead.

## See it as a website

```bash
ketforge web
```

This opens a page in your browser where you place gates on wires, add noise and watch the
outcomes change. It runs on your own computer and uses the real engines. On Windows you can
also double-click `start_website.bat`, which installs what is missing first.

![The ketforge page running a noisy Grover search](docs/images/website.png)

## Use

```python
import ketforge as kf
from ketforge import noise

bell = kf.Circuit(2).h(0).cx(0, 1)
print(kf.simulate(bell, shots=1000, seed=7).counts)

model = kf.NoiseModel().add_channel(noise.depolarizing(0.01))
r = kf.simulate(bell, model, observables="ZZ", target_error=0.01, seed=1)
print(r.expectations, r.accuracy)
print(r.metadata["plan"]["reason"])
```

```bash
ketforge create ghz -n 4 --measure -o ghz.json
ketforge run ghz.json --shots 1000 --seed 1
ketforge example                  # 21 runnable examples
```

## What is inside

| Part | Contents |
|---|---|
| Backends | state vector, density matrix, quantum trajectories, matrix product states, small tensor networks, experimental GPU |
| Circuits | 22 named gates with any number of controls, custom unitaries, mid-circuit measurement, conditions, loops, JSON and OpenQASM 2 |
| Noise | seven channels, readout error, custom Kraus operators |
| Algorithms | superdense coding, teleportation, Deutsch-Jozsa, Bernstein-Vazirani, Simon, QFT, phase estimation, Grover, counting, amplitude estimation, VQE, QAOA, Shor |
| Circuit tools | gate cancellation, rotation merging, fusion, routing onto limited connectivity |
| Planner | picks the method for an accuracy target and explains the choice |

## Measured results

On a cloud machine with two cores (details and raw data in `docs/benchmarks.md`):

| Random circuit, 22 qubits, depth 20 | Time |
|---|---|
| qsim, single precision | 0.29 s |
| ketforge with fusion, single precision | 1.07 s |
| ketforge with fusion | 1.17 s |
| Qiskit Aer | 3.99 s |
| Qulacs | 5.00 s |

qsim is clearly faster. ketforge is also slower than Qulacs on small circuits and slower than
Aer on matrix product states.

In a study with a plan fixed in advance, the planner picked the fastest method and met the
accuracy target in 96 of 100 held-out noisy circuits. On circuits that take only
milliseconds, though, simple rules finish sooner, because planning itself takes time. See
`docs/planner.md`.

## Documentation

[Installation](docs/installation.md) ·
[Quick start](docs/quickstart.md) ·
[Website](docs/website.md) ·
[API reference](docs/api_reference.md) ·
[Mathematical conventions](docs/conventions.md) ·
[Architecture](docs/architecture.md) ·
[Backends](docs/backends.md) ·
[Noise](docs/noise.md) ·
[Algorithms](docs/algorithms.md) ·
[Planner and study](docs/planner.md) ·
[Benchmarks](docs/benchmarks.md) ·
[Circuit files](docs/circuit_format.md) ·
[Limitations](docs/limitations.md)

## Tests

```bash
pip install ".[test]"
pytest
```

The suite checks the code against symbolic algebra, a naive Kronecker-product simulator,
the other backends, Qiskit and Cirq. It also plants bugs on purpose and confirms that the
checks catch them.

MIT licence.
