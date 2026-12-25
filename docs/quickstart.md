# Quick start

```python
import ketforge as kf

circuit = kf.Circuit(2).h(0).cx(0, 1)
result = kf.simulate(circuit, shots=1000, seed=7)
print(result.counts)            # only '00' and '11'
print(result.accuracy)          # says what kind of answer this is
print(circuit.draw())
```

Qubit 0 is the rightmost character of a bitstring.

## Expectation values

```python
bell = kf.simulate(circuit, observables=["ZZ", "XX", "ZI"])
bell.expectations               # {'ZZ': 1.0, 'XX': 1.0, 'ZI': 0.0}
```

## Measurement and classical control

```python
c = kf.Circuit(2, 2)
c.h(0).measure(0, 0)
with c.when(0):                 # runs only if classical bit 0 is 1
    c.x(1)
c.measure(1, 1)
kf.simulate(c, shots=1000, seed=1).counts    # only '00' and '11'
```

`if_else`, `while_loop` and `for_loop` take a circuit as their body.

## Noise

```python
from ketforge import noise

model = kf.NoiseModel()
model.add_channel(noise.depolarizing(0.01), arity=1)       # after 1-qubit gates
model.add_channel(noise.depolarizing(0.03, 2), arity=2)    # after 2-qubit gates
model.add_readout_error(kf.ReadoutError(0.02))

r = kf.simulate(kf.Circuit(2, 2).h(0).cx(0, 1).measure_all(), model, shots=2000, seed=1)
```

## Choosing a method

`simulate` lets the planner choose. To choose yourself, pass `backend="statevector"`,
`"density_matrix"`, `"trajectories"`, `"mps"` or `"tensor_network"`.

```python
from ketforge.planner import Planner

plan = Planner().plan(circuit, model, observables="ZZ", target_error=0.01, seed=1)
print(plan.explain())
```

## Command line

```bash
ketforge create ghz -n 4 --measure -o ghz.json
ketforge create -n 2 --gates "h 0; cx 0 1; rx 0.3 1" -o mine.qasm
ketforge run ghz.json --shots 1000 --seed 1 -o result.json
ketforge probs ghz.json --noise "depolarizing=0.02,readout=0.01"
ketforge plan ghz.json --noise amplitude_damping=0.01 --observable ZZZZ --target-error 0.02
ketforge bench --sizes 8 12
ketforge example grover
ketforge web                                 # the same engines as a website
```

`ketforge --help` lists every command.
