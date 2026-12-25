# Examples

The examples ship inside the package, so they also work after `pip install`. Their source is
in `src/ketforge/examples/`.

```bash
ketforge example                       # list them
ketforge example grover                # run one
ketforge example all                   # run all, about 10 seconds
python -m ketforge.examples.teleportation
```

| Topic | Examples |
|---|---|
| Basics | `bell`, `ghz`, `noisy_bell`, `amplitude_damping` |
| Protocols and algorithms | `superdense`, `teleportation`, `deutsch_jozsa`, `bernstein_vazirani`, `simon`, `qft`, `phase_estimation`, `grover`, `counting`, `amplitude_estimation`, `vqe`, `qaoa`, `shor` |
| Methods | `trajectories`, `mps`, `planner`, `routing` |
