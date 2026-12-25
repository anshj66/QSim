# Build status

Version 1.1.0. All milestones M1 to M15 are complete. Version 1.1 adds a local website
(`ketforge web`, `web/`).

| Milestone | Where |
|---|---|
| M1 mathematical specification | `docs/conventions.md` |
| M2 states | `state/` |
| M3 kernels and benchmark harness | `kernels/`, `benchmarks/` |
| M4 multi-qubit and controlled gates | `gates/`, `kernels/` |
| M5 circuits and control flow | `circuit/` |
| M6 measurement, observables, entanglement | `measurement/`, `observables/` |
| M7 density matrix | `backends/density_matrix.py` |
| M8 noise, trajectories, readout error | `noise/`, `backends/trajectories.py` |
| M9 thirteen algorithms | `algorithms/` |
| M10 optimization and routing | `optimization/`, `routing/` |
| M11 MPS and small contractions | `backends/mps.py`, `backends/tensor_network.py` |
| M12 optional GPU | `kernels/cupy_kernels.py`; logic tested with NumPy, never run on a GPU |
| M13 benchmark comparison | `benchmarks/results`, `docs/benchmarks.md` |
| M14 planner and study | `planner/`, `experiments/planner_study`, `docs/planner.md` |
| M15 docs, examples, command line, packaging | `docs/`, `examples/`, `cli/` |

## Test results

- Development environment, Python 3.13 with Qiskit, Aer, Cirq, qsim and Qulacs: 722 passed, 5
  skipped (they need a GPU).
- Clean environments with the installed wheel and no other simulators, Python 3.13 and
  3.10: 664 passed, 35 skipped. This was version 1.0, before the website.
- Windows: not tested. `start_website.bat` was written without a Windows machine to try it on.

## Known bugs

None known. Known limits are in `docs/limitations.md`.

## Possible next steps

1. Run `pytest -m gpu` on a machine with an NVIDIA GPU, then drop the "experimental" label.
2. Move the gate loop of the MPS engine into compiled code. Aer is about three times faster
   on small bond dimensions.
3. Skip the planner's pilot when the density matrix is predicted to take a few milliseconds.
   The default setting already prefers exact answers up to 50 ms extra; the study did not
   test that setting.
4. Repeat the study on another machine with `experiments/planner_study`.
