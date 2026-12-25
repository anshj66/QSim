# Installation

You need Python 3.10 or newer. No GPU, account or paid service is needed.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install .                    # from the project folder
ketforge verify                  # checks the installation against independent oracles
```

This installs NumPy, SciPy and Numba. Optional extras:

| Command | Adds |
|---|---|
| `pip install ".[plot]"` | Matplotlib plots |
| `pip install ".[test]"` | pytest, Hypothesis and SymPy, to run the test suite |
| `pip install ".[oracles]"` | Qiskit, Aer, Cirq, qsim and Qulacs, for comparisons only |
| `pip install ".[gpu]"` | CuPy for an NVIDIA GPU with CUDA 12 |

The first call of each compiled kernel takes a moment while Numba compiles it. The result
is cached on disk, so later runs start fast.

## Two optional steps

- `ketforge calibrate` times the kernels on your machine, in about half a minute. The planner
  then predicts times for your computer instead of using the shipped reference table.
- `KETFORGE_MEMORY_LIMIT_GB=4` sets the largest total allocation. The default is half of
  your memory, at most 8 GiB.

## Running the tests

```bash
pip install ".[test]"
pytest                 # comparisons with other simulators are skipped if not installed
pytest -m "not slow"   # shorter
```
