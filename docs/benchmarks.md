# Benchmark methodology

## Rules

- Every engine and circuit pair runs in its own process.
- Each run warms up once and repeats five times. The median and the range are reported.
- Circuit construction is timed separately. ketforge's gate fusion counts as simulation time,
  as it does for the other simulators.
- The final state is compared with the state from a different engine, up to a global phase.
  A timing is valid only if the 2-norm distance is at most `1e-10` in double precision or
  `1e-5` in single precision. Invalid timings are marked, not hidden.
- Each run is saved as JSON with the hardware, versions, thread count, precision, gate count,
  depth, memory, error and every single time.
- All engines use the same number of threads and their default settings otherwise.

Peak memory is the growth of the process's peak over its level after a warm-up on a
three-qubit circuit. For small circuits this is below the measurement resolution.

## Reproduce

```bash
pip install ".[oracles]"
python scripts/run_benchmarks.py benchmarks/results        # about half an hour
ketforge bench --sizes 8 12 16 --engines ketforge aer      # a small version
```

The circuits are random brickwork (depth 20), GHZ, QFT of a random basis state, QAOA on a
ring, and ten circuits from MQT Bench. The MQT files were exported with
`scripts/export_mqt_bench.py` and are stored in `benchmarks/qasm`.

## Results

Measured on a cloud machine with two cores of an Intel Xeon at 2.8 GHz and 16 GB of memory,
with two threads. The machine's speed changes at times, so single runs differed by up to a
factor of three. All raw data are in `benchmarks/results`.

![Simulation time against qubits](images/benchmarks.png)

*Median of five runs; thin vertical lines show the range. qsim and Cirq work in single
precision, the others in double precision here.*

Median times. The last three columns are single precision.

| Circuit | ketforge | ketforge, fused | Aer | Qulacs | ketforge, fused | qsim | Cirq |
|---|---|---|---|---|---|---|---|
| Random, 20 qubits | 389 ms | 260 ms | 891 ms | 670 ms | 221 ms | **58.4 ms** | 1.58 s |
| Random, 22 qubits | 2.36 s | 1.17 s | 3.99 s | 5.00 s | 1.07 s | **294 ms** | not run |
| GHZ, 22 qubits | 70.1 ms | 134 ms | 345 ms | 62.4 ms | 101 ms | **37.2 ms** | not run |
| QAOA ring, 22 qubits | 609 ms | 385 ms | 812 ms | 970 ms | 288 ms | **113 ms** | not run |
| QFT, 22 qubits | 527 ms | 516 ms | 1.27 s | 974 ms | 327 ms | **222 ms** | not run |
| MQT amplitude estimation, 20 | 520 ms | 370 ms | 569 ms | 1.05 s | 174 ms | **52.7 ms** | 989 ms |
| MQT Deutsch-Jozsa, 20 | 51.5 ms | 51.0 ms | 82.7 ms | 61.8 ms | 47.9 ms | **15.9 ms** | 28.2 ms |
| MQT GHZ, 20 | 13.6 ms | 32.7 ms | 151 ms | 11.9 ms | 41.0 ms | **9.69 ms** | 21.6 ms |
| MQT graph state, 20 | 25.3 ms | 60.7 ms | 86.2 ms | 21.6 ms | 81.6 ms | 14.1 ms | **11.1 ms** |
| MQT QFT, 20 | 128 ms | 117 ms | 234 ms | 156 ms | 89.1 ms | **38.2 ms** | 512 ms |
| MQT phase estimation, 20 | 119 ms | 166 ms | 323 ms | 163 ms | 131 ms | **41.6 ms** | 644 ms |
| MQT random circuit, 20 | 1.80 s | **1.12 s** | 2.59 s | 3.12 s | 1.22 s | invalid | invalid |
| MQT VQE, real amplitudes, 20 | 92.3 ms | 111 ms | 253 ms | 152 ms | 116 ms | **19.6 ms** | 98.6 ms |
| MQT VQE, SU(2), 20 | 147 ms | 109 ms | 244 ms | 271 ms | 84.2 ms | **21.8 ms** | 213 ms |
| MQT W state, 20 | 88.4 ms | 88.6 ms | 290 ms | 159 ms | 116 ms | **22.7 ms** | 37.0 ms |

**What this shows**

- **qsim is the fastest** on almost every large circuit, usually two to six times faster than
  ketforge in single precision. Its kernels are written for the vector units of the CPU.
- On this machine ketforge was faster than Aer and Qulacs on the larger random, QAOA and QFT
  circuits. Machines with more cores may give another order.
- **Qulacs is up to six times faster on small circuits**, where Python overhead dominates
  ketforge's time.
- Fusion helps on deep circuits with 20 or more qubits, and hurts on small or sparse ones.
- 282 of 284 timings passed the correctness check. The two failures are qsim and Cirq on
  the MQT random circuit. Rounding over its 3,555 gates left errors of 4e-5 and 1.1e-5 in single
  precision, just above the limit of 1e-5.
- The largest error in double precision was 6e-14.

### Noise and matrix product states

Compared with Aer, both in double precision. Noise is depolarizing plus amplitude damping.

| Method | Circuit | ketforge | Aer |
|---|---|---|---|
| Density matrix | random, 4 qubits | **2.56 ms** | 8.13 ms |
| Density matrix | random, 6 qubits | **6.50 ms** | 12.7 ms |
| Density matrix | random, 8 qubits | 32.4 ms | **30.5 ms** |
| Density matrix | random, 10 qubits | **378 ms** | 380 ms |
| 1,000 trajectories | random, 6 qubits | **15.1 ms** | 75.3 ms |
| 1,000 trajectories | random, 10 qubits | **293 ms** | 665 ms |
| 1,000 trajectories | random, 14 qubits | **6.03 s** | 21.0 s |
| MPS | GHZ, 50 qubits | 6.18 ms | **1.65 ms** |
| MPS | Ising, 30 qubits | 32.9 ms | **10.9 ms** |
| MPS | Ising, 50 qubits | 70.5 ms | **19.0 ms** |
| MPS | random, 30 qubits, depth 8 | 37.0 ms | **11.9 ms** |
| MPS | random, 24 qubits, depth 12 | 122 ms | 125 ms |

Aer's MPS engine is about three times faster while tensors are small, because ketforge's
loop over gates runs in Python. The gap closes once the matrix decompositions dominate.

No GPU was available, so there are no GPU results.
