# Algorithms guide

Everything is in `ketforge.algorithms`. Each module's docstring derives its formulas, and
each algorithm has an example: `ketforge example shor`.

A simulator pays about `2^n` per gate, so its run time never shows a quantum speedup.
Compare query counts instead. `query_counts(n)` returns them.

| Algorithm | Call | Why it works | Limitation |
|---|---|---|---|
| Superdense coding | `send("10")` | Local Paulis turn a shared Bell pair into four orthogonal states | The pair must be shared first |
| Teleportation | `teleport(state)` | A Bell measurement leaves `X^b Z^a psi` on Bob's side | Needs two classical bits, so it is not faster than light |
| Deutsch-Jozsa | `deutsch_jozsa(table)` | The amplitude of `0...0` is the average of `(-1)^f(x)` | Random classical queries also do well if small errors are allowed |
| Bernstein-Vazirani | `bernstein_vazirani(oracle)` | The Hadamard transform of `(-1)^(s.x)` is `s` | The gain is `n` to 1, not exponential |
| Simon | `simon(oracle)` | Each run gives `y` with `y.s = 0`; linear algebra mod 2 finds `s` | Needs an oracle with a promised structure |
| QFT | `qft_circuit(n)` | Factorizes the Fourier matrix into `n(n+1)/2` gates plus swaps | The amplitudes cannot be read out directly |
| Phase estimation | `phase_estimation(U, t)` | Writes `e^(2 pi i phi j)` into a register, then inverts the QFT | `2^t - 1` controlled applications for `t` bits |
| Grover | `grover_search(n, marked)` | Each step rotates by `2 theta`, `sin^2 theta = M/N` | Quadratic gain only; needs `M` |
| Counting | `quantum_counting(n, marked, t)` | Phase estimation of the Grover rotation | Error about `sqrt(M N)/2^t` |
| Amplitude estimation | `amplitude_estimation(A, q, t)` | Same, for any state preparation `A` | Deep circuits; loading data can cost more than it saves |
| VQE | `vqe(H, ansatz, x0)` | `<H>` is never below the ground energy; exact parameter-shift gradients | Local minima and barren plateaus |
| QAOA | `qaoa_maxcut(n, edges, p)` | Alternates cost and mixer; 3/4 on a ring at `p = 1` | No proven advantage at small depth |
| Shor | `factor(15)` | The phases of `y -> a y mod N` reveal the period of `a` | `2n + 3` qubits; only tiny `N` can be simulated |

Notes:

- **Shor** uses a generic modular exponentiation circuit (Beauregard's construction). It is
  given `a` and `N` only. The result reports the period it recovered, and
  `allow_shortcuts=False` stops it from using a lucky common divisor.
- **Simon and Grover** oracles are built from the hidden answer, because something has to
  hold it. The algorithms only call the oracle.
- **VQE** uses the standard two-qubit hydrogen Hamiltonian at 0.735 angstrom, quoted from the
  Qiskit documentation. The tests check its spectrum, not its derivation.
- **Amplitude estimation** also has a version without phase estimation,
  `maximum_likelihood_estimation`.
