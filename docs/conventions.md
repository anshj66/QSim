# Mathematical conventions and specification

Everything in the library follows this page. The tests check each statement.

## States

- `n` qubits have `N = 2^n` amplitudes. The amplitude of `|x>` is stored at index
  `x = sum_q b_q 2^q`, so **qubit 0 is the least significant bit**.
- Bitstrings and Pauli strings put qubit 0 on the right: in `'10'` qubit 1 is 1, and `'ZI'`
  acts with Z on qubit 1.
- `a.tensor(b)` places the qubits of `b` above those of `a`, so its vector is `b kron a`.
- A density matrix has entries `rho[r, c] = <r| rho |c>`.

## Gates

For a gate on qubits `(q0, q1, ...)`, `q0` is the lowest bit of the matrix index. Controls
come before targets, so they are the lowest bits.

| Gate | Definition |
|---|---|
| `rx, ry, rz(t)` | `exp(-i t P / 2)` |
| `p(t)` | `diag(1, e^(i t))`. Equal to `rz(t)` only up to a global phase |
| `u(t, f, l)` | `[[cos t/2, -e^(i l) sin t/2], [e^(i f) sin t/2, e^(i (f+l)) cos t/2]]` |
| `rxx, ryy, rzz(t)` | `exp(-i t PP / 2)` |
| `sx` | `[[1+i, 1-i], [1-i, 1+i]] / 2`, so `sx sx = x` |
| `iswap` | swaps `\|01>` and `\|10>` with a factor `i` |
| `p` and `rz` with a control | differ physically: the phase becomes relative |

A gate on target `t` combines pairs of amplitudes whose indices differ only in bit `t`.
No kernel ever forms a `2^n x 2^n` matrix.

## QFT

`QFT |j> = (1/sqrt N) sum_k e^(+2 pi i j k / N) |k>`. NumPy's forward FFT uses the opposite
sign, so the QFT of a vector equals `numpy.fft.ifft(v, norm="ortho")`.

## Measurement

Outcome `b` on qubit `q` has probability `sum |a_x|^2` over `x` with `b_q = b`. The state is
then projected and renormalized. In the counts, classical bit 0 is the rightmost character.

## Channels

A channel is `E(rho) = sum_i K_i rho K_i^dagger` with `sum_i K_i^dagger K_i = I`.

| Channel | Kraus operators or action |
|---|---|
| bit flip, phase flip, bit-phase flip `(p)` | `(1-p) rho + p P rho P` with `P = X, Z, Y` |
| depolarizing `(p, k)` | `(1-p) rho + p/(4^k-1) sum_{P != I} P rho P` |
| amplitude damping `(g)` | `K0 = diag(1, sqrt(1-g))`, `K1 = sqrt(g) \|0><1\|` |
| phase damping `(l)` | coherences multiplied by `sqrt(1-l)` |
| thermal relaxation `(T1, T2, t)` | populations relax with `e^(-t/T1)`, coherences with `e^(-t/T2)`, `T2 <= 2 T1` |

Here `p` in `depolarizing` is the probability of a random non-identity Pauli. Some
libraries use `p' = p 4^k / (4^k - 1)`, the weight of the maximally mixed state.

Channels are applied after the gate they are attached to. `Readout error` acts on the
recorded bit and leaves the state alone.

## Analysis

| Quantity | Definition |
|---|---|
| fidelity | `F = \|<a\|b>\|^2`, and `(tr sqrt(sqrt(r) s sqrt(r)))^2` for mixed states |
| trace distance | `\|\|r - s\|\|_1 / 2` |
| entropy | base-2 logarithm |
| concurrence | Wootters' formula, 0 to 1 |
| equivalence of circuits | `\|tr(U^dagger V)\| / 2^n = 1` |

## Error reporting

- `exact` is true only when nothing was sampled or truncated.
- `sampling_error` is one standard error.
- `truncation_error` is `1 - prod_i (1 - w_i)`, where `w_i` are the discarded weights of the
  matrix product state. It estimates the infidelity.
- `numerical_error` is machine epsilon times the square root of the gate count, or the
  measured norm drift if that is larger. It is an estimate, not a bound.
