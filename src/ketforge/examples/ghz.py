"""GHZ states: perfect parity correlations, but no entanglement in any pair."""

import ketforge as kf


def main():
    n = 5
    circuit = kf.Circuit(n).h(0)
    for q in range(n - 1):
        circuit.cx(q, q + 1)
    result = kf.simulate(circuit, shots=2000, seed=1, backend="statevector", observables=["X" * n, "Z" + "I" * (n - 1)])
    print(result)
    pair = kf.reduced_density_matrix(result.state, [0, 1])
    print(f"concurrence of one pair: {kf.concurrence(pair):.3f}")
    return result.expectations["X" * n]


if __name__ == "__main__":
    main()
