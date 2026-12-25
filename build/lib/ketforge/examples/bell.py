"""Bell state: create it, sample it, and measure its entanglement."""

import ketforge as kf


def main():
    circuit = kf.Circuit(2).h(0).cx(0, 1)
    print(circuit.draw())
    result = kf.simulate(circuit, shots=1000, seed=7, backend="statevector")
    print(result)
    entropy = kf.entanglement_entropy(result.state, [0])
    print(f"entanglement entropy: {entropy:.3f} bits, concurrence: {kf.concurrence(result.state):.3f}")
    return entropy


if __name__ == "__main__":
    main()
