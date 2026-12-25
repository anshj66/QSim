"""Amplitude damping: decay of the excited state follows (1 - gamma)^k."""

import ketforge as kf
from ketforge import noise


def main():
    gamma, worst = 0.1, 0.0
    model = kf.NoiseModel().add_channel(noise.amplitude_damping(gamma), gates="id")
    for k in (0, 1, 2, 5, 10, 20):
        circuit = kf.Circuit(1).x(0)
        for _ in range(k):
            circuit.id(0)
        rho = kf.simulate(circuit, model, backend="density_matrix").state
        p1, theory = rho.probabilities()[1], (1 - gamma) ** k
        worst = max(worst, abs(p1 - theory))
        print(f"after {k:2d} steps: P(1) = {p1:.6f}, theory {theory:.6f}")
    return worst


if __name__ == "__main__":
    main()
