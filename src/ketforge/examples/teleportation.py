"""Teleport a random qubit, without and with noise."""

import ketforge as kf
from ketforge import algorithms as alg, noise


def main():
    psi = kf.random_state(1, seed=3)
    print(alg.teleportation_circuit().draw())
    for seed in range(4):
        r = alg.teleport(psi, seed=seed)
        print(f"Alice measured {r.outcome}; Bob's fidelity {r.fidelity:.12f}")
    noisy = kf.NoiseModel().add_channel(noise.depolarizing(0.02))
    f = alg.average_fidelity(psi, noisy)
    print(f"average fidelity with 2% depolarizing noise per gate: {f:.4f}")
    return f


if __name__ == "__main__":
    main()
