"""Quantum trajectories converge to the density matrix as 1/sqrt(R)."""

import ketforge as kf
from ketforge import noise
from ketforge.benchmarks import brickwork


def main():
    circuit = brickwork(6, 5, seed=2)
    model = kf.NoiseModel().add_channel(noise.amplitude_damping(0.05))
    exact = kf.simulate(circuit, model, backend="density_matrix", observables="IIZZII").expectations["IIZZII"]
    print(f"density matrix: {exact:.6f}")
    pulls = []
    for runs in (100, 1000, 10000):
        r = kf.simulate(circuit, model, backend="trajectories", trajectories=runs, seed=1, observables="IIZZII")
        value, error = r.expectations["IIZZII"], r.expectation_errors["IIZZII"]
        pulls.append(abs(value - exact) / error)
        print(f"{runs:6d} trajectories: {value:.6f} +- {error:.6f}, off by {pulls[-1]:.1f} standard errors")
    return max(pulls)


if __name__ == "__main__":
    main()
