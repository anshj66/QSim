"""Quantum phase estimation of a phase that is not a round binary fraction."""

import math

import ketforge as kf
from ketforge import algorithms as alg


def main():
    phi = 0.3141
    unitary, eigenstate = kf.Circuit(1).p(2 * math.pi * phi, 0), kf.Circuit(1).x(0)
    for t in (3, 5, 7):
        r = alg.phase_estimation(unitary, t, eigenstate)
        print(f"{t} counting qubits: {r.phase:.5f} (true {phi}), probability {r.probability:.3f}, "
              f"{r.controlled_applications} controlled applications")
    return r.phase


if __name__ == "__main__":
    main()
