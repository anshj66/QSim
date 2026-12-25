"""Amplitude estimation of an option payoff, checked against the exact sum.

A toy model: the price takes eight values with binomial probabilities. It shows the
algorithm, and says nothing about real markets.
"""

import math

import numpy as np

from ketforge import algorithms as alg


def main():
    prices = np.linspace(60, 140, 8)
    probabilities = np.array([math.comb(7, k) for k in range(8)]) / 2**7
    payoff = np.maximum(prices - 100, 0)
    scale = payoff.max()
    circuit, objective = alg.expectation_circuit(probabilities, payoff / scale)
    exact = float(probabilities @ payoff)
    print(f"exact expected payoff: {exact:.4f}")
    for t in (4, 6, 8):
        r = alg.amplitude_estimation(circuit, objective, t)
        samples = r.oracle_calls
        monte_carlo = math.sqrt(probabilities @ (payoff - exact) ** 2 / samples)
        print(f"{t} counting qubits: {r.estimate * scale:.4f} +- {r.error_bound * scale:.4f} with {samples} calls "
              f"(Monte Carlo standard error for as many samples: {monte_carlo:.4f})")
    ml = alg.maximum_likelihood_estimation(circuit, objective, seed=1)
    print(f"maximum likelihood: {ml.estimate * scale:.4f} +- {ml.error_bound * scale:.4f} with {ml.oracle_calls} calls")
    return r.estimate * scale - exact


if __name__ == "__main__":
    main()
