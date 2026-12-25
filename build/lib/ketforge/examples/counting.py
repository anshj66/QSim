"""Quantum counting: estimate how many items an oracle marks."""

from ketforge import algorithms as alg


def main():
    r = alg.quantum_counting(5, marked=[1, 4, 9, 16, 25], num_counting=7)
    print(f"estimate {r.estimate:.2f} +- {r.error_bound:.2f}, rounded {r.rounded}, using {r.queries} queries")
    return r.rounded


if __name__ == "__main__":
    main()
