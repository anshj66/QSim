"""Bernstein-Vazirani: read a hidden bitstring with one query."""

from ketforge import algorithms as alg


def main():
    r = alg.bernstein_vazirani(alg.secret_oracle("1011001"))
    print(f"secret {r.secret} with probability {r.probability:.3f} after {r.quantum_queries} query "
          f"(classical: {r.classical_queries})")
    return r.secret


if __name__ == "__main__":
    main()
