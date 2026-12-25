"""Simon's algorithm: find a hidden XOR period."""

from ketforge import algorithms as alg


def main():
    r = alg.simon(alg.simon_oracle("10110", mask=5), seed=2)
    print(f"period {r.secret} after {r.quantum_queries} queries; equations y.s = 0 from y in {r.equations}")
    return r.secret


if __name__ == "__main__":
    main()
