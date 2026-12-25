"""Shor's algorithm factors 15 with a generic modular-exponentiation circuit."""

from ketforge import algorithms as alg


def main():
    r = alg.factor(15, seed=1, allow_shortcuts=False)
    p = r.period
    print(f"{r.number} = {r.factors[0]} x {r.factors[1]}, by {r.method}")
    print(f"base {p.base} has period {p.period}; circuit: {p.num_qubits} qubits, {p.num_gates} gates, depth {p.depth}")
    print(f"measured phases (out of 256): { {int(k, 2): v for k, v in p.measurements.items()} }")
    return r.factors


if __name__ == "__main__":
    main()
