"""Deutsch-Jozsa: one query separates constant from balanced functions."""

from ketforge import algorithms as alg


def main():
    constant = alg.deutsch_jozsa([1] * 16)
    balanced = alg.deutsch_jozsa([bin(x).count("1") % 2 for x in range(16)])
    for r in (constant, balanced):
        print(f"{r.verdict}: P(0000) = {r.zero_probability:.3f}, {r.quantum_queries} query "
              f"(zero-error classical worst case: {r.classical_queries_worst_case})")
    return constant.verdict, balanced.verdict


if __name__ == "__main__":
    main()
