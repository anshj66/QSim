"""Grover search: success probability rises and falls with the number of iterations."""

from ketforge import algorithms as alg


def main():
    for k in range(8):
        r = alg.grover_search(6, marked=[42], iterations=k)
        print(f"{k} iterations: {r.success_probability:.4f} (theory {r.predicted_probability:.4f})  "
              + "#" * round(40 * r.success_probability))
    best = alg.grover_search(6, marked=[42])
    print(f"best: {best.iterations} queries find {best.top_outcomes[0]}; "
          f"classical search needs {best.classical_queries_average:.1f} on average")
    return best.success_probability


if __name__ == "__main__":
    main()
