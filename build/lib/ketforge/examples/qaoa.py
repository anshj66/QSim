"""QAOA for MaxCut on a small weighted graph."""

from ketforge import algorithms as alg


def main():
    edges = [(0, 1, 1.0), (1, 2, 2.0), (2, 3, 1.5), (3, 4, 1.0), (4, 0, 0.5), (0, 2, 1.0)]
    for layers in (1, 2, 3):
        r = alg.qaoa_maxcut(5, edges, layers=layers, seed=0)
        print(f"p = {layers}: expected cut {r.expected_cut:.3f} of {r.optimum:.1f} "
              f"(ratio {r.approximation_ratio:.3f}), likeliest string {r.best_sample} cuts {r.best_sample_cut:.1f}")
    return r.approximation_ratio


if __name__ == "__main__":
    main()
