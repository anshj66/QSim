"""Turn the measurements into the tables of the planner study.

    python analyze.py        # prints the summary and writes results/summary.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

RESULTS = Path(__file__).parent / "results"
METHODS = ("density_matrix", "trajectories", "mps")
SAFE_CUTOFF = 1e-10
MIN_RUNS = 100


def runs_needed(sigma, room):
    return max(MIN_RUNS, math.ceil((1.96 * sigma / room) ** 2))


def sigma_of(r):
    """Spread of single trajectories, from the largest sample at hand."""
    return r["sigma"]


def final_runs(sigma, room, start):
    """Where the planner's staged sampling stops, given the true spread.

    It stops at the first n with n >= z^2 (n sigma^2 + 2) / (n room^2), where 2 is the
    weight of the worst-case pseudo-samples.
    """
    plain, prior = (1.96 * sigma / room) ** 2, 2 * (1.96 / room) ** 2
    return max(start, MIN_RUNS, math.ceil(plain / 2 + math.sqrt(plain**2 / 4 + prior)))


def used_runs(r, name) -> int:
    v = r["variants"][name]
    if name == "no_pilot":
        return v["trajectories"]
    return final_runs(sigma_of(r), v["room"], v["pilot_trajectories"])


def times(r) -> dict:
    """Time to target for each method with perfect knowledge. ``inf`` if it cannot be used."""
    sigma, eps = sigma_of(r), r["eps"]
    out = {"density_matrix": r["density_matrix"]["seconds"] or math.inf,
           "trajectories": r["trajectories"]["target"]["seconds"], "mps": math.inf}
    for row in r["mps"]:
        if row["unit_seconds"] is None:
            continue
        bias = abs(row.get("bias", 0.0))
        if "bias" not in row and row["cutoff"] > SAFE_CUTOFF:
            continue  # the bias is unknown, so accuracy cannot be claimed
        if bias < 0.95 * eps:
            out["mps"] = min(out["mps"], row["unit_seconds"] * runs_needed(sigma, eps - bias))
    return out


def fixed_mps_time(r) -> float:
    """MPS at the tightest cutoff, for baselines that do not tune it."""
    row = next(x for x in r["mps"] if x["cutoff"] == SAFE_CUTOFF)
    return math.inf if row["unit_seconds"] is None else row["unit_seconds"] * runs_needed(sigma_of(r), r["eps"])


def variant_time(r, name) -> float:
    """Planning time plus the time of the chosen run, from measured times per trajectory."""
    v = r["variants"][name]
    if v["backend"] == "density_matrix":
        return v["plan_seconds"] + (r["density_matrix"]["seconds"] or math.inf)
    target = r["trajectories"]["target"]
    unit = target["seconds"] / target["runs"]
    if v["backend"] == "mps":
        row = next(x for x in r["mps"] if x["cutoff"] == v["cutoff"])
        unit = row["unit_seconds"] if row["unit_seconds"] is not None else math.inf
    reused = v["pilot_trajectories"] if v["pilot_engine"] == v["backend"] else 0
    return v["plan_seconds"] + max(0, used_runs(r, name) - reused) * unit


def success_probability(r, name) -> float:
    """Chance that the chosen configuration lands within eps, for normal errors."""
    v = r["variants"][name]
    if v["backend"] == "density_matrix":
        return 1.0
    bias = 0.0
    if v["backend"] == "mps":
        bias = next(x for x in r["mps"] if x["cutoff"] == v["cutoff"]).get("bias", 0.0)
    se = max(sigma_of(r) / math.sqrt(used_runs(r, name)), 1e-300)
    return float(ndtr((r["eps"] - bias) / se) - ndtr((-r["eps"] - bias) / se))


def threshold_choice(r, n0, n1=99):
    n = r["n"]
    return "density_matrix" if n <= n0 else "trajectories" if n <= n1 else "mps"


def baseline_time(r, method, free_knowledge=False):
    """Time of a fixed choice of method.

    A sampling baseline uses the planner's staged rule to find its number of trajectories, as
    registered. With ``free_knowledge`` it is told the smallest sufficient number instead,
    which no real policy could know.
    """
    if method == "density_matrix":
        return times(r)["density_matrix"]
    ideal = fixed_mps_time(r) if method == "mps" else times(r)["trajectories"]
    if free_knowledge:
        return ideal
    return ideal * final_runs(sigma_of(r), r["eps"], MIN_RUNS) / runs_needed(sigma_of(r), r["eps"])


def memory_of(r, method) -> int:
    if method == "density_matrix":
        return r["density_matrix"]["memory"]
    if method == "trajectories":
        return r["trajectories"]["memory"]
    return next(x for x in r["mps"] if x["unit_seconds"] is not None)["memory"]


def log_slowdown(r, seconds):
    return math.log(seconds / min(times(r).values()))


def fit(records) -> dict:
    """Correction factors and baseline thresholds from the training families."""
    ratios = {m: [] for m in METHODS}
    for r in records:
        d = r["density_matrix"]
        if d["seconds"]:
            ratios["density_matrix"].append(math.log(d["seconds"] / d["predicted"]))
        t = r["trajectories"]["target"]
        ratios["trajectories"].append(math.log(t["seconds"] / t["predicted"]))
        ratios["mps"] += [math.log(x["unit_seconds"] / x["predicted_unit"]) for x in r["mps"] if x["unit_seconds"]]
    corrections = {m: math.exp(float(np.mean(v))) for m, v in ratios.items() if v}
    spread = {m: math.exp(float(np.std(v))) for m, v in ratios.items() if v}

    def score(n0, n1):
        total = [min(log_slowdown(r, max(baseline_time(r, threshold_choice(r, n0, n1), True), 1e-12)), math.log(1e3)) for r in records]
        return float(np.mean(total))

    one = min(range(3, 15), key=lambda a: score(a, 99))
    two = min(((a, b) for a in range(3, 15) for b in range(a, 22)), key=lambda ab: score(*ab))
    return {"corrections": corrections, "spread_factor": spread, "threshold": one, "two_thresholds": list(two),
            "training_cases": len(records)}


def wilson(k, n, z=1.96):
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


AER = {"density_matrix": "density_matrix", "statevector": "trajectories", "matrix_product_state": "mps",
       "stabilizer": "trajectories", "extended_stabilizer": "trajectories", "tensor_network": "trajectories"}


def policies(records, fitted, free_knowledge=False) -> dict:
    """{policy: [(method, seconds) per case]}"""
    cost = lambda r, m: baseline_time(r, m, free_knowledge)
    n0, (a, b) = fitted["threshold"], fitted["two_thresholds"]
    out = {
        "planner (end to end)": [(r["end_to_end"]["backend"], r["end_to_end"]["seconds"]) for r in records],
        "always density matrix": [("density_matrix", times(r)["density_matrix"]) for r in records],
        "always trajectories": [("trajectories", cost(r, "trajectories")) for r in records],
        f"threshold (n <= {n0})": [(m := threshold_choice(r, n0), cost(r, m)) for r in records],
        f"two thresholds ({a}, {b})": [(m := threshold_choice(r, a, b), cost(r, m)) for r in records],
        "Aer automatic": [(m := AER.get(r["aer_method"], "trajectories"), cost(r, m)) for r in records],
    }
    for name, label in (("planner", "planner (composed)"), ("no_pilot", "no pilot"),
                        ("no_entanglement", "no entanglement features"), ("fixed_split", "fixed error split")):
        out[label] = [(r["variants"][name]["backend"], variant_time(r, name)) for r in records]
    return out


def compare(records, fitted, free_knowledge, seed=0):
    """Tables of slowdowns against the oracle, and of time ratios against the planner."""
    rng = np.random.default_rng(seed)
    best = [min(times(r), key=times(r).get) for r in records]
    fastest = np.array([min(times(r).values()) for r in records])
    rows, slow = {}, {}
    for name, choices in policies(records, fitted, free_knowledge).items():
        seconds = np.array([s for _, s in choices])
        solved = np.isfinite(seconds)
        ratio = seconds[solved] / fastest[solved]
        logs = np.log(ratio)
        boots = [np.mean(rng.choice(logs, len(logs))) for _ in range(4000)]
        used = [memory_of(r, m) for r, (m, t) in zip(records, choices) if math.isfinite(t)]
        slow[name] = np.where(solved, np.log(np.where(solved, seconds, 1) / fastest), np.nan)
        rows[name] = {
            "solved": int(solved.sum()), "selection": float(np.mean([m == b for (m, _), b in zip(choices, best)])),
            "within_1.25x": float(np.sum(ratio <= 1.25) / len(records)), "within_2x": float(np.sum(ratio <= 2) / len(records)),
            "geomean_slowdown": float(np.exp(logs.mean())),
            "geomean_interval": [float(x) for x in np.exp(np.percentile(boots, [2.5, 97.5]))],
            "peak_memory_bytes": int(max(used)), "median_slowdown": float(np.median(ratio)),
            "worst_slowdown": float(ratio.max()), "total_seconds": float(seconds[solved].sum()),
        }
    comparisons = {}
    full = slow["planner (end to end)"]
    for name, other in slow.items():
        both = np.isfinite(other) & np.isfinite(full)
        d = (other - full)[both]
        boots = [np.mean(rng.choice(d, len(d))) for _ in range(4000)]
        low, high = np.percentile(boots, [2.5, 97.5])
        comparisons[name] = {"cases": int(both.sum()), "time_ratio_vs_planner": float(np.exp(d.mean())),
                             "interval": [float(np.exp(low)), float(np.exp(high))]}
    return rows, comparisons


def summarize(records, fitted) -> dict:
    best = [min(times(r), key=times(r).get) for r in records]
    fastest = np.array([min(times(r).values()) for r in records])
    rows, comparisons = compare(records, fitted, False)
    ideal_rows, ideal_comparisons = compare(records, fitted, True)
    long = [r for r, t in zip(records, fastest) if t >= 0.05]
    long_rows, long_comparisons = compare(long, fitted, False)
    right = np.array([r["end_to_end"]["backend"] == b for r, b in zip(records, best)])
    accurate = np.array([r["end_to_end"]["within_target"] for r in records])
    both = int((right & accurate).sum())
    names = ("planner", "no_pilot", "no_entanglement", "fixed_split")
    return {
        "cases": len(records), "fastest_method_counts": {m: best.count(m) for m in METHODS},
        "primary_successes": both, "primary_share": both / len(records), "primary_interval": wilson(both, len(records)),
        "selection_successes": int(right.sum()), "accuracy_successes": int(accurate.sum()),
        "accuracy_interval": wilson(int(accurate.sum()), len(records)),
        "sampled_accuracy": [int(sum(r["end_to_end"]["within_target"] for r in records if r["end_to_end"]["backend"] != "density_matrix")),
                             int(sum(r["end_to_end"]["backend"] != "density_matrix" for r in records))],
        "calculated_success_probability": {k: float(np.mean([success_probability(r, k) for r in records])) for k in names},
        "oracle_total_seconds": float(fastest.sum()),
        "policies": rows, "comparisons": comparisons,
        "policies_with_free_knowledge": ideal_rows, "comparisons_with_free_knowledge": ideal_comparisons,
        "long_cases": len(long), "policies_long_cases": long_rows, "comparisons_long_cases": long_comparisons,
        "by_family": {f: {"cases": sum(r["family"] == f for r in records),
                          "right": int(sum(x for x, r in zip(right, records) if r["family"] == f)),
                          "accurate": int(sum(x for x, r in zip(accurate, records) if r["family"] == f))}
                      for f in dict.fromkeys(r["family"] for r in records)},
        "mistakes": [{"case": r["name"], "n": r["n"], "eps": r["eps"], "chosen": r["end_to_end"]["backend"], "fastest": b,
                      "slowdown": r["end_to_end"]["seconds"] / min(times(r).values()),
                      "slowdown_of_method": times(r)[r["end_to_end"]["backend"]] / min(times(r).values())}
                     for r, b, ok in zip(records, best, right) if not ok],
        "inaccurate": [{"case": r["name"], "n": r["n"], "eps": r["eps"], "error": r["end_to_end"]["error"],
                        "chosen": r["end_to_end"]["backend"]} for r in records if not r["end_to_end"]["within_target"]],
        "peak_memory_bytes": max(r["end_to_end"]["memory"] for r in records),
    }


def load(split):
    return [json.loads(line) for line in (RESULTS / f"{split}.jsonl").read_text().splitlines()]


def show(title, rows, comparisons):
    print(f"\n{title}")
    print(f"{'policy':28s} solved  select  <1.25x   <2x   geomean  median   worst   total s   time vs planner [95%]")
    for name, p in rows.items():
        c = comparisons[name]
        print(f"{name:28s} {p['solved']:5d}  {p['selection']:6.1%}  {p['within_1.25x']:6.1%} {p['within_2x']:6.1%} "
              f"{p['geomean_slowdown']:8.2f} {p['median_slowdown']:7.2f} {p['worst_slowdown']:8.1f} {p['total_seconds']:8.1f}"
              f"   {c['time_ratio_vs_planner']:.2f} [{c['interval'][0]:.2f}, {c['interval'][1]:.2f}]")


def main():
    fitted = json.loads((RESULTS / "fitted.json").read_text())
    s = summarize(load("held_out"), fitted)
    (RESULTS / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if "polic" not in k and "compar" not in k}, indent=1))
    show("All cases, every sampling policy with the staged rule (registered comparison)", s["policies"], s["comparisons"])
    show(f"The {s['long_cases']} cases whose fastest method takes at least 50 ms", s["policies_long_cases"], s["comparisons_long_cases"])
    show("All cases, baselines told the number of trajectories for free", s["policies_with_free_knowledge"],
         s["comparisons_with_free_knowledge"])


if __name__ == "__main__":
    main()
