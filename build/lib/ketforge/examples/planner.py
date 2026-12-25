"""The planner picks a method for each problem and explains why."""

import ketforge as kf
from ketforge import noise
from ketforge.benchmarks import brickwork, ising_trotter
from ketforge.planner import Planner


def main():
    model = kf.NoiseModel().add_channel(noise.depolarizing(0.005))
    cases = [
        ("6 qubits, noisy", brickwork(6, 6, 1), model, "IIZZII"),
        ("12 qubits, noisy", brickwork(12, 6, 1), model, "I" * 5 + "ZZ" + "I" * 5),
        ("20 qubits, noisy, weakly entangled", ising_trotter(20, 4, 0.1), model, "I" * 9 + "ZZ" + "I" * 9),
        ("16 qubits, ideal", brickwork(16, 6, 1), None, "I" * 7 + "ZZ" + "I" * 7),
    ]
    chosen = []
    for title, circuit, noise_model, observable in cases:
        r = Planner().run(circuit, noise_model, seed=1, observables=observable, target_error=0.05)
        plan = r.metadata["plan"]
        chosen.append(plan["backend"])
        print(f"{title}: {plan['backend']} ({plan['reason']})")
        print(f"   <{observable}> = {r.expectations[observable]:.4f}; {r.accuracy}")
    print()
    print(Planner().plan(cases[1][1], model, seed=1, observables=cases[1][3], target_error=0.05).explain())
    return chosen


if __name__ == "__main__":
    main()
