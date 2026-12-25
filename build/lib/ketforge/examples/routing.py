"""Optimize a circuit, route it onto a line of qubits, and prove it is unchanged."""

from ketforge.benchmarks import random_circuit
from ketforge.optimization import optimize
from ketforge.routing import CouplingMap, decompose_wide_gates, respects, route
from ketforge.verification import equivalent, equivalent_after_routing


def main():
    circuit = random_circuit(5, 40, seed=4, max_controls=1)
    circuit.operations = [op for op in circuit.operations if len(op.qubits) <= 2]
    circuit.compose(circuit.copy().inverse()).compose(random_circuit(5, 15, seed=5, max_controls=0))
    circuit = decompose_wide_gates(circuit)
    circuit.operations = [op for op in circuit.operations if len(op.qubits) <= 2]
    small = optimize(circuit)
    print(f"optimizer: {circuit.num_gates} gates -> {small.num_gates}, equivalent: {equivalent(circuit, small)}")
    line = CouplingMap.line(5)
    routed = route(small, line, seed=0)
    same = equivalent_after_routing(small, routed.circuit, routed.initial_layout, routed.final_layout)
    print(f"router: {routed.swaps_added} SWAPs added, connectivity respected: {respects(routed.circuit, line)}, "
          f"equivalent: {same}")
    return bool(same)


if __name__ == "__main__":
    main()
