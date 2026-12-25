"""Circuit instructions. Each is an immutable record; none of them simulates anything."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..errors import CircuitError
from ..gates import Gate


@dataclass(frozen=True)
class Condition:
    """True when classical ``bits`` hold ``value``; ``bits[j]`` is bit ``j`` of the value."""

    bits: tuple[int, ...]
    value: int = 1

    def __post_init__(self):
        object.__setattr__(self, "bits", tuple(int(b) for b in self.bits))
        if not self.bits or len(set(self.bits)) != len(self.bits):
            raise CircuitError("a condition needs distinct classical bits")
        if not 0 <= self.value < (1 << len(self.bits)):
            raise CircuitError(f"condition value {self.value} does not fit in {len(self.bits)} bit(s)")

    def holds(self, register: int) -> bool:
        return all(((register >> b) & 1) == ((self.value >> j) & 1) for j, b in enumerate(self.bits))


@dataclass(frozen=True)
class Operation:
    """Base class. ``condition`` makes the operation classically controlled."""

    condition: Condition | None = field(default=None, kw_only=True)

    @property
    def qubits(self) -> tuple[int, ...]:
        return ()

    @property
    def clbits_read(self) -> tuple[int, ...]:
        return self.condition.bits if self.condition else ()

    @property
    def clbits_written(self) -> tuple[int, ...]:
        return ()


@dataclass(frozen=True)
class GateOp(Operation):
    """``gate`` on ``targets``, applied where every one of ``controls`` is 1."""

    gate: Gate = None
    targets: tuple[int, ...] = ()
    controls: tuple[int, ...] = ()

    @property
    def qubits(self):
        return self.controls + self.targets

    @property
    def name(self) -> str:
        """Conventional name: one leading ``c`` per control, for example ``ccx``."""
        return "c" * len(self.controls) + self.gate.name

    def matrix(self):
        """Full matrix on ``self.qubits`` with the controls as the lowest bits."""
        from ..gates import controlled_matrix

        return controlled_matrix(self.gate.matrix, len(self.controls))

    def inverse(self) -> "GateOp":
        return replace(self, gate=self.gate.inverse())


@dataclass(frozen=True)
class Measure(Operation):
    qubit: int = 0
    clbit: int = 0
    name = "measure"

    @property
    def qubits(self):
        return (self.qubit,)

    @property
    def clbits_written(self):
        return (self.clbit,)


@dataclass(frozen=True)
class Reset(Operation):
    """Return a qubit to |0>, whatever its state or entanglement."""

    qubit: int = 0
    name = "reset"

    @property
    def qubits(self):
        return (self.qubit,)


@dataclass(frozen=True)
class Barrier(Operation):
    """No effect on the state. Stops the optimizer from moving gates across it."""

    on: tuple[int, ...] = ()
    name = "barrier"

    @property
    def qubits(self):
        return self.on


@dataclass(frozen=True)
class IfElse(Operation):
    """Run ``then_body`` if ``condition`` holds, otherwise ``else_body``."""

    then_body: tuple[Operation, ...] = ()
    else_body: tuple[Operation, ...] = ()
    name = "if"

    @property
    def qubits(self):
        return tuple(sorted({q for op in self.then_body + self.else_body for q in op.qubits}))

    @property
    def clbits_read(self):
        inner = {b for op in self.then_body + self.else_body for b in op.clbits_read}
        return tuple(sorted(inner | set(self.condition.bits)))

    @property
    def clbits_written(self):
        return tuple(sorted({b for op in self.then_body + self.else_body for b in op.clbits_written}))


@dataclass(frozen=True)
class WhileLoop(Operation):
    """Repeat ``body`` while ``condition`` holds, at most ``max_iterations`` times."""

    body: tuple[Operation, ...] = ()
    max_iterations: int = 100
    name = "while"

    @property
    def qubits(self):
        return tuple(sorted({q for op in self.body for q in op.qubits}))

    @property
    def clbits_read(self):
        return tuple(sorted({b for op in self.body for b in op.clbits_read} | set(self.condition.bits)))

    @property
    def clbits_written(self):
        return tuple(sorted({b for op in self.body for b in op.clbits_written}))


def remap(op: Operation, qubit_map, clbit_map) -> Operation:
    """Copy of ``op`` with relabelled qubits and classical bits."""
    cond = op.condition
    if cond is not None:
        cond = Condition(tuple(clbit_map[b] for b in cond.bits), cond.value)
    many = lambda ops: tuple(remap(o, qubit_map, clbit_map) for o in ops)
    if isinstance(op, GateOp):
        return GateOp(op.gate, tuple(qubit_map[q] for q in op.targets),
                      tuple(qubit_map[q] for q in op.controls), condition=cond)
    if isinstance(op, Measure):
        return Measure(qubit_map[op.qubit], clbit_map[op.clbit], condition=cond)
    if isinstance(op, Reset):
        return Reset(qubit_map[op.qubit], condition=cond)
    if isinstance(op, Barrier):
        return Barrier(tuple(qubit_map[q] for q in op.on), condition=cond)
    if isinstance(op, IfElse):
        return IfElse(many(op.then_body), many(op.else_body), condition=cond)
    if isinstance(op, WhileLoop):
        return WhileLoop(many(op.body), op.max_iterations, condition=cond)
    raise CircuitError(f"unknown operation {op!r}")
