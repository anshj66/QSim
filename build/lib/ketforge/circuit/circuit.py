"""The circuit builder: registers, gates, measurement, composition and control flow."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np

from ..errors import CircuitError
from ..gates import Gate
from .operations import (
    Barrier, Condition, GateOp, IfElse, Measure, Operation, Reset, WhileLoop, remap,
)


@dataclass(frozen=True)
class Register:
    """A named, contiguous block of qubits or classical bits. ``reg[i]`` is a global index."""

    name: str
    offset: int
    size: int
    kind: str = "quantum"

    def __getitem__(self, i):
        if isinstance(i, slice):
            return list(range(self.offset, self.offset + self.size))[i]
        if not -self.size <= i < self.size:
            raise IndexError(f"index {i} is outside register '{self.name}' of size {self.size}")
        return self.offset + (i % self.size)

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(range(self.offset, self.offset + self.size))


def _as_list(values) -> list:
    """One index or an iterable of indices, as a list."""
    if isinstance(values, (int, np.integer)):
        return [values]
    try:
        return list(values)
    except TypeError:
        raise CircuitError(f"{values!r} is not an index or a list of indices") from None


class Circuit:
    """A sequence of operations on qubits and classical bits.

    Gate methods return the circuit, so calls can be chained::

        bell = Circuit(2, 2).h(0).cx(0, 1).measure_all()

    Every method that takes controls lists them first: ``cx(control, target)``.
    """

    def __init__(self, num_qubits: int = 0, num_clbits: int = 0, name: str = "circuit"):
        for value, what in ((num_qubits, "qubits"), (num_clbits, "classical bits")):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise CircuitError(f"the number of {what} must be a non-negative integer")
        self.name = name
        self.num_qubits = 0
        self.num_clbits = 0
        self.registers: dict[str, Register] = {}
        self.operations: list[Operation] = []
        self.metadata: dict = {}
        self._condition: Condition | None = None
        if num_qubits:
            self.add_qubits(int(num_qubits), "q")
        if num_clbits:
            self.add_clbits(int(num_clbits), "c")

    # --- registers --------------------------------------------------------

    def _add_register(self, size, name, kind, offset):
        if size < 1:
            raise CircuitError("a register needs at least one element")
        if name is None:
            prefix = "q" if kind == "quantum" else "c"
            i = 0
            while f"{prefix}{i}" in self.registers:
                i += 1
            name = f"{prefix}{i}"
        if name in self.registers:
            raise CircuitError(f"register '{name}' already exists")
        register = Register(name, offset, size, kind)
        self.registers[name] = register
        return register

    def add_qubits(self, size: int, name: str | None = None) -> Register:
        register = self._add_register(size, name, "quantum", self.num_qubits)
        self.num_qubits += size
        return register

    def add_clbits(self, size: int, name: str | None = None) -> Register:
        register = self._add_register(size, name, "classical", self.num_clbits)
        self.num_clbits += size
        return register

    # --- validation -------------------------------------------------------

    def _check_qubits(self, qubits):
        out = []
        for q in qubits:
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                raise CircuitError(f"qubit index {q!r} is not an integer")
            if not 0 <= q < self.num_qubits:
                raise CircuitError(f"qubit {q} is out of range for {self.num_qubits} qubits")
            out.append(int(q))
        if len(set(out)) != len(out):
            raise CircuitError(f"duplicate qubits {out}: controls and targets must all differ")
        return tuple(out)

    def _check_clbits(self, bits):
        for b in bits:
            if isinstance(b, bool) or not isinstance(b, (int, np.integer)) or not 0 <= b < self.num_clbits:
                raise CircuitError(f"classical bit {b!r} is out of range for {self.num_clbits} bits")
        return tuple(int(b) for b in bits)

    def make_condition(self, bits, value: int = 1) -> Condition:
        """Condition on one bit, several bits, or a classical register."""
        bits = tuple(_as_list(bits))
        return Condition(self._check_clbits(bits), int(value))

    def add(self, op: Operation) -> "Circuit":
        """Append an operation after checking all of its indices."""
        if self._condition is not None and not isinstance(op, Barrier):
            if op.condition is not None:
                raise CircuitError("conditions cannot be nested; use if_else for that")
            op = replace(op, condition=self._condition)
        self._validate(op)
        self.operations.append(op)
        return self

    def _validate(self, op):
        self._check_qubits(op.qubits)
        self._check_clbits(op.clbits_read)
        self._check_clbits(op.clbits_written)
        if isinstance(op, GateOp) and len(op.targets) != op.gate.num_qubits:
            raise CircuitError(
                f"gate '{op.gate.name}' acts on {op.gate.num_qubits} target(s), got {len(op.targets)}"
            )
        for body in ("then_body", "else_body", "body"):
            for inner in getattr(op, body, ()):
                self._validate(inner)

    # --- gates ------------------------------------------------------------

    def gate(self, gate, targets, controls=(), params=()) -> "Circuit":
        """Append any gate by name or :class:`Gate`, with any number of controls."""
        if not isinstance(gate, Gate):
            gate = Gate(gate, params)
        targets = tuple(_as_list(targets))
        controls = tuple(_as_list(controls))
        self._check_qubits(controls + targets)
        return self.add(GateOp(gate, tuple(map(int, targets)), tuple(map(int, controls))))

    def _each(self, name, qubits, params=()):
        """Single-qubit gates accept one qubit or an iterable of qubits."""
        for q in _as_list(qubits):
            self.gate(name, q, params=params)
        return self

    def id(self, q): return self._each("id", q)
    def x(self, q): return self._each("x", q)
    def y(self, q): return self._each("y", q)
    def z(self, q): return self._each("z", q)
    def h(self, q): return self._each("h", q)
    def s(self, q): return self._each("s", q)
    def sdg(self, q): return self._each("sdg", q)
    def t(self, q): return self._each("t", q)
    def tdg(self, q): return self._each("tdg", q)
    def sx(self, q): return self._each("sx", q)
    def sxdg(self, q): return self._each("sxdg", q)
    def rx(self, theta, q): return self._each("rx", q, (theta,))
    def ry(self, theta, q): return self._each("ry", q, (theta,))

    def rz(self, theta, q):
        """diag(e^(-i theta/2), e^(i theta/2)). See :meth:`p` for diag(1, e^(i theta))."""
        return self._each("rz", q, (theta,))

    def p(self, theta, q):
        """Phase gate diag(1, e^(i theta))."""
        return self._each("p", q, (theta,))

    def u(self, theta, phi, lam, q): return self._each("u", q, (theta, phi, lam))
    def cx(self, control, target): return self.gate("x", target, control)
    cnot = cx
    def cy(self, control, target): return self.gate("y", target, control)
    def cz(self, control, target): return self.gate("z", target, control)
    def ch(self, control, target): return self.gate("h", target, control)
    def crx(self, theta, control, target): return self.gate("rx", target, control, (theta,))
    def cry(self, theta, control, target): return self.gate("ry", target, control, (theta,))
    def crz(self, theta, control, target): return self.gate("rz", target, control, (theta,))
    def cp(self, theta, control, target): return self.gate("p", target, control, (theta,))
    def swap(self, a, b): return self.gate("swap", (a, b))
    def iswap(self, a, b): return self.gate("iswap", (a, b))
    def rxx(self, theta, a, b): return self.gate("rxx", (a, b), params=(theta,))
    def ryy(self, theta, a, b): return self.gate("ryy", (a, b), params=(theta,))
    def rzz(self, theta, a, b): return self.gate("rzz", (a, b), params=(theta,))
    def ccx(self, c0, c1, target): return self.gate("x", target, (c0, c1))
    toffoli = ccx
    def cswap(self, control, a, b): return self.gate("swap", (a, b), control)
    fredkin = cswap
    def mcx(self, controls, target): return self.gate("x", target, controls)
    def mcz(self, controls, target): return self.gate("z", target, controls)
    def mcp(self, theta, controls, target): return self.gate("p", target, controls, (theta,))

    def unitary(self, matrix, targets, controls=(), label=None) -> "Circuit":
        """Arbitrary unitary. ``targets[0]`` is the least significant bit of the matrix index."""
        return self.gate(Gate("unitary", matrix=matrix, label=label), targets, controls)

    # --- non-unitary operations --------------------------------------------

    def measure(self, qubits, clbits) -> "Circuit":
        """Measure qubits into classical bits, pairwise."""
        qubits = _as_list(qubits)
        clbits = _as_list(clbits)
        if len(qubits) != len(clbits):
            raise CircuitError("measure needs one classical bit per qubit")
        for q, c in zip(qubits, clbits):
            self._check_qubits((q,)), self._check_clbits((c,))
            self.add(Measure(int(q), int(c)))
        return self

    def measure_all(self) -> "Circuit":
        """Measure qubit ``i`` into classical bit ``i``, adding bits if needed."""
        if self.num_clbits < self.num_qubits:
            self.add_clbits(self.num_qubits - self.num_clbits)
        return self.measure(range(self.num_qubits), range(self.num_qubits))

    def reset(self, qubits) -> "Circuit":
        for q in _as_list(qubits):
            self._check_qubits((q,))
            self.add(Reset(int(q)))
        return self

    def barrier(self, *qubits) -> "Circuit":
        return self.add(Barrier(self._check_qubits(qubits or range(self.num_qubits))))

    # --- classical control --------------------------------------------------

    @contextmanager
    def when(self, bits, value: int = 1):
        """Apply every operation added inside the ``with`` block only if the bits match."""
        if self._condition is not None:
            raise CircuitError("conditions cannot be nested; use if_else for that")
        self._condition = self.make_condition(bits, value)
        try:
            yield self
        finally:
            self._condition = None

    def _body(self, body):
        if body is None:
            return ()
        if body.num_qubits > self.num_qubits or body.num_clbits > self.num_clbits:
            raise CircuitError("a control-flow body must fit inside the parent circuit")
        return tuple(body.operations)

    def if_else(self, bits, value, then_body: "Circuit", else_body: "Circuit | None" = None) -> "Circuit":
        """Classical branch. Bodies use the parent circuit's indices."""
        return self.add(IfElse(self._body(then_body), self._body(else_body),
                               condition=self.make_condition(bits, value)))

    def while_loop(self, bits, value, body: "Circuit", max_iterations: int = 100) -> "Circuit":
        """Repeat ``body`` while the bits hold ``value``. The cap guarantees termination."""
        if max_iterations < 1:
            raise CircuitError("max_iterations must be positive")
        return self.add(WhileLoop(self._body(body), int(max_iterations),
                                  condition=self.make_condition(bits, value)))

    def for_loop(self, iterations: int, body) -> "Circuit":
        """Unroll a loop. ``body`` is a circuit, or a function from the index to a circuit."""
        for i in range(iterations):
            self.compose(body(i) if callable(body) else body)
        return self

    # --- composition --------------------------------------------------------

    def compose(self, other: "Circuit", qubits=None, clbits=None) -> "Circuit":
        """Append ``other`` as a subcircuit; its qubit ``i`` becomes ``qubits[i]``."""
        qubits = list(range(other.num_qubits)) if qubits is None else list(qubits)
        clbits = list(range(other.num_clbits)) if clbits is None else list(clbits)
        if len(qubits) != other.num_qubits or len(clbits) != other.num_clbits:
            raise CircuitError("the qubit and bit maps must match the subcircuit's size")
        self._check_qubits(qubits)
        self._check_clbits(clbits)
        if len(set(clbits)) != len(clbits):
            raise CircuitError("duplicate classical bits in the map")
        for op in list(other.operations):
            self.add(remap(op, qubits, clbits))
        return self

    def copy(self, name: str | None = None) -> "Circuit":
        new = self.empty_like(name or self.name)
        new.operations = list(self.operations)
        return new

    def empty_like(self, name: str | None = None) -> "Circuit":
        """Same registers, no operations."""
        new = Circuit(name=name or self.name)
        new.num_qubits, new.num_clbits = self.num_qubits, self.num_clbits
        new.registers = dict(self.registers)
        new.metadata = dict(self.metadata)
        return new

    def inverse(self) -> "Circuit":
        """Reverse the order and invert each gate. Fails on measurement or control flow."""
        new = self.empty_like(f"{self.name}_dg")
        for op in reversed(self.operations):
            if isinstance(op, GateOp) and op.condition is None:
                new.operations.append(op.inverse())
            elif isinstance(op, Barrier):
                new.operations.append(op)
            else:
                raise CircuitError(f"'{op.name}' with classical dependence has no inverse")
        return new

    def repeat(self, times: int) -> "Circuit":
        new = self.empty_like(f"{self.name}^{times}")
        new.operations = list(self.operations) * times
        return new

    def controlled(self, num_controls: int = 1) -> "Circuit":
        """Add controls to every gate. The new control qubits come after the existing ones."""
        new = Circuit(self.num_qubits + num_controls, name=f"c{self.name}")
        controls = tuple(range(self.num_qubits, self.num_qubits + num_controls))
        for op in self.operations:
            if isinstance(op, Barrier):
                new.add(op)
            elif isinstance(op, GateOp) and op.condition is None:
                new.add(GateOp(op.gate, op.targets, op.controls + controls))
            else:
                raise CircuitError(f"cannot add quantum controls to '{op.name}'")
        return new

    # --- analysis -----------------------------------------------------------

    @property
    def is_unitary(self) -> bool:
        return all(isinstance(op, Barrier) or (isinstance(op, GateOp) and op.condition is None)
                   for op in self.operations)

    @property
    def has_measurements(self) -> bool:
        return any(op.clbits_written for op in self.operations)

    def terminal_measurements(self) -> dict[int, int] | None:
        """``{clbit: qubit}`` if every measurement is final and unconditional, else ``None``.

        Such circuits can be simulated once and sampled many times.
        """
        mapping: dict[int, int] = {}
        measured: set[int] = set()
        for op in self.operations:
            if isinstance(op, Barrier):
                continue
            if isinstance(op, Measure) and op.condition is None:
                if op.qubit in measured or op.clbit in mapping:
                    return None
                measured.add(op.qubit)
                mapping[op.clbit] = op.qubit
            elif isinstance(op, GateOp) and op.condition is None:
                if measured & set(op.qubits):
                    return None
            else:
                return None
        return mapping

    def count_ops(self) -> dict[str, int]:
        """Number of operations by name, including the bodies of control flow."""
        counts: Counter = Counter()

        def visit(ops):
            for op in ops:
                counts[op.name] += 1
                for body in ("then_body", "else_body", "body"):
                    visit(getattr(op, body, ()))

        visit(self.operations)
        return dict(counts)

    @property
    def num_gates(self) -> int:
        """Number of unitary gates, not counting barriers and measurements."""
        skip = {"measure", "reset", "barrier", "if", "while"}
        return sum(v for k, v in self.count_ops().items() if k not in skip)

    def num_multi_qubit_gates(self) -> int:
        return sum(1 for op in self.operations if isinstance(op, GateOp) and len(op.qubits) > 1)

    def depth(self) -> int:
        """Longest chain of dependent operations. Barriers align qubits but add no depth."""
        return _depth(self.operations, self.num_qubits, self.num_clbits)

    def used_qubits(self) -> set[int]:
        return {q for op in self.operations for q in op.qubits if not isinstance(op, Barrier)}

    def __len__(self):
        return len(self.operations)

    def __iter__(self):
        return iter(self.operations)

    def __eq__(self, other):
        return (isinstance(other, Circuit) and self.num_qubits == other.num_qubits
                and self.num_clbits == other.num_clbits and self.operations == other.operations)

    __hash__ = None

    def __repr__(self):
        return (f"Circuit('{self.name}', {self.num_qubits} qubits, {self.num_clbits} bits, "
                f"{len(self.operations)} operations, depth {self.depth()})")

    # --- conveniences -------------------------------------------------------

    def draw(self) -> str:
        """Plain-text diagram."""
        from ..visualization.text import draw

        return draw(self)

    def to_json(self, **kwargs) -> str:
        from .serialize import dumps

        return dumps(self, **kwargs)

    @staticmethod
    def from_json(text: str) -> "Circuit":
        from .serialize import loads

        return loads(text)


def _depth(operations, num_qubits, num_clbits) -> int:
    q_level = [0] * num_qubits
    c_level = [0] * num_clbits
    for op in operations:
        bits = set(op.clbits_read) | set(op.clbits_written)
        level = max([q_level[q] for q in op.qubits] + [c_level[b] for b in bits] + [0])
        if isinstance(op, IfElse):
            level += max(_depth(op.then_body, num_qubits, num_clbits),
                         _depth(op.else_body, num_qubits, num_clbits), 1)
        elif isinstance(op, WhileLoop):
            level += max(_depth(op.body, num_qubits, num_clbits), 1)
        elif not isinstance(op, Barrier):
            level += 1
        for q in op.qubits:
            q_level[q] = level
        for b in bits:
            c_level[b] = level
    return max(q_level + c_level + [0])
