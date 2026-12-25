"""Noise models: rules that attach channels to gates. Circuits stay noise-free."""

from __future__ import annotations

from dataclasses import dataclass

from ..circuit import GateOp
from ..errors import ChannelError
from .channels import KrausChannel, ReadoutError


@dataclass(frozen=True)
class _Rule:
    channel: KrausChannel
    names: frozenset | None  # None matches every gate
    arity: int | None  # number of qubits the gate touches, None matches any
    qubits: tuple[int, ...] | None  # exact qubits of the gate, None matches any


class NoiseModel:
    """Ordered rules. Every matching rule is applied, right after its gate.

    Gate names are the circuit's names with one ``c`` per control: ``h``, ``cx``,
    ``ccx``. A single-qubit channel on a multi-qubit gate acts on each of its qubits
    independently. A wider channel must match the gate's qubit count.
    """

    def __init__(self, name: str = "noise"):
        self.name = name
        self._rules: list[_Rule] = []
        self._readout: dict[int | None, ReadoutError] = {}

    def add_channel(self, channel: KrausChannel, gates=None, *, arity: int | None = None,
                    qubits=None) -> "NoiseModel":
        """Attach ``channel`` to matching gates.

        gates : a name, several names, or ``None`` for all gates.
        arity : only gates touching this many qubits.
        qubits : only gates on exactly these qubits, in this order (controls first).
        """
        if not isinstance(channel, KrausChannel):
            raise ChannelError("expected a KrausChannel; use add_readout_error for readout")
        names = None
        if gates is not None:
            names = frozenset([gates] if isinstance(gates, str) else gates)
        if qubits is not None:
            qubits = (qubits,) if isinstance(qubits, int) else tuple(qubits)
        self._rules.append(_Rule(channel, names, arity, qubits))
        return self

    def add_readout_error(self, error: ReadoutError, qubits=None) -> "NoiseModel":
        """Set the readout error of the listed qubits, or of all qubits."""
        if not isinstance(error, ReadoutError):
            raise ChannelError("expected a ReadoutError")
        for q in [None] if qubits is None else ([qubits] if isinstance(qubits, int) else qubits):
            self._readout[q] = error
        return self

    @classmethod
    def uniform(cls, one_qubit: KrausChannel | None = None, two_qubit: KrausChannel | None = None,
                readout: ReadoutError | None = None) -> "NoiseModel":
        """The common case: one channel for 1-qubit gates and one for 2-qubit gates."""
        model = cls("uniform")
        if one_qubit is not None:
            model.add_channel(one_qubit, arity=1)
        if two_qubit is not None:
            model.add_channel(two_qubit, arity=2)
        if readout is not None:
            model.add_readout_error(readout)
        return model

    def channels_for(self, op: GateOp) -> list[tuple[KrausChannel, tuple[int, ...]]]:
        """Channels to apply after ``op``, each with the qubits it acts on."""
        out = []
        for rule in self._rules:
            if rule.names is not None and op.name not in rule.names:
                continue
            if rule.arity is not None and len(op.qubits) != rule.arity:
                continue
            if rule.qubits is not None and op.qubits != rule.qubits:
                continue
            if rule.channel.is_identity:
                continue
            width = rule.channel.num_qubits
            if width == 1:
                out.extend((rule.channel, (q,)) for q in op.qubits)
            elif width == len(op.qubits):
                out.append((rule.channel, op.qubits))
            else:
                raise ChannelError(
                    f"a {width}-qubit channel cannot follow '{op.name}' on {len(op.qubits)} qubits"
                )
        return out

    def readout_for(self, qubit: int) -> ReadoutError | None:
        error = self._readout.get(qubit, self._readout.get(None))
        return None if error is None or error.is_trivial else error

    @property
    def has_readout_error(self) -> bool:
        return any(not e.is_trivial for e in self._readout.values())

    @property
    def is_trivial(self) -> bool:
        return not self.has_readout_error and all(r.channel.is_identity for r in self._rules)

    def __repr__(self):
        return f"NoiseModel('{self.name}', {len(self._rules)} channel rule(s), {len(self._readout)} readout rule(s))"
