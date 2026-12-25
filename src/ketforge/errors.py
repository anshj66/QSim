"""Exceptions raised by ketforge. All of them derive from :class:`KetforgeError`."""


class KetforgeError(Exception):
    """Base class for every ketforge error."""


class ValidationError(KetforgeError, ValueError):
    """An input is mathematically or structurally invalid."""


class CircuitError(ValidationError):
    """A circuit instruction refers to invalid qubits, bits or parameters."""


class ChannelError(ValidationError):
    """A noise channel is not a valid quantum channel."""


class MemoryLimitError(KetforgeError, MemoryError):
    """An allocation would exceed the configured memory limit."""


class UnsupportedError(KetforgeError):
    """A backend cannot run the requested circuit."""
