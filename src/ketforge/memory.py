"""Memory guards. Every large array in ketforge is checked here before it is allocated.

The default limit is half of the physical memory, capped at 8 GiB, which leaves
room for the operating system on a 16 GB laptop. Change it with
:func:`set_memory_limit`, or with the ``KETFORGE_MEMORY_LIMIT_GB`` variable.
"""

from __future__ import annotations

import os

from .errors import MemoryLimitError

GIB = 1024**3
_DEFAULT_CAP = 8 * GIB
_limit: int | None = None


def physical_memory_bytes() -> int:
    """Total physical memory, or a conservative 4 GiB if it cannot be read."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        pass
    try:  # Windows
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return int(status.ullTotalPhys)
    except Exception:
        return 4 * GIB


def get_memory_limit() -> int:
    """The largest total allocation, in bytes, that ketforge will attempt."""
    if _limit is not None:
        return _limit
    env = os.environ.get("KETFORGE_MEMORY_LIMIT_GB")
    if env:
        return int(float(env) * GIB)
    return min(physical_memory_bytes() // 2, _DEFAULT_CAP)


def set_memory_limit(limit_bytes: int | None) -> None:
    """Set the limit in bytes. ``None`` restores the default."""
    global _limit
    if limit_bytes is not None and limit_bytes <= 0:
        raise ValueError("memory limit must be positive")
    _limit = None if limit_bytes is None else int(limit_bytes)


def format_bytes(n: float) -> str:
    """Human-readable size, for example ``'4.0 GiB'``."""
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if n < 1024 or unit == "PiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError("unreachable")


def check_allocation(n_bytes: int, what: str) -> int:
    """Raise :class:`MemoryLimitError` if ``n_bytes`` exceeds the limit."""
    limit = get_memory_limit()
    if n_bytes > limit:
        raise MemoryLimitError(
            f"{what} needs {format_bytes(n_bytes)}, above the configured limit of "
            f"{format_bytes(limit)}. Use fewer qubits, complex64, or another backend, "
            f"or raise the limit with ketforge.set_memory_limit()."
        )
    return int(n_bytes)


def statevector_bytes(num_qubits: int, dtype_size: int = 16) -> int:
    return dtype_size << num_qubits


def density_matrix_bytes(num_qubits: int, dtype_size: int = 16) -> int:
    return dtype_size << (2 * num_qubits)
