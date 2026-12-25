"""Circuit optimization. Every pass preserves the unitary up to a global phase."""

from .fusion import fuse_blocks
from .passes import (
    cancel_and_merge, commutes, merge_single_qubit_runs, optimize, remove_identities,
    simplify_conjugations,
)

__all__ = ["optimize", "fuse_blocks", "cancel_and_merge", "remove_identities",
           "merge_single_qubit_runs", "simplify_conjugations", "commutes"]
