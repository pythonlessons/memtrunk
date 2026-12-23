"""The effective cap of the exact dense scan.

The resolver reads the admin value first and the env value of ``MemorySettings`` second.
"""

from __future__ import annotations

from .runtime_config import get_settings, optional_int_setting
from .settings_dense_scan import DENSE_EXACT_MAX_ROWS_LIMIT


def dense_exact_max_rows() -> int:
    """The largest scope that gets an exact scan. 0 always uses the vector index."""
    return optional_int_setting(
        "memoryDenseExactMaxRows",
        env_default=get_settings().memory_dense_exact_max_rows,
        lo=0,
        hi=DENSE_EXACT_MAX_ROWS_LIMIT,
    )
