"""Registry rows for the settings of the dense (vector) search plans.

``knob_registry`` splices them into its ``KNOBS``. Each row is tri-state.
"""

from __future__ import annotations

from .knob_spec import Knob
from .settings_dense_scan import DENSE_EXACT_MAX_ROWS_LIMIT

DENSE_SCAN_KNOBS: tuple[Knob, ...] = (
    # lo=1 / hi=1000 is pgvector's own accepted hnsw.ef_search range: Postgres rejects a value
    # outside it inside the savepoint on every recall, which leaves the scan silently untuned.
    Knob(
        key="memoryHnswEfSearch",
        settings_attr="memory_hnsw_ef_search",
        kind="int",
        lo=1,
        hi=1000,
    ),
    # A closed string set, so the bound is the Literal on MemorySettingsUpdate and the
    # HNSW_ITERATIVE_SCAN_MODES whitelist at the SET LOCAL interpolation site rather than lo/hi.
    Knob(key="memoryHnswIterativeScan", settings_attr="memory_hnsw_iterative_scan", kind="str"),
    # Optional row: a stored 0 is a real 0, which turns the exact scan off.
    Knob(
        key="memoryDenseExactMaxRows",
        settings_attr="memory_dense_exact_max_rows",
        kind="int",
        lo=0,
        hi=DENSE_EXACT_MAX_ROWS_LIMIT,
        optional=True,
    ),
)
