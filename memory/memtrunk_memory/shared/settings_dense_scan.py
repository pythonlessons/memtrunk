"""Env-level settings of the dense (vector) search plans.

``MemorySettings`` inherits these fields, so each env name is the field name in uppercase. A value
that the admin settings store holds wins over the env value.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import Field
from pydantic_settings import BaseSettings

DENSE_EXACT_MAX_ROWS_LIMIT: Final = 100_000


class DenseScanSettings(BaseSettings):
    # HNSW applies the userId filter AFTER the index scan, so pgvector's default ef_search of 40
    # leaves a user a fraction of a percent of a large table with an almost empty candidate pool.
    # ef_search fills the pool of the user with the most rows. iterative_scan is what fills the
    # pool of a user with fewer rows: it keeps scanning until the LIMIT is met (pgvector >= 0.8.0).
    # Both are applied per query with SET LOCAL (memory/repositories/session_memory.py), never at
    # the connection level — PgBouncer transaction pooling un-pins the backend between
    # transactions, so a session GUC is not the one the next query runs on. The mode is validated
    # here (a bad value fails fast at boot) AND re-checked against the
    # HNSW_ITERATIVE_SCAN_MODES whitelist in memory/repositories/session_memory.py.
    # 1..1000 is pgvector's own accepted range for hnsw.ef_search: an out-of-range
    # value is rejected by Postgres inside the savepoint on EVERY recall, leaving the
    # scan silently untuned behind one warn per recall — so it fails fast at boot.
    memory_hnsw_ef_search: Annotated[int, Field(ge=1, le=1000)] = 100
    # `relaxed_order` rather than `strict_order` because the dense leg's output is
    # re-ranked downstream anyway (RRF fusion + cross-encoder), so exact distance
    # ordering inside the scan buys nothing. `off` (pgvector's own default) disables
    # the second GUC entirely — ef_search still applies — and is the kill switch;
    # it is also what a pgvector < 0.8.0 server gets regardless, since the GUC does
    # not exist there (capability-probed, never assumed).
    memory_hnsw_iterative_scan: Literal["off", "relaxed_order", "strict_order"] = "relaxed_order"
    # A search whose scope holds at most this many rows reads those rows and sorts them. A larger
    # scope uses the vector index. 0 always uses the vector index.
    memory_dense_exact_max_rows: Annotated[int, Field(ge=0, le=DENSE_EXACT_MAX_ROWS_LIMIT)] = 8000
