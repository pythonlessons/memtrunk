"""Env-level settings of the enrichment tick.

``MemorySettings`` inherits these fields, so each env name is the field name in uppercase.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings


class EnrichmentTickSettings(BaseSettings):
    # Duty-cycle throttle: pause this long between per-row embeds inside a batch
    # so the enrichment worker can't monopolize a small host's only core while a
    # backlog drains. 0 = off (right for >=2 vCPU); 150 is the recommended start
    # for a 1-vCPU deploy (caps enrichment at ~6-7 rows/s and leaves the proxy
    # responsive).
    memory_enrichment_throttle_ms: int = 0
