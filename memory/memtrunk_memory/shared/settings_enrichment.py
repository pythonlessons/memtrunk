"""Env-level settings of the enrichment tick.

``MemorySettings`` inherits these fields, so each env name is the field name in uppercase.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings


class EnrichmentTickSettings(BaseSettings):
    # Duty-cycle throttle: pause this long between per-row embeds inside a batch
    # so the enrichment worker can't monopolize a small host's only core while a
    # backlog drains. 0 = off (right for >=2 vCPU); 150 is the recommended start
    # for a 1-vCPU deploy (caps enrichment at ~6-7 rows/s and leaves the proxy
    # responsive).
    memory_enrichment_throttle_ms: int = 0
    # Minutes between full searches of the capture inbox, at most 1440. Between them the worker
    # starts above the turn id up to which nothing is left. 0 searches the whole inbox each tick.
    memory_enrichment_rescan_minutes: Annotated[int, Field(ge=0)] = 0
