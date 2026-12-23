"""Env-level settings for the access fields ``accessCount`` and ``lastAccessedAt``.

``MemorySettings`` inherits these fields, so each env name is the field name in uppercase. A value
that the admin settings store holds wins over the env value.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings


class AccessSettings(BaseSettings):
    # --- memory: access-reinforcement ---
    # Scoring weight of the access-based retrieval-strength bonus in the
    # time-aware stage (agentmemory's sigma term). 0.0 (default) = inert —
    # counters still record so the signal accumulates for when it's enabled.
    memory_access_weight: float = 0.0
    # Derived rows accessed within this many days are exempt from confidence
    # decay ("memories that keep getting used stop decaying"). <=0 disables.
    memory_decay_access_grace_days: int = 14
    # True writes accessCount and lastAccessedAt of a row at most once for each UTC day. It has no
    # effect while memory_access_weight is above 0 or a candidate scorer is active.
    memory_access_write_daily: bool = False
