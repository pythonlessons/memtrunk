"""Memory-owned admin knob store: the ``memory_setting`` rows and their in-process cache.

Same cache discipline the host's server settings use: a warm sync read (``knob_snapshot``) that
never does I/O, async writes that persist only registered keys then publish an invalidation, and
a cold-cache read that reports the code defaults with the gate keys closed. The invalidation
rides the host's cache-invalidation channel under its own domain, so a write here never
re-warms the host's settings cache and the reverse.

An unreadable table keeps whatever the cache last held (cold defaults with the gates closed when
nothing was ever loaded), so a settings outage or a not-yet-migrated schema never breaks a tick.
"""

from __future__ import annotations

import asyncio
from typing import Any

from .platform.invalidation import publish_invalidation, register_handler
from .platform.engine import get_memory_sessionmaker
from . import settings as _settings
from . import extensions, settings_store
from .knob_defaults import (  # noqa: F401 - other code reads knob_store.MEMORY_KNOB_DEFAULTS
    MEMORY_ENV_SEEDED,
    MEMORY_KNOB_DEFAULTS,
    all_knob_defaults,
)
from .platform.logs import logger

INVALIDATION_DOMAIN = "memory_settings"

_COLD_GATES_CLOSED: dict[str, bool] = {
    "memoryInjectionEnabled": False,
    "memoryEnrichmentEnabled": False,
    "memoryConsolidationEnabled": False,
    "memoryProjectSharingEnabled": False,
    "memoryAgentReportedEnabled": False,
    "memoryDedupSweepEnabled": False,
    "memoryLedgerEnabled": False,
    "memoryChunkingEnabled": False,
    "memorySynthesisEnabled": False,
    "memoryDigestPitfallEnabled": False,
    "memoryAdminAccess": False,
    "memoryRecallRawTurnsEnabled": False,
    "memoryAgentReportedRecallEnabled": False,
}

_cache: dict[str, Any] | None = None
_normalized_cache: dict[str, Any] | None = None
_write_lock = asyncio.Lock()


def _default_knobs() -> dict[str, Any]:
    defaults = all_knob_defaults()
    settings = _settings.get_memory_settings()
    defaults.update({key: getattr(settings, attr) for key, attr in MEMORY_ENV_SEEDED.items()})
    return defaults


def _cold_knobs() -> dict[str, Any]:
    """Defaults with the gate keys closed: a stored admin OFF is unknown, so no gate may open."""
    return {**_default_knobs(), **_COLD_GATES_CLOSED}


def _normalize(data: dict[str, Any]) -> dict[str, Any]:
    defaults = _default_knobs()
    return {key: data.get(key, defaults[key]) for key in all_knob_defaults()}


async def ensure_loaded() -> None:
    """Register the cross-worker re-warm and load the cache once. Idempotent."""
    register_handler(INVALIDATION_DOMAIN, reload)
    if _cache is None:
        await reload()


def knobs_loaded() -> bool:
    """Whether the cache holds a real read; a cold cache serves defaults, not the admin's values."""
    return _cache is not None


async def reload() -> None:
    """Re-read every row into the cache and drop the normalise memo.

    The cache is reassigned in one statement (never left None once loaded), so a concurrent
    ``knob_snapshot`` never falls back to defaults mid-re-warm.
    """
    global _cache, _normalized_cache
    async with _write_lock:
        try:
            async with get_memory_sessionmaker()() as session:
                snapshot = await settings_store.get_all(session)
        except Exception as exc:  # noqa: BLE001 — a settings outage must not break boot or a tick
            logger.warn(f"memory knob load failed, keeping the previous snapshot: {exc}")
            return
        _cache = snapshot
        _normalized_cache = None
    logger.info(f"memory knobs loaded: {len(snapshot)} stored keys")


def knob_snapshot() -> dict[str, Any]:
    """Normalised memory knobs from the in-memory cache — one shallow copy, no I/O.

    A cold cache, or a failed normalise, returns the code defaults with the gate keys closed.
    That path is never memoised, so it keeps reflecting live env values. A warm read of an empty
    table still returns the plain code defaults. The warm result is memoised and copied per call
    so a caller may reassign top-level keys without corrupting the memo.
    """
    global _normalized_cache
    if _cache is None:
        return _cold_knobs()
    if _normalized_cache is not None:
        return dict(_normalized_cache)
    try:
        _normalized_cache = _normalize(_cache)
    except Exception as exc:  # noqa: BLE001 — serve the gates closed rather than fail a read
        logger.warn(f"Failed to normalise memory knobs: {exc}")
        return _cold_knobs()
    return dict(_normalized_cache)


async def set_knobs(patch: dict[str, Any] | None = None) -> dict[str, Any]:
    """Persist the registered keys in ``patch`` and return the normalised knobs."""
    global _cache, _normalized_cache
    await ensure_loaded()
    async with _write_lock:
        known = all_knob_defaults()
        updates = {key: value for key, value in (patch or {}).items() if key in known}
        if not updates:
            return knob_snapshot()
        derived = extensions.derived_knob_writes(updates)
        async with get_memory_sessionmaker()() as session:
            async with session.begin():
                await settings_store.upsert_all(session, updates)
                await settings_store.upsert_all(session, derived)
                next_cache = await settings_store.get_all(session)
        _cache = next_cache
        _normalized_cache = None
    await publish_invalidation(INVALIDATION_DOMAIN)
    return _normalize(next_cache)


def reset_for_testing() -> None:
    global _cache, _normalized_cache, _write_lock
    _cache = None
    _normalized_cache = None
    _write_lock = asyncio.Lock()
