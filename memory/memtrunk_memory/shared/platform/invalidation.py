"""Memory's cross-worker cache coherence via Postgres LISTEN/NOTIFY.

Memory holds process-local warm caches (its knob store, the pushed gateway policy) and one worker
nudge (new capture turns wake the enrichment loop). With one process (``role=all``) a mutation
updates that process's own cache and there is nothing else to keep coherent; once several
processes run against one memory database, a mutation in one leaves the others stale. This module
closes that gap on memory's OWN channel, so the gateway's invalidations and memory's never share a
transport or a database:

* **publish** — ``publish_invalidation(domain, key=None)`` fires ``SELECT pg_notify(<channel>,
  <json>)`` on the memory pool, right after the write commits.
* **listener** — one long-lived connection on memory's DIRECT engine (``add_listener`` stays
  pinned to a single backend, which PgBouncer transaction pooling would un-pin) dispatches each
  NOTIFY to the domain's registered re-warm coroutine; on any connection drop it reconnects and
  re-warms EVERY domain, converting a missed fire-and-forget NOTIFY into fail-open convergence.

**Gating:** inert unless the engine is Postgres AND this is the standalone service or
``memtrunk_process_role != "all"``.
**Fail-open everywhere:** a publish failure never breaks the mutation; a listener error never
crashes — it reconnects and re-warms. **No secret in a payload:** callers pass ``domain`` plus at
most a non-secret id; the re-warm is full-domain regardless, so ``key`` is advisory only.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy import text

from .. import settings as _settings
from ..process import is_standalone_service
from .engine import get_direct_engine, get_memory_engine
from .logs import logger

# Single channel + tiny JSON payload {"domain", "key"?}: one LISTEN, one dispatch table, and a
# payload well under Postgres' 8000-byte NOTIFY limit.
CHANNEL = "memory_cache_invalidate"

# The one domain here that is a worker NUDGE rather than a cache re-warm: published after each
# capture-inbox push COMMITS, and the process running the enrichment worker subscribes to it to
# run its next tick early instead of waiting out the poll interval. Named after the data whose
# arrival it announces (the capture feed, historically ``session_content``).
SESSION_CONTENT_DOMAIN = "session_content"

# Delay before the listener reconnects after a dropped/failed connection.
_RECONNECT_DELAY_S = 2.0
# Health-ping cadence: a periodic ``SELECT 1`` detects a silently dropped backend so the loop
# reconnects instead of holding a dead connection (asyncpg dispatches NOTIFYs on its own reader).
_PING_INTERVAL_S = 30.0

# domain -> opaque re-warm coroutine factory. Awaitable[Any]: a re-warm may return its reloaded
# cache or None; the dispatcher ignores the value.
_RewarmT = Callable[[], Awaitable[Any]]
_handlers: dict[str, _RewarmT] = {}

_listener_task: asyncio.Task[None] | None = None
_stop_event: asyncio.Event | None = None


def register_handler(domain: str, rewarm: _RewarmT) -> None:
    """Register (or replace) the re-warm coroutine for ``domain``. Idempotent — a module calls
    this from its ``ensure_loaded`` so the handler is present before the listener subscribes."""
    _handlers[domain] = rewarm


async def publish_invalidation(domain: str, key: str | None = None) -> None:
    """Fire a cross-worker invalidation NOTIFY for ``domain`` (fail-open).

    Called right after a write commits. No-op — with no DB round-trip — unless the memory engine
    is Postgres AND this is the standalone service or ``memtrunk_process_role != "all"``, so
    ``all`` / SQLite stay byte-for-byte unchanged. ``key`` is an OPTIONAL non-secret id (never a
    key/token); the receiver re-warms the whole domain regardless.
    """
    if (
        _settings.get_memory_settings().memtrunk_process_role == "all"
        and not is_standalone_service()
    ):
        return
    engine = get_memory_engine()
    if engine.dialect.name != "postgresql":
        return
    payload = json.dumps({"domain": domain, "key": key})
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text("SELECT pg_notify(:ch, :payload)"), {"ch": CHANNEL, "payload": payload}
            )
    except Exception as exc:
        # A missed NOTIFY is recovered by the listener's reconnect re-warm; never break the write.
        logger.warn(
            f"Cache-invalidation publish failed for domain {domain!r}: {exc}", exc_info=True
        )


async def _dispatch_notify(payload: str) -> None:
    """Route one NOTIFY payload to its domain's re-warm handler (fail-open). Split out from the
    asyncpg callback so it is directly unit-testable without a live connection."""
    try:
        data = json.loads(payload)
    except (ValueError, TypeError):
        logger.warn(f"Cache-invalidation: unparseable NOTIFY payload {payload!r}")
        return
    domain = data.get("domain") if isinstance(data, dict) else None
    handler = _handlers.get(domain) if isinstance(domain, str) else None
    if handler is None:
        logger.warn(f"Cache-invalidation: no handler registered for domain {domain!r}")
        return
    try:
        await handler()
    except Exception as exc:
        logger.warn(
            f"Cache-invalidation re-warm failed for domain {domain!r}: {exc}", exc_info=True
        )


async def _on_notify(_conn: Any, _pid: int, _channel: str, payload: str) -> None:
    """asyncpg LISTEN callback — signature is (connection, pid, channel, payload)."""
    await _dispatch_notify(payload)


async def _rewarm_all() -> None:
    """Re-warm every registered domain (fail-open per handler). Run after each (re)subscribe so a
    NOTIFY missed while disconnected still converges the caches to current DB state."""
    for domain, handler in list(_handlers.items()):
        try:
            await handler()
        except Exception as exc:
            logger.warn(
                f"Cache-invalidation re-warm-all failed for domain {domain!r}: {exc}", exc_info=True
            )


async def _listen_once(stop_event: asyncio.Event) -> None:
    """Hold one DIRECT-engine connection subscribed to CHANNEL until stop or connection drop.

    ``add_listener`` is issued BEFORE the ``_rewarm_all`` so any NOTIFY arriving in the gap is
    handled (at-least-once), never missed. A periodic ``SELECT 1`` surfaces a silently dropped
    backend.
    """
    engine = get_direct_engine()
    async with engine.connect() as conn:
        raw = await conn.get_raw_connection()
        # .driver_connection is the underlying asyncpg.Connection (typed Any | None by
        # SQLAlchemy); it is never None on an open asyncpg connection.
        asyncpg_conn: Any = raw.driver_connection
        await asyncpg_conn.add_listener(CHANNEL, _on_notify)
        logger.info(f"Cache-invalidation listener subscribed to {CHANNEL!r}")
        try:
            await _rewarm_all()
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=_PING_INTERVAL_S)
                except TimeoutError:
                    await asyncpg_conn.execute("SELECT 1")  # raises if the backend is gone
        finally:
            try:
                await asyncpg_conn.remove_listener(CHANNEL, _on_notify)
            except Exception:
                pass  # connection may already be dead — nothing left to unlisten


async def _listen_forever(stop_event: asyncio.Event) -> None:
    """Reconnect-forever supervisor for the listener. Never raises (except on cancellation) — a
    connection error logs, waits, reconnects, and the fresh ``_listen_once`` re-warms all domains."""
    while not stop_event.is_set():
        try:
            await _listen_once(stop_event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warn(
                f"Cache-invalidation listener connection lost; reconnecting: {exc}", exc_info=True
            )
        if stop_event.is_set():
            break
        try:
            await asyncio.sleep(_RECONNECT_DELAY_S)
        except asyncio.CancelledError:
            raise


def start_listener() -> None:
    """Start the background LISTEN/NOTIFY listener task (idempotent).

    Gated: no-op unless the DIRECT engine is Postgres AND this is the standalone service or
    ``memtrunk_process_role != "all"``, so ``all`` / SQLite never run the mechanism.
    """
    global _listener_task, _stop_event
    if _listener_task is not None:
        return
    if (
        _settings.get_memory_settings().memtrunk_process_role == "all"
        and not is_standalone_service()
    ):
        return
    if get_direct_engine().dialect.name != "postgresql":
        return
    _stop_event = asyncio.Event()
    _listener_task = asyncio.create_task(_listen_forever(_stop_event))
    logger.info("Cache-invalidation listener started")


async def stop_listener() -> None:
    """Signal and cancel the listener task; await its teardown. Safe to call when not started."""
    global _listener_task, _stop_event
    if _stop_event is not None:
        _stop_event.set()
    task = _listener_task
    if task is not None:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    _listener_task = None
    _stop_event = None


def _reset_for_testing() -> None:
    """Clear the handler registry and listener state (tests only)."""
    global _listener_task, _stop_event
    _handlers.clear()
    _listener_task = None
    _stop_event = None
