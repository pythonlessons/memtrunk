"""Embedder health admin alerts.

The embedder health sampler calls ``evaluate_embedder_alert`` after it commits each probe row. A
sustained outage records one ``embedder_unhealthy`` event per throttle window. The first healthy
probe after an alerted outage records one ``embedder_recovered`` event. The gateway drains the
events from memory's outbox into the admins' notifications.

An outage is sustained after ``embedderHealthMinConsecutiveFailures`` failed probes in a row. A
probe with ``embedderState`` ``loading`` needs that many or ten, whichever is higher. A running
model load thus gets time to end, and a hung load still alerts. An alert for such a probe says that
a model load still runs.

A probe with ``embedderState`` ``disabled`` raises no alert, because that embedder is a deliberate
setup. Its status is ``unhealthy``, but the sampler counts zero failures for it. A later failed
probe thus alerts at ``embedderHealthMinConsecutiveFailures`` and not sooner.

The first load of an embedder process is different. The embedder accepts no request until that load
ends, so a probe gets no answer and no ``embedderState``. A long first load is thus an outage, and
the alert fires at ``embedderHealthMinConsecutiveFailures``. After such an alert, the first healthy
probe records the recovery event.

Each claim commits before its event is recorded, so a claim is exactly-once even when two service
processes race the same tick. When the event write fails, the claim is released and the next tick
tries again. The text carries the URL host and port and the leading error type
only. The full URL can hold credentials, and the error message can echo it.
"""

from __future__ import annotations

import re
import time
from typing import Any, Final
from urllib.parse import urlparse

from sqlalchemy.ext.asyncio import AsyncSession

from ..repositories import embedder_health
from ..repositories.events import emit_memory_event
from ..shared.knob_defaults import MEMORY_KNOB_DEFAULTS
from ..shared.knob_store import ensure_loaded, knob_snapshot, knobs_loaded
from ..shared.platform.engine import get_memory_sessionmaker

_LINK: Final = "#/system-health?tab=embedder"
_UNKNOWN_HOST: Final = "embedder"
_ERROR_TYPE: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,79}")
_LOADING_MIN_FAILURES: Final = 10


def _host(url: str) -> str:
    """The host and port of *url*, never its userinfo, path or query."""
    try:
        parsed = urlparse(url)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return _UNKNOWN_HOST
    if not host:
        return _UNKNOWN_HOST
    host = f"[{host}]" if ":" in host else host
    return f"{host}:{port}" if port else host


def _error_type(last_error: str | None) -> str | None:
    """The text before the first colon of ``ExcType: message``, only when it is a plain type name."""
    token, colon, _ = (last_error or "").partition(":")
    token = token.strip()
    return token if colon and _ERROR_TYPE.fullmatch(token) else None


def _count_knob(knobs: dict[str, Any], key: str) -> int:
    """A stored count knob read for use as a divisor or a threshold.

    The settings write rejects anything that is not an integer of at least 1. A row that skipped
    that write can hold 0, a negative number or a non-integer, so the read clamps an integer to 1
    and gives the shipped default for any other value.
    """
    value = knobs[key]
    if isinstance(value, int) and not isinstance(value, bool):
        return max(1, value)
    return MEMORY_KNOB_DEFAULTS[key]


async def evaluate_embedder_alert(
    session: AsyncSession,
    *,
    url: str,
    status: str,
    consecutive_failures: int,
    last_error: str | None,
    checked_at: str,
    embedder_state: str | None = None,
) -> None:
    """Record the alert event that the probe result of *url* calls for, if any.

    A ``disabled`` status is a deliberate configuration, not an outage, and alerts nothing. An
    ``unhealthy`` probe with *embedder_state* ``disabled`` alerts nothing either, because the caller
    passes zero *consecutive_failures* for it. The caller has committed the probe row. When the
    event write fails, the claim is released, so the next probe claims and records the event again.
    """
    await ensure_loaded()
    # A cold cache serves defaults, not what the admin chose, so no alert goes out from it.
    if not knobs_loaded():
        return
    if not (knobs := knob_snapshot())["embedderHealthAlertsEnabled"]:
        return
    host = _host(url)
    min_failures = _count_knob(knobs, "embedderHealthMinConsecutiveFailures")
    if embedder_state == "loading":
        min_failures = max(min_failures, _LOADING_MIN_FAILURES)
    if status == "unhealthy" and consecutive_failures >= min_failures:
        bucket = str(int(time.time() // (_count_knob(knobs, "embedderHealthThrottleHours") * 3600)))
        if (prior := await embedder_health.alert_state(session, url)) is None:
            return
        claimed = await embedder_health.claim_unhealthy_alert(session, url, bucket)
        await session.commit()
        if not claimed:
            return
        message = f"{host} has been {status} for {consecutive_failures} consecutive checks."
        if embedder_state == "loading":
            message += " A model load still runs."
        if error_type := _error_type(last_error):
            message += f" Last error: {error_type}."
        recorded = await emit_memory_event(
            get_memory_sessionmaker(),
            kind="embedder_unhealthy",
            severity="warning",
            audience="admins",
            title=f"Embedder unhealthy: {host}",
            message=message,
            link=_LINK,
            metadata={
                "host": host,
                "status": status,
                "consecutiveFailures": consecutive_failures,
            },
            dedupe_key=f"embedder_unhealthy:{host}:{bucket}",
        )
        if not recorded:
            await embedder_health.release_unhealthy_alert(session, url, bucket, status=prior.status)
            await session.commit()
    elif status == "ok":
        if (prior := await embedder_health.alert_state(session, url)) is None:
            return
        claimed = await embedder_health.claim_recovery(session, url)
        await session.commit()
        if not claimed:
            return
        recorded = await emit_memory_event(
            get_memory_sessionmaker(),
            kind="embedder_recovered",
            severity="info",
            audience="admins",
            title=f"Embedder recovered: {host}",
            message=f"{host} is healthy again.",
            link=_LINK,
            metadata={
                "host": host,
                "status": status,
                "consecutiveFailures": consecutive_failures,
            },
            dedupe_key=f"embedder_recovered:{host}:{checked_at}",
        )
        if not recorded:
            await embedder_health.release_recovery(
                session, url, recoveries=prior.recoveries, last_recovery_at=prior.last_recovery_at
            )
            await session.commit()
