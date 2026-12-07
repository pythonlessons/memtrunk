"""Bounded owner-only JSON assembly and process-local admission."""

import asyncio
import json
import math
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Iterator

from .shared.platform.engine import get_untimed_memory_sessionmaker
from .repositories import export as repository
from .shared.text_scrub import scrub_secrets_text

class OwnerExportError(Exception):
    def __init__(self, status_code: int, detail: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.headers = headers


MAX_ROWS = 5000
MAX_BYTES = 10 * 1024 * 1024
MAX_SECONDS = 10
MAX_OWNERS = 4096
EXCLUDED_DOMAINS = (
    "embeddings",
    "chunks",
    "lineage",
    "graph",
    "session-content",
    "request-logs",
    "injection-events",
    "usefulness-datasets",
    "operational-ledgers",
    "configuration",
    "credentials",
)


@dataclass
class OwnerAdmission:
    attempts: deque[float] = field(default_factory=deque)
    in_flight: bool = False


_owners: dict[str, OwnerAdmission] = {}


@contextmanager
def admit_export(owner: str) -> Iterator[None]:
    now = time.monotonic()
    for key, active in list(_owners.items()):
        while active.attempts and active.attempts[0] <= now - 3600:
            active.attempts.popleft()
        if not active.in_flight and not active.attempts:
            del _owners[key]
    state = _owners.get(owner)
    retry = 0.0
    if state:
        if state.in_flight:
            retry = 60
        if state.attempts:
            retry = max(retry, 60 - (now - state.attempts[-1]))
        if len(state.attempts) >= 10:
            retry = max(retry, 3600 - (now - state.attempts[0]))
    elif len(_owners) >= MAX_OWNERS:
        retry = 60
    if retry > 0:
        raise OwnerExportError(
            429, "Memory export rate limit reached", headers={"Retry-After": str(math.ceil(retry))}
        )
    if state is None:
        state = _owners[owner] = OwnerAdmission()
    state.attempts.append(now)
    state.in_flight = True
    try:
        yield
    finally:
        state.in_flight = False


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
        return scrub_secrets_text(value)
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    if isinstance(value, dict):
        return {scrub_secrets_text(key): _scrub(item) for key, item in value.items()}
    return value


def _encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(
        "utf-8"
    )


async def build_export(owner: str) -> tuple[bytes, int, datetime]:
    exported_at = datetime.now(UTC)
    envelope = {
        "formatVersion": 1,
        "exportedAt": exported_at.isoformat(timespec="microseconds"),
        "scope": "owned-session-memory",
        "complete": True,
        "excludedDomains": EXCLUDED_DOMAINS,
    }
    body = bytearray(_encode(envelope)[:-1] + b',"memories":[')
    row_count, cursor = 0, 0
    started = time.monotonic()
    try:
        async with asyncio.timeout(MAX_SECONDS):
            async with get_untimed_memory_sessionmaker()() as db:
                count, high_water = await repository.owned_extent(db, owner)
                if count > MAX_ROWS:
                    raise OwnerExportError(413, "Memory export exceeds download bounds")
                while True:
                    rows, oversized = await repository.owned_page(
                        db,
                        owner,
                        after=cursor,
                        high_water=high_water,
                        remaining=MAX_BYTES - len(body),
                    )
                    if oversized:
                        raise OwnerExportError(413, "Memory export exceeds download bounds")
                    if not rows:
                        break
                    for row in rows:
                        cursor = row["id"]
                        encoded = _encode(_scrub(row))
                        if row_count:
                            body.extend(b",")
                        body.extend(encoded)
                        row_count += 1
                        if len(body) > MAX_BYTES or row_count > MAX_ROWS:
                            raise OwnerExportError(413, "Memory export exceeds download bounds")
                        if time.monotonic() - started >= MAX_SECONDS:
                            raise TimeoutError
            body.extend(b'],"rowCount":' + str(row_count).encode("ascii") + b"}")
            if len(body) > MAX_BYTES:
                raise OwnerExportError(413, "Memory export exceeds download bounds")
    except TimeoutError:
        raise OwnerExportError(504, "Memory export timed out") from None
    return bytes(body), row_count, exported_at
