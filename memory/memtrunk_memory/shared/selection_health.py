"""The ``selection`` block of ``GET /healthz``: which provider holds the selection seat.

``/healthz`` is open and operators probe it every few seconds, so the block stays cheap and holds
nothing but fixed words, the first 12 hex characters of a registered artifact hash, and the
sanitised flat mapping that an extension provider reports. It reads no artifact bytes, loads no
model and imports no ``numpy``. It reads the registry, the size of the artifact file and the
stamp, and it writes nothing. The block does not prove that the artifact loads.

``source`` is ``extension`` when an extension holds the seat. Else it is ``local`` when the
setting is ``on`` and the artifact is ready. Else it is ``none``.

The module imports from ``shared`` only.

The extension ``status()`` runs on a pool of its own with one thread. A call that has not finished
blocks the next call: the block then has no report until it does. A hung ``status()`` therefore
holds one thread and never starves the default executor. CPython joins that thread at exit, so a
call that never returns also holds the process at exit.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Final

from . import extensions
from .platform.logs import logger
from .runtime_config import get_settings
from .selection import SelectionProvider
from .selection_artifact import artifact_directory, peek_artifact

STATUS_TIMEOUT_S: Final = 0.2
MAX_STATUS_KEYS: Final = 8
MAX_STATUS_TEXT: Final = 64
HASH_PREFIX_CHARS: Final = 12
_STATUS_KEY = re.compile(r"[a-z][A-Za-z0-9]{0,31}")

_STATUS_THREAD_PREFIX: Final = "memtrunk-health-status"

StatusReport = dict[str, bool | int | str | None]

_noted: set[str] = set()
_status_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_STATUS_THREAD_PREFIX)
_inflight: Future[StatusReport] | None = None


def reset_for_testing() -> None:
    global _status_pool, _inflight
    _status_pool.shutdown(wait=True)
    _status_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_STATUS_THREAD_PREFIX)
    _inflight = None
    _noted.clear()


def _safe_value(value: Any) -> bool:
    kind = type(value)
    return kind in (bool, int, type(None)) or (kind is str and len(value) <= MAX_STATUS_TEXT)


def sanitize_status(raw: Any) -> StatusReport:
    """The part of ``raw`` that may leave the process: at most ``MAX_STATUS_KEYS`` entries with a
    short plain key and a ``bool``, ``int``, ``None`` or short ``str`` value. Anything else drops."""
    if not isinstance(raw, Mapping):
        return {}
    clean: StatusReport = {}
    for key, value in raw.items():
        if len(clean) == MAX_STATUS_KEYS:
            break
        if type(key) is str and _STATUS_KEY.fullmatch(key) and _safe_value(value):
            clean[key] = value
    return clean


def _status_report(status: Callable[[], Any]) -> StatusReport:
    return sanitize_status(status())


async def _extension_status(provider: SelectionProvider) -> StatusReport:
    """The sanitised ``status()`` of the provider. Empty when it has none, raises or runs late.

    The call and the filter both run on the pool of this module, inside the time limit. A call
    that is still running blocks a new one. The log line names the exception type only, because
    the message may hold data that must not leave."""
    global _inflight
    try:
        status = getattr(provider, "status", None)
        if not callable(status) or (_inflight is not None and not _inflight.done()):
            return {}
        _inflight = _status_pool.submit(_status_report, status)
        return await asyncio.wait_for(asyncio.wrap_future(_inflight), STATUS_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 — third-party code must never fail the probe
        name = type(exc).__name__
        if name not in _noted:
            _noted.add(name)
            logger.warn(f"[memory] the selection provider status was left out: {name}")
        return {}


async def selection_block() -> dict[str, Any]:
    settings = get_settings()
    directory = artifact_directory(settings.memory_local_embedder_cache_dir)
    peek = None if directory is None else peek_artifact(directory)
    ready = peek is not None and peek[1]
    block: dict[str, Any] = {
        "source": "local" if settings.memory_local_selection == "on" and ready else "none",
        "mode": settings.memory_local_selection,
        "artifact": None
        if peek is None
        else {"sha256": peek[0][:HASH_PREFIX_CHARS], "ready": peek[1]},
    }
    if (provider := extensions.get_selection()) is not None:
        block["source"] = "extension"
        if status := await _extension_status(provider):
            block["extension"] = status
    return block
