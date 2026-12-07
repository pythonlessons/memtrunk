"""JS-compatible ISO 8601 timestamps (``YYYY-MM-DDTHH:MM:SS.mmmZ``), byte-identical to the host's."""

from __future__ import annotations

import time


def now_iso() -> str:
    ts = time.time()
    ms = int(ts * 1000) % 1000
    return time.strftime("%Y-%m-%dT%H:%M:%S.", time.gmtime(ts)) + f"{ms:03d}Z"


def iso_after_seconds(seconds: float) -> str:
    ts = time.time() + seconds
    ms = int(ts * 1000) % 1000
    return time.strftime("%Y-%m-%dT%H:%M:%S.", time.gmtime(ts)) + f"{ms:03d}Z"
