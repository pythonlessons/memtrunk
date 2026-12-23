"""Pure agent-reported-memory primitives: importance-path globs and agent-type display.

Nothing here does I/O, and it lives in
``shared`` (layer 0: zero intra-package imports) so it is unit-testable in isolation.

``sanitize_agent_type`` exists because a subagent type is attribution the caller asserts about
itself, never a provenance signal: it is display-only, and a value that does not look like a
short identifier is dropped rather than rendered.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
from functools import cache
from pathlib import PurePosixPath
from typing import Any, Final

from .runtime_config import bool_setting, get_settings

AGENT_TYPE_MAX_LEN: Final = 40

_AGENT_TYPE_RE: Final = re.compile(rf"^[A-Za-z0-9._:-]{{1,{AGENT_TYPE_MAX_LEN}}}$")


def _full_glob_match(path: str, glob: str) -> bool:
    """Match path segments fully; ``**`` consumes zero or more whole segments."""
    path_parts, glob_parts = PurePosixPath(path).parts, PurePosixPath(glob).parts

    @cache
    def matches(path_index: int, glob_index: int) -> bool:
        if glob_index == len(glob_parts):
            return path_index == len(path_parts)
        segment = glob_parts[glob_index]
        if segment == "**":
            if glob_index == len(glob_parts) - 1:
                return path_index < len(path_parts)
            return any(
                matches(index, glob_index + 1) for index in range(path_index, len(path_parts) + 1)
            )
        return (
            path_index < len(path_parts)
            and fnmatchcase(path_parts[path_index], segment)
            and matches(path_index + 1, glob_index + 1)
        )

    return matches(0, 0)


def path_matches_importance(path: str, globs: Sequence[str]) -> bool:
    """True iff *path* fully matches any case-sensitive, slash-aware importance glob."""
    return any(_full_glob_match(path, glob) for glob in globs)


def sanitize_agent_type(raw: object) -> str | None:
    """*raw*, stripped, iff it's a string matching the short-identifier shape; else None."""
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    return stripped if _AGENT_TYPE_RE.match(stripped) else None


def is_agent_row(row: Mapping[str, Any]) -> bool:
    """Whether *row* is an agent report. Either field names one."""
    return "agent_reported" in (row.get("tier"), row.get("role"))


def server_agent_memory_values() -> tuple[bool, float, float, int]:
    enabled = bool_setting(
        "memoryAgentReportedEnabled", default=get_settings().memory_agent_reported_enabled
    )
    return (enabled, 1.0, 0.0, 15)
