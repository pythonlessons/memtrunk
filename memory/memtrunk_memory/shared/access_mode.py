"""The resolvers that decide how the access fields of a memory row are used and written.

The recall writes the fields, and the decay and the retention sweep read them. These packages may
not import each other, so the write mode lives here.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from .runtime_config import bool_setting, get_settings, optional_float_setting


def effective_access_weight() -> float:
    """Effective access-reinforcement weight blended into the final score; 0.0 = off.

    ``optional_float_setting``: 0.0 turns the whole term off (the ``if access_weight > 0.0``
    guard in time_aware.py never adds anything), and ``float_setting``'s
    ``admin or env_default`` would read a stored 0.0 back as "unset". ``lo=0.0`` for the
    same reason; ``hi=1.0`` because ``_access_strength()`` (time_aware.py) is itself
    bounded [0, 1], so this weight can never usefully exceed 1.0.
    """
    return optional_float_setting(
        "memoryAccessWeight", env_default=get_settings().memory_access_weight, lo=0.0, hi=1.0
    )


def effective_candidate_scorer_provider() -> str:
    return get_settings().memory_candidate_scorer_provider


def access_write_daily_enabled() -> bool:
    """The stored or env value of the setting. ``daily_access_write_in_effect`` says if it acts."""
    return bool_setting("memoryAccessWriteDaily", default=get_settings().memory_access_write_daily)


def daily_access_write_in_effect() -> bool:
    """True when a row is written at most once for each UTC day.

    The access term of the ranking and a candidate scorer need the exact values. While one of them
    is on, each recall writes.
    """
    return (
        access_write_daily_enabled()
        and effective_access_weight() == 0.0
        and effective_candidate_scorer_provider() == "none"
    )


def day_start_iso(stamp_iso: str) -> str:
    """The start of the UTC day of *stamp_iso*, in the format of a stored stamp."""
    return f"{stamp_iso[:10]}T00:00:00.000Z"


def access_grace_cutoffs(days: int) -> tuple[str, str]:
    """The time *days* ago, and the cutoff that ``lastAccessedAt`` is compared with.

    With the daily write, a stamp can be older than the last access, but it is on the same UTC day.
    So in daily mode the second value is the start of the day of the first. Each row that exact
    stamps keep then stays. A row can stay up to one day longer.
    """
    exact = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return exact, day_start_iso(exact) if daily_access_write_in_effect() else exact
