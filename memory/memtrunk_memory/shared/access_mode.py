"""The resolvers that decide how the access fields of a memory row are used."""

from __future__ import annotations

from .runtime_config import get_settings, optional_float_setting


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
