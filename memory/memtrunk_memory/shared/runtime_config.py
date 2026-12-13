"""Live-tunable runtime knobs for the memory/embedder pipeline.

Every knob resolved here has an env default in `MemorySettings` AND an admin knob
in the memory knob store, so an operator retunes the pipeline from the Memory page without a
redeploy — the drain rate, the tick cadence and the chunk geometry were all
env-only before this, which meant diagnosing a slow backlog and acting on the
diagnosis were separated by a deploy.

Two merge policies, because the two pre-existing bespoke helpers this module
replaces disagreed on purpose:

  - "replace" — the admin value IS the operator's choice and supersedes the env
    default outright (batch ceiling, tick interval, chunk geometry).
  - "max" — the STRICTER (larger) value wins regardless of source, so a
    deploy-time floor can't be silently lowered from the UI (the duty-cycle
    throttle, whose whole job is protecting a small host).

Both fall back to the env default whenever server settings can't be read (the bool
gates differ, see bool_setting), and both clamp to the caller's [lo, hi] — the clamp is the OOM/DoS guard, so it
binds the admin value and the env value alike.

Both policies also read a stored 0 as "inherit the env default" (`admin or
env_default` / `max(...)`), which is why every cadence knob's Field() carries
ge=1. optional_int_setting / optional_float_setting are the third semantic, for a
knob whose 0 means something of its own ("no cap", "alert on everything"): there
ONLY an absent/null/unreadable/malformed row inherits, so a stored 0 survives as
a real 0.

Single-key readers take a typed helper (bool_setting / str_setting / int_setting /
optional_int_setting / float_setting / optional_float_setting); a reader needing several keys
off one snapshot takes server_settings() and keeps its own fail-open handling. The snapshot is
the memory knob store's (knob_store.knob_snapshot), so the host's own admin settings are
unreachable from here; the few gateway-owned values memory consults arrive as the pushed
gateway_policy row. get_settings and the snapshot are late-bound (looked up at
call time) so a test that patches memtrunk_memory.shared.settings.get_memory_settings or
knob_store.knob_snapshot still takes effect.
"""

from __future__ import annotations

from typing import Any, Callable, Final, Literal, TypeVar

from . import knob_store as _knob_store
from . import settings as _memory_settings
from .knob_defaults import MEMORY_KNOB_DEFAULTS
from .platform.logs import logger
from .settings import MemorySettings

# Ceiling (days) for memoryRetentionDays: the PUT boundary and the destructive sweep both
# enforce [1, this], so a stored value outside it is never acted on.
MEMORY_RETENTION_DAYS_MAX = 36500

# What the retention sweep does with an expired memory (memoryRetentionAction).
DEFAULT_MEMORY_RETENTION_ACTION: Final = "delete"
RETENTION_ACTIONS: Final = ("delete", "retain-inactive")

# Ceiling (days) for memoryInactiveRetentionDays. The PUT boundary and the archive purge both
# enforce [0, this], and 0 keeps the archive for ever.
INACTIVE_RETENTION_DAYS_MAX: Final = 3650

# Whose injection events also store the recall query text: off | selector (selector-experiment
# events only) | all. The content-consent gates apply in every mode.
DEFAULT_MEMORY_RECALL_QUERY_CAPTURE: Final = "selector"
RECALL_QUERY_CAPTURE_MODES: Final = ("off", "selector", "all")

# How a nested subagent gets its recalled memory: own (its own recall, never the parent ledger),
# seed (copy the parent ledger, no recall) or ab (a stable split by agent id).
DEFAULT_MEMORY_SUBAGENT_RECALL_MODE: Final = "own"
SUBAGENT_RECALL_MODES: Final = ("seed", "own", "ab")

# Bounds of memoryInblockDedupThreshold. Below the floor a cosine match drops rows that only
# share a topic, so the gateway's PUT validation rejects a value between 0 and the floor.
INBLOCK_DEDUP_MIN_THRESHOLD: Final = 0.80
INBLOCK_DEDUP_MAX_THRESHOLD: Final = 1.0

# The subagent turn-facts stage: its mode, the user-id list that gates it, and the bounds of its two
# percent knobs. The list holds at most this many ids, and an id is a non-blank string of at most
# this many characters, with no outer whitespace. A stored list over the cap, or with one invalid
# entry, reads as empty, so a partly read list never opens the stage to a subset of users.
SUBAGENT_TURN_FACTS_MODES: Final = ("off", "shadow", "on")
DEFAULT_SUBAGENT_TURN_FACTS_MODE: Final = "off"
SUBAGENT_TURN_FACTS_USER_IDS_MAX: Final = 100
SUBAGENT_TURN_FACTS_USER_ID_CHARS_MAX: Final = 200
SUBAGENT_TURN_FACTS_SPEND_SHARE_MAX: Final = 40
DEFAULT_SUBAGENT_TURN_FACTS_SPEND_SHARE: Final = 20
DEFAULT_SUBAGENT_TURN_FACTS_ON_SHARE: Final = 100

MergePolicy = Literal["replace", "max"]

_N = TypeVar("_N", int, float)


def get_settings() -> MemorySettings:
    return _memory_settings.get_memory_settings()


def low_confidence_floor_default() -> float:
    """The shipped low-confidence floor, the fallback when the knob snapshot has no value."""
    return MEMORY_KNOB_DEFAULTS["memoryLowConfidenceFloor"]


def server_settings() -> dict[str, Any]:
    """The live memory knob snapshot — one shallow dict copy, no I/O, no await.

    A pure passthrough, deliberately: a read failure PROPAGATES so each batch
    caller's own fail-open handler sees exactly the exception it sees today, and
    each caller still pays for exactly one snapshot per read (the
    memory-off gates must not grow work). Never cached or snapshotted per
    request: every tick must re-read, so an admin toggle
    applies without a restart.
    """
    return _knob_store.knob_snapshot()


def _server_value(key: str) -> Any | None:
    """Admin-set value for *key*, or None when unset or unreadable.

    Calls the knob store directly instead of server_settings(): every typed helper
    funnels through here, several of them on the request path, and a
    gate must not cost more than it costs today — so the extra frame isn't spent.
    """
    try:
        return _knob_store.knob_snapshot().get(key)
    except Exception as exc:  # noqa: BLE001 — a settings outage must not break a tick
        logger.debug(f"{key} server setting unreadable, using env default: {type(exc).__name__}")
        return None


def _resolve(
    key: str,
    *,
    env_default: _N,
    lo: _N,
    hi: _N,
    merge: MergePolicy,
    cast: Callable[[Any], _N],
    zero: _N,
) -> _N:
    raw = _server_value(key)
    try:
        admin = cast(raw) if raw is not None else zero
    except (TypeError, ValueError):
        # A malformed stored value is operator error, not a reason to stall the
        # pipeline — fall back to the env default the same way an unreadable
        # settings store does.
        logger.debug(f"{key} server setting not numeric ({raw!r}), using env default")
        admin = zero
    resolved = max(env_default, admin) if merge == "max" else (admin or env_default)
    return max(lo, min(resolved, hi))


def int_setting(
    key: str, *, env_default: int, lo: int, hi: int, merge: MergePolicy = "replace"
) -> int:
    """Effective int knob for *key* — see the module docstring for the policies."""
    return _resolve(key, env_default=env_default, lo=lo, hi=hi, merge=merge, cast=int, zero=0)


def _resolve_optional(
    key: str, *, env_default: _N, lo: _N, hi: _N, cast: Callable[[Any], _N]
) -> _N:
    raw = _server_value(key)
    if raw is None:
        return max(lo, min(env_default, hi))
    try:
        admin = cast(raw)
    except (TypeError, ValueError):
        logger.debug(f"{key} server setting not numeric ({raw!r}), using env default")
        admin = env_default
    return max(lo, min(admin, hi))


def optional_int_setting(key: str, *, env_default: int, lo: int, hi: int) -> int:
    """Effective int knob for *key* where a stored 0 is a REAL 0, not "inherit env".

    int_setting's "replace" policy is ``admin or env_default``, which collapses a
    stored 0 into the same branch as absent/unreadable/malformed — right for a cadence
    knob (a 0 tick interval is meaningless), wrong for one whose 0 carries its own
    meaning ("no cap"). Only an ABSENT, null, unreadable or non-numeric row defers to
    *env_default* here. The clamp still binds both sources — it is the OOM/DoS guard,
    not a preference — so *lo* must admit 0 for a no-cap knob.
    """
    return _resolve_optional(key, env_default=env_default, lo=lo, hi=hi, cast=int)


def optional_float_setting(key: str, *, env_default: float, lo: float, hi: float) -> float:
    """Effective float knob for *key* where a stored 0.0 is a REAL 0.0, not "inherit env".

    The float twin of optional_int_setting, and needed for the same reason one level up:
    float_setting's "replace" policy is ``admin or env_default``, so a stored 0.0 reads as
    "unset" — right for a duty-cycle pause or a backoff base (0.0 of either is
    meaningless), wrong for a threshold whose 0.0 is a deliberate setting an operator
    must be able to reach from the UI (a relevance floor of 0.0 = "accept everything", an
    alert rate of 0.0 = "alert on any occurrence"). Only an ABSENT, null, unreadable or
    non-numeric row defers to *env_default* here. The clamp binds both sources — it is
    the guard, not a preference — so *lo* must admit 0.0 for such a knob.
    """
    return _resolve_optional(key, env_default=env_default, lo=lo, hi=hi, cast=float)


def float_setting(
    key: str, *, env_default: float, lo: float, hi: float, merge: MergePolicy = "replace"
) -> float:
    """Effective float knob for *key* — see the module docstring for the policies."""
    return _resolve(key, env_default=env_default, lo=lo, hi=hi, merge=merge, cast=float, zero=0.0)


def bool_setting(key: str, *, default: bool = False) -> bool:
    """Effective bool gate for *key* — True ONLY on the literal boolean True.

    Strict identity rather than truthiness, because that is what every admin
    gate consolidated here already did: a stored 1, "yes" or "on" reads as OFF,
    and loosening that would flip live behavior on a malformed value. *default*
    answers an unset key and a raising settings read. A cold knob cache is not
    unreadable: it serves the gate keys closed (False), so *default* never opens
    a gate before the admin's stored value has loaded.
    """
    return default if (raw := _server_value(key)) is None else raw is True


def str_setting(key: str, *, default: str = "") -> str:
    """Effective str knob for *key*, str()-coerced; a falsy or unreadable value
    resolves to *default* (the `str(value or default)` idiom this replaces)."""
    return str(_server_value(key) or default)


def list_setting(key: str, *, default: list[Any] | None = None) -> list[Any]:
    """Effective list knob for *key* — the stored value verbatim when it is a
    non-empty list, else *default* (or ``[]`` when *default* is None).

    Unlike the numeric/bool/str helpers above there is no env-default MERGE layer:
    a list-valued admin setting (e.g. memoryEmbedderEndpoints) has no scalar env-var
    sibling to inherit from, so absent/unreadable/malformed/empty simply resolves to
    the caller's own fallback rather than a Settings attribute.
    """
    raw = _server_value(key)
    return raw if isinstance(raw, list) and raw else (default if default is not None else [])


def recall_exclude_subagent_working_days() -> int:
    """Age in days past which subagent working turns leave the recall pool; 0 = off."""
    return optional_int_setting(
        "memoryRecallExcludeSubagentWorkingDays", env_default=0, lo=0, hi=3650
    )


def recall_exclude_digested_raw_days() -> int:
    """Age in days past which digested raw turns leave the recall pool; 0 = off."""
    return optional_int_setting("memoryRecallExcludeDigestedRawDays", env_default=0, lo=0, hi=3650)


def inblock_dedup_threshold() -> float:
    """Cosine at or above which a recalled row is dropped as a near-duplicate. 0.0 is off.

    Only a finite number inside ``[INBLOCK_DEDUP_MIN_THRESHOLD, INBLOCK_DEDUP_MAX_THRESHOLD]``
    turns the step on. Anything else (absent, unreadable, out of range, nan, a string, a bool)
    reads as off.
    """
    raw = _server_value("memoryInblockDedupThreshold")
    if (
        isinstance(raw, int | float)
        and not isinstance(raw, bool)
        and INBLOCK_DEDUP_MIN_THRESHOLD <= raw <= INBLOCK_DEDUP_MAX_THRESHOLD
    ):
        return float(raw)
    return MEMORY_KNOB_DEFAULTS["memoryInblockDedupThreshold"]


def retention_action() -> str:
    """What the retention sweep does with an expired memory: ``delete`` or ``retain-inactive``.

    Anything that is not one of ``RETENTION_ACTIONS`` (absent, unreadable, a bool, a number)
    reads as the default ``delete``. A value that the sweep cannot read never archives.
    """
    raw = _server_value("memoryRetentionAction")
    return (
        raw
        if isinstance(raw, str) and raw in RETENTION_ACTIONS
        else DEFAULT_MEMORY_RETENTION_ACTION
    )


def inactive_retention_days() -> int:
    """Days an archived memory stays before the sweep deletes it. 0 keeps it for ever.

    The window is destructive, so only an int inside ``[0, INACTIVE_RETENTION_DAYS_MAX]`` counts.
    Anything else (absent, a bool, a string, a negative, a value over the ceiling) reads as 0 and
    keeps the archive. The sweep never clamps a bad value into a window that deletes rows.
    """
    raw = _server_value("memoryInactiveRetentionDays")
    return raw if type(raw) is int and 0 <= raw <= INACTIVE_RETENTION_DAYS_MAX else 0


def archive_export_enabled() -> bool:
    """True only when an admin stored the literal ``True`` for the archive export gate."""
    return bool_setting("memoryArchiveExportEnabled")


def agent_report_facts_enabled() -> bool:
    """True only when an admin stored the literal ``True`` for the agent report facts stage."""
    return bool_setting("memoryAgentReportFactsEnabled")


def subagent_turn_facts_mode() -> Literal["off", "shadow", "on"]:
    """The mode of the subagent turn-facts stage (``memorySubagentTurnFactsMode``).

    Anything that is not one of ``SUBAGENT_TURN_FACTS_MODES`` (absent, unreadable, another case,
    a bool, a number) reads as ``off``.
    """
    match _server_value("memorySubagentTurnFactsMode"):
        case "off" | "shadow" | "on" as mode:
            return mode
        case _:
            return DEFAULT_SUBAGENT_TURN_FACTS_MODE


def is_valid_turn_facts_user_id(entry: object) -> bool:
    """True for a non-blank string of at most the allowed length with no outer whitespace."""
    return (
        isinstance(entry, str)
        and entry != ""
        and entry.strip() == entry
        and len(entry) <= SUBAGENT_TURN_FACTS_USER_ID_CHARS_MAX
    )


def subagent_turn_facts_user_ids() -> frozenset[str]:
    """The user ids that the stage may run for (``memorySubagentTurnFactsUserIds``).

    An absent or unreadable value, a value that is not a list, a list over
    ``SUBAGENT_TURN_FACTS_USER_IDS_MAX`` entries and a list with any invalid entry all read as
    empty, and empty means nobody. The settings PUT refuses the same lists, so a list that
    reaches this reader invalid was stored by another route.
    """
    raw = _server_value("memorySubagentTurnFactsUserIds")
    if (
        not isinstance(raw, list)
        or len(raw) > SUBAGENT_TURN_FACTS_USER_IDS_MAX
        or not all(is_valid_turn_facts_user_id(entry) for entry in raw)
    ):
        return frozenset()
    return frozenset(raw)


def _stored_percent(key: str, *, default: int, hi: int) -> int:
    raw = _server_value(key)
    return raw if type(raw) is int and 0 <= raw <= hi else default


def subagent_turn_facts_spend_share_pct() -> int:
    """The percent of the daily digest cap that the stage may spend. A stored 0 stops the stage.

    Only an int inside ``[0, SUBAGENT_TURN_FACTS_SPEND_SHARE_MAX]`` counts. Anything else (absent,
    a bool, a string, a negative, a value over the ceiling) reads as the default, which is 20.
    """
    return _stored_percent(
        "memorySubagentTurnFactsSpendSharePct",
        default=DEFAULT_SUBAGENT_TURN_FACTS_SPEND_SHARE,
        hi=SUBAGENT_TURN_FACTS_SPEND_SHARE_MAX,
    )


def subagent_turn_facts_on_share_pct() -> int:
    """The percent of runs that write live rows in mode ``on``. The other runs write hidden rows.

    Only an int inside ``[0, 100]`` counts. Anything else reads as the default, which is 100.
    """
    return _stored_percent(
        "memorySubagentTurnFactsOnSharePct", default=DEFAULT_SUBAGENT_TURN_FACTS_ON_SHARE, hi=100
    )


def recall_query_capture_mode() -> str:
    """Who may have the recall query stored per injection event (``memoryRecallQueryCapture``).

    One of ``RECALL_QUERY_CAPTURE_MODES``; an unknown stored value reads as the default.
    """
    mode = str_setting("memoryRecallQueryCapture", default=DEFAULT_MEMORY_RECALL_QUERY_CAPTURE)
    return mode if mode in RECALL_QUERY_CAPTURE_MODES else DEFAULT_MEMORY_RECALL_QUERY_CAPTURE


def subagent_recall_mode() -> Literal["seed", "own", "ab"]:
    """How a nested subagent gets its recalled memory (``memorySubagentRecallMode``).

    Anything that is not one of ``SUBAGENT_RECALL_MODES`` (absent, unreadable, another case, a
    bool, a number) reads as ``DEFAULT_MEMORY_SUBAGENT_RECALL_MODE``, which is ``own``.
    """
    match _server_value("memorySubagentRecallMode"):
        case "seed" | "own" | "ab" as mode:
            return mode
        case _:
            return DEFAULT_MEMORY_SUBAGENT_RECALL_MODE


def effective_embedder_timeout_sec() -> float:
    """Per-request embedder sidecar timeout: admin ``memoryEmbedderTimeoutSec`` first, env fallback."""
    return float_setting(
        "memoryEmbedderTimeoutSec",
        env_default=get_settings().memory_embedder_timeout_sec,
        lo=1.0,
        hi=300.0,
    )


def effective_recall_deadline_ms() -> int:
    """Effective recall deadline in ms; admin server setting first, env fallback.

    ``optional_int_setting``: 0 means "no deadline" — the branch below that is
    byte-identical to the un-deadlined call — AND the shipped env default is 6000, so under
    ``int_setting``'s ``admin or env_default`` an operator who turns the shed off from
    the UI with a stored 0 would get 6000 back. ``lo=0`` for the same
    reason; ``hi`` bounds a typo that would make the deadline useless.
    """
    return optional_int_setting(
        "memoryRecallDeadlineMs",
        env_default=get_settings().memory_recall_deadline_ms,
        lo=0,
        hi=60_000,
    )


def effective_injection_event_sweep_interval_sec() -> int:
    """Effective injection-event retention sweep cadence: admin first, env fallback.

    A deploy-time ``MEMORY_INJECTION_EVENT_SWEEP_INTERVAL_SEC <= 0`` stays the hard off
    switch and is answered with 0 before the resolver's lo=60 clamp can turn it into a
    cadence. The env value is fixed for the process, so the caller's start gate and its
    per-tick reads can never disagree and a started loop never sees 0.
    """
    if (env := get_settings().memory_injection_event_sweep_interval_sec) <= 0:
        return 0
    return int_setting("memoryInjectionEventSweepIntervalSec", env_default=env, lo=60, hi=86_400)


__all__ = [
    "MemorySettings",
    "MergePolicy",
    "bool_setting",
    "effective_embedder_timeout_sec",
    "effective_injection_event_sweep_interval_sec",
    "effective_recall_deadline_ms",
    "float_setting",
    "get_settings",
    "int_setting",
    "list_setting",
    "low_confidence_floor_default",
    "optional_float_setting",
    "optional_int_setting",
    "server_settings",
    "str_setting",
]
