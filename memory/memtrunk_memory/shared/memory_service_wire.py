"""Wire contract between the proxy processes and the standalone Memory Service.

Pure data: stdlib only, no web framework, no memory/ internals, so both ends (the injection
modules that serialize/rebuild these shapes and the gateway's router that
carries them) share one definition of what crosses the process boundary. Every payload is a
JSON-safe dict built by ``to_wire_dict`` and read back by ``from_wire_dict``, which ignores
unknown keys (a newer peer may send more) and rejects a missing required key with
``WireFormatError`` so the HTTP edge can answer 422 instead of a 500. ``RecallServiceRequest``
alone refuses an unknown key, because a service that ignores an option of a recall answers with
more than its client asked for.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, ClassVar, Final, Self

REQUEST_ID_HEADER: Final = "X-Request-ID"
NOTE_ARMS = ("off", "note_system", "note_turn")
_MAX_NAMED_KEYS: Final = 10
_MAX_KEY_TEXT: Final = 64

_Check = Callable[[Any], bool]


class WireFormatError(ValueError):
    """A wire payload is not an object, lacks a required key, or carries a mistyped value."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_int_list(value: Any) -> bool:
    return isinstance(value, list) and all(_is_int(item) for item in value)


def _is_str_list_map(value: Any) -> bool:
    return isinstance(value, dict) and all(
        isinstance(key, str) and _is_str_list(items) for key, items in value.items()
    )


def _is_str_or_list(value: Any) -> bool:
    return isinstance(value, str) or _is_str_list(value)


def _opt(check: _Check) -> _Check:
    return lambda value: value is None or check(value)


def _shape(required: Mapping[str, _Check], optional: Mapping[str, _Check] | None = None) -> _Check:
    """A dict carrying every *required* key, each value passing its check, plus any *optional*
    key that is present; unknown keys are ignored."""
    optional = optional or {}
    return lambda value: (
        isinstance(value, dict)
        and all(key in value and check(value[key]) for key, check in required.items())
        and all(check(value[key]) for key, check in optional.items() if key in value)
    )


def _list_of(check: _Check) -> _Check:
    return lambda value: isinstance(value, list) and all(check(item) for item in value)


def wire_str_set(data: Mapping[str, Any], key: str) -> frozenset[str]:
    """``data[key]`` (absent = empty) as a set of strings; anything but a list of strings is a
    ``WireFormatError`` rather than a ``TypeError`` from deep inside a set constructor."""
    if not _is_str_list(items := data.get(key, [])):
        raise WireFormatError(f"{key!r} must be a list of strings")
    return frozenset(items)


def _key_names(keys: Iterable[str]) -> str:
    """*keys* for an error message. A client chooses them, so each one is escaped and cut, and
    their number is limited."""
    names = sorted(ascii(key)[:_MAX_KEY_TEXT] for key in keys)
    hidden = len(names) - _MAX_NAMED_KEYS
    return ", ".join(names[:_MAX_NAMED_KEYS]) + (f" and {hidden} more" if hidden > 0 else "")


_STR, _INT, _BOOL = (lambda v: isinstance(v, str)), _is_int, (lambda v: isinstance(v, bool))
_OPT_STR = _opt(_STR)

_LEDGER_REF = _shape({"user_id": _STR, "pin_key": _STR, "turn_index": _INT})
_LEDGER_TARGET = _shape(
    {
        "user_id": _STR,
        "pin_key": _STR,
        "turn_index": _INT,
        "turn_hash": _STR,
        "anchor_hash": _STR,
        "messages_len": _INT,
    }
)
_REPLAY_ENTRY = _shape(
    {"turn_index": _INT, "role": _STR, "turn_hash": _STR, "text": _STR}, {"directive": _STR}
)
_LOOP = _shape(
    {"user_id": _is_str_or_list, "max_hops": _INT, "exclude_scope": _is_str_list_map},
    {
        "seen_ids": _is_int_list,
        "project": _opt(_is_str_or_list),
        "now": _OPT_STR,
        "question_type": _OPT_STR,
        "cross_project": _BOOL,
        "exclude_session_id": _OPT_STR,
        "requester_agent_id": _OPT_STR,
        "agent_scoped_readmit": _BOOL,
        "suppress_scope": _opt(_is_str_list_map),
        "share_authorized_projects": _opt(_is_str_list_map),
        "ledger": _opt(_LEDGER_REF),
        "agent_reports": _BOOL,
        "pool_project": _OPT_STR,
    },
)

_SIBLING_FACT = _shape(
    {
        "session_id": _STR,
        "groups": _list_of(_shape({"project": _OPT_STR, "last_ts": _STR})),
        "focus": _list_of(
            _shape(
                {"project": _OPT_STR, "tool": _STR, "category": _OPT_STR, "subagent_type": _OPT_STR}
            )
        ),
    },
    {
        "workspace": _opt(
            _shape(
                {
                    "workspace_path_raw": _OPT_STR,
                    "git_branch": _OPT_STR,
                    "repo_identity": _OPT_STR,
                    "fallback_project": _OPT_STR,
                }
            )
        )
    },
)


class WireModel:
    """Shallow dict (de)serialization shared by every payload dataclass.

    ``_CHECKS`` maps a field to the predicate its value must satisfy when present; the
    dataclass defaults cover absence. A failed check raises ``WireFormatError`` so a mistyped
    nested value is rejected at the HTTP edge instead of surfacing later as a ``TypeError``.
    """

    __slots__ = ()

    _CHECKS: ClassVar[Mapping[str, _Check]] = {}
    _REFUSES_UNKNOWN_KEYS: ClassVar[bool] = False

    def to_wire_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}  # type: ignore[arg-type]

    @classmethod
    def from_wire_dict(cls, data: Any) -> Self:
        if not isinstance(data, dict):
            raise WireFormatError(f"{cls.__name__} payload must be a JSON object")
        spec = fields(cls)  # type: ignore[arg-type]
        if missing := [f.name for f in spec if f.name not in data and _is_required(f)]:
            raise WireFormatError(f"{cls.__name__} missing required key(s): {', '.join(missing)}")
        if invalid := [n for n, check in cls._CHECKS.items() if n in data and not check(data[n])]:
            raise WireFormatError(f"{cls.__name__} has invalid value(s) for: {', '.join(invalid)}")
        if cls._REFUSES_UNKNOWN_KEYS and (unknown := data.keys() - {f.name for f in spec}):
            raise WireFormatError(f"{cls.__name__} has unknown key(s): {_key_names(unknown)}")
        return cls(**{f.name: data[f.name] for f in spec if f.name in data})


def _is_required(spec: Any) -> bool:
    return spec.default is MISSING and spec.default_factory is MISSING


@dataclass(frozen=True, slots=True, kw_only=True)
class RecallServiceRequest(WireModel):
    user_id: str
    project: str | None = None
    proxy_memory_enabled: bool = True
    query_text: str | None = None
    deadline_ms: int = 0
    pin_key: str | None = None
    parent_pin_key: str | None = None
    session_id: str | None = None
    messages: list[dict[str, Any]] | None = None
    attribution_session_id: str | None = None
    agent_id: str | None = None
    parent_agent_id: str | None = None
    capture_unattributed_enabled: bool = True
    is_side_request: bool = False
    recall_query_consent: bool = False
    own_rows_only: bool = False

    _REFUSES_UNKNOWN_KEYS: ClassVar[bool] = True

    def to_wire_dict(self) -> dict[str, Any]:
        """``own_rows_only`` travels only when it is true."""
        data = WireModel.to_wire_dict(self)
        if not self.own_rows_only:
            del data["own_rows_only"]
        return data

    _CHECKS: ClassVar[Mapping[str, _Check]] = {
        "user_id": _STR,
        "project": _OPT_STR,
        "proxy_memory_enabled": _BOOL,
        "query_text": _OPT_STR,
        "deadline_ms": _INT,
        "pin_key": _OPT_STR,
        "parent_pin_key": _OPT_STR,
        "session_id": _OPT_STR,
        "messages": _opt(_list_of(lambda item: isinstance(item, dict))),
        "attribution_session_id": _OPT_STR,
        "agent_id": _OPT_STR,
        "parent_agent_id": _OPT_STR,
        "capture_unattributed_enabled": _BOOL,
        "is_side_request": _BOOL,
        "recall_query_consent": _BOOL,
        "own_rows_only": _BOOL,
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class RecallServiceResponse(WireModel):
    """What recall contributed to one request.

    ``replay`` entries are ``{turn_index, role, turn_hash, text, directive}``. ``loop`` is the
    evidence-loop context minus ``messages`` (the caller reattaches its own in-memory list):
    ``{user_id, project, now, seen_ids, max_hops, question_type, cross_project,
    exclude_session_id, requester_agent_id, agent_scoped_readmit, agent_reports (only when true),
    exclude_scope: {explicit_on, explicit_off}, suppress_scope: None | {suppressed},
    share_authorized_projects, pool_project (only for more than one user),
    ledger: None | {user_id, pin_key, turn_index}}``.
    ``inject_scope`` is the caller's resolved
    ``{explicit_on, explicit_off}``. A following live-sessions call can send it back, where it
    only narrows what the stored switches allow. ``own_rows_only`` is true when the request asked
    for the rows of the caller only, and travels only then.
    """

    block: str | None = None
    replay: list[dict[str, Any]] = field(default_factory=list)
    loop: dict[str, Any] | None = None
    note_arm: str = "off"
    tool_armed: bool = False
    shed: bool = False
    inject_scope: dict[str, list[str]] | None = None
    own_rows_only: bool = False

    def to_wire_dict(self) -> dict[str, Any]:
        data = WireModel.to_wire_dict(self)
        if not self.own_rows_only:
            del data["own_rows_only"]
        return data

    _CHECKS: ClassVar[Mapping[str, _Check]] = {
        "block": _OPT_STR,
        "replay": _list_of(_REPLAY_ENTRY),
        "loop": _opt(_LOOP),
        "note_arm": lambda value: value in NOTE_ARMS,
        "tool_armed": _BOOL,
        "shed": _BOOL,
        "inject_scope": _opt(_is_str_list_map),
        "own_rows_only": _BOOL,
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class LiveSessionsServiceRequest(WireModel):
    user_id: str
    session_id: str
    project: str | None = None
    proxy_memory_enabled: bool = True
    proxy_user_id: str | None = None
    capture_unattributed_enabled: bool = True
    deadline_ms: int = 0
    inject_scope: dict[str, list[str]] | None = None
    siblings: list[dict[str, Any]] | None = None

    _CHECKS: ClassVar[Mapping[str, _Check]] = {
        "user_id": _STR,
        "session_id": _STR,
        "project": _OPT_STR,
        "proxy_memory_enabled": _BOOL,
        "proxy_user_id": _OPT_STR,
        "capture_unattributed_enabled": _BOOL,
        "deadline_ms": _INT,
        "inject_scope": _opt(_is_str_list_map),
        "siblings": _opt(_list_of(_SIBLING_FACT)),
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class LiveSessionsServiceResponse(WireModel):
    block: str | None = None

    _CHECKS: ClassVar[Mapping[str, _Check]] = {"block": _OPT_STR}


@dataclass(frozen=True, slots=True, kw_only=True)
class HopServiceRequest(WireModel):
    """One evidence-loop hop. ``ledger``, when present, is
    ``{user_id, pin_key, turn_index, turn_hash, anchor_hash, messages_len}`` — the caller's
    pre-hashed view of its own messages, so the service can freeze the hop's evidence as a
    new ledger entry without ever receiving the conversation. ``agent_reports`` asks for agent
    reports. The service still reads the setting and the consent itself. ``pool_project`` is the
    project whose pool the recall of this request asked. Without it, the hop shows the rows of
    the caller only."""

    user_id: str | list[str]
    query: str
    project: str | list[str] | None = None
    now: str | None = None
    seen_ids: list[int] = field(default_factory=list)
    exclude_scope: dict[str, list[str]] | None = None
    suppress_scope: dict[str, list[str]] | None = None
    question_type: str | None = None
    share_authorized_projects: dict[str, list[str]] | None = None
    cross_project: bool = True
    exclude_session_id: str | None = None
    requester_agent_id: str | None = None
    agent_scoped_readmit: bool = False
    ledger: dict[str, Any] | None = None
    agent_reports: bool = False
    pool_project: str | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        """``agent_reports`` travels only when it is true, and ``pool_project`` only when the
        scope holds more than one user."""
        data = WireModel.to_wire_dict(self)
        if not self.agent_reports:
            del data["agent_reports"]
        pooled = not isinstance(self.user_id, str) and len(self.user_id) > 1
        if not pooled or self.pool_project is None:
            del data["pool_project"]
        return data

    _CHECKS: ClassVar[Mapping[str, _Check]] = {
        "user_id": _is_str_or_list,
        "query": _STR,
        "project": _opt(_is_str_or_list),
        "now": _OPT_STR,
        "seen_ids": _is_int_list,
        "exclude_scope": _opt(_is_str_list_map),
        "suppress_scope": _opt(_is_str_list_map),
        "question_type": _OPT_STR,
        "share_authorized_projects": _opt(_is_str_list_map),
        "cross_project": _BOOL,
        "exclude_session_id": _OPT_STR,
        "requester_agent_id": _OPT_STR,
        "agent_scoped_readmit": _BOOL,
        "ledger": _opt(_LEDGER_TARGET),
        "agent_reports": _BOOL,
        "pool_project": _OPT_STR,
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class HopServiceResponse(WireModel):
    rendered: str | None = None
    new_ids: list[int] = field(default_factory=list)

    _CHECKS: ClassVar[Mapping[str, _Check]] = {"rendered": _OPT_STR, "new_ids": _is_int_list}


_INGEST_TURN = _shape(
    {"role": _STR, "content": _STR},
    {
        "ts": _OPT_STR,
        "turn_id": _OPT_STR,
        "model": _OPT_STR,
        "tool_uses": _opt(_list_of(lambda item: isinstance(item, dict))),
    },
)
_INGEST_ENTITY = _shape({"name": _STR}, {"entity_type": _OPT_STR})


@dataclass(frozen=True, slots=True, kw_only=True)
class IngestServiceRequest(WireModel):
    """One direct-ingest call: conversation ``turns`` to capture, or durable memories to remember.

    Each ``turns`` item is ``{role, content, ts?, turn_id?, model?, tool_uses?}`` and each
    ``entities`` item ``{name, entity_type?}``. ``project`` is already canonical (the route
    folds it; memory/ may not import the gateway). ``session_content_opt_in`` is the caller-resolved
    capture consent and defaults closed, so a payload that forgets it is refused rather than
    captured.
    """

    user_id: str
    project: str | None = None
    session_id: str | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    remember: bool = False
    tier: str = "semantic"
    knowledge_type: str | None = None
    concepts: list[str] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    check_capture_consent: bool = True
    session_content_opt_in: bool = False

    _CHECKS: ClassVar[Mapping[str, _Check]] = {
        "user_id": _STR,
        "project": _OPT_STR,
        "session_id": _OPT_STR,
        "turns": _list_of(_INGEST_TURN),
        "remember": _BOOL,
        "tier": _STR,
        "knowledge_type": _OPT_STR,
        "concepts": _is_str_list,
        "entities": _list_of(_INGEST_ENTITY),
        "check_capture_consent": _BOOL,
        "session_content_opt_in": _BOOL,
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class IngestServiceResponse(WireModel):
    ingested_turns: int = 0
    skipped_duplicates: int = 0
    remembered_ids: list[int] = field(default_factory=list)
    project: str | None = None
    session_id: str | None = None

    _CHECKS: ClassVar[Mapping[str, _Check]] = {
        "ingested_turns": _INT,
        "skipped_duplicates": _INT,
        "remembered_ids": _is_int_list,
        "project": _OPT_STR,
        "session_id": _OPT_STR,
    }
