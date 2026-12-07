"""Selection of ready subagent runs and pure assembly of one run's digest input.

``ready_runs`` / ``load_turns`` pick and read run-units ``(sessionId, agentId, project)`` from
the pending set (``tier='working'``, ``sessionKind='subagent'``, consolidated, not yet stamped)
under fixed bounds. ``assemble_run`` is pure: it decides what of a run is worth a digest and
returns ``None`` when nothing is -- a ``None`` run is skipped, so its source rows are stamped
without any spend. There is no caller in production yet: a worker, its prompt and its
per-project gate are not decided yet.

A run longer than ``MAX_TURNS_PER_RUN`` is read in chunks: the first chunk is stamped and the
remainder reappears as a later run of the same unit.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform import clock
from ..repositories import session_memory
from ..repositories.session_memory import AgentRunKey
from ..shared.content_filters import CLIENT_UTILITY_PROMPTS
from ..shared.work_kinds import FILE_KINDS, STRONG_WORK_KINDS, tool_kind
from ..shared.agent_memory import path_matches_importance, sanitize_agent_type

AGENT_RUN_IDLE_S: Final = 900
CANDIDATE_RUNS_PER_QUERY: Final = 100
MAX_RUNS_PER_TICK: Final = 25
MAX_TURNS_PER_RUN: Final = 2_000

FINAL_REPORT_MIN_CHARS: Final = 300
FINAL_REPORT_MAX_CHARS: Final = 16_000
SIGNAL_TURN_MAX_CHARS: Final = 2_000
SIGNAL_TURNS_MAX_TOTAL_CHARS: Final = 6_000
WORK_LOG_MAX_ENTRIES: Final = 40
AGENT_ROW_MAX_CHARS: Final = 4_000
UNSPECIFIED_AGENT_TYPE: Final = "unspecified"

_REPORT_TRUNCATED: Final = "\n[... report truncated]"
_VERDICT_PATTERNS: Final = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bapproved\b",
        r"\bneeds[ _-]revision\b",
        r"\brejected\b",
        r"\blgtm\b",
        r"\b(?:all )?tests? (?:pass(?:ed)?|fail(?:ed)?)\b",
        r"\b\d+ passed\b",
        r"\b\d+ failed\b",
        r"\bverdict\b",
        r"\bfindings?\b",
        r"\broot cause\b",
        r"\bregression\b",
        r"\bacceptance criteria\b",
        r"\bblocking\b",
        r"\bconfirmed\b",
    )
)
_ACTIVITY_KINDS: Final = frozenset({"shell", "test", "search", "fetch", "subagent_spawn"})


@dataclass(frozen=True, slots=True)
class RunTurn:
    id: int
    ts: str
    role: str
    content: str
    correlation_id: str | None
    tool_names: tuple[str, ...]

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> RunTurn:
        raw = row.get("toolUses")
        try:
            values = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            values = None
        names = (
            tuple(
                name
                for value in values
                if isinstance(
                    name := (value.get("name") if isinstance(value, dict) else value), str
                )
            )
            if isinstance(values, list)
            else ()
        )
        return cls(
            id=int(row.get("id") or 0),
            ts=str(row.get("ts") or ""),
            role=str(row.get("role") or ""),
            content=str(row.get("content") or ""),
            correlation_id=row.get("correlationId"),
            tool_names=names,
        )


@dataclass(frozen=True, slots=True)
class WorkLogEntry:
    path: str | None
    ext: str | None
    kinds: tuple[str, ...]
    change_bytes: int
    errors: int
    important: bool


@dataclass(frozen=True, slots=True)
class RunDigestInput:
    final_report: str | None
    signal_turns: tuple[str, ...]
    work_log: tuple[WorkLogEntry, ...]
    activity: Mapping[str, int]
    source_ids: tuple[int, ...]
    newest_ts: str
    agent_type: str
    importance: float


@dataclass(frozen=True, slots=True)
class AgentDigest:
    title: str
    summary: str
    decisions: tuple[str, ...]


def _is_utility_prompt(turn: RunTurn) -> bool:
    return turn.role == "user" and any(
        turn.content.lstrip().startswith(prefix) for _client, prefix in CLIENT_UTILITY_PROMPTS
    )


def drop_client_utility_pairs(turns: Sequence[RunTurn]) -> list[RunTurn]:
    """Drop client-utility prompts and every turn sharing a correlation id with one."""
    utility_ids = {
        turn.correlation_id for turn in turns if _is_utility_prompt(turn) and turn.correlation_id
    }
    return [
        turn
        for turn in turns
        if not _is_utility_prompt(turn)
        and (turn.correlation_id is None or turn.correlation_id not in utility_ids)
    ]


def _truncate(text: str, limit: int, marker: str = "") -> str:
    return text if len(text) <= limit else f"{text[: limit - len(marker)]}{marker}"


def _has_verdict(text: str) -> bool:
    return any(pattern.search(text) for pattern in _VERDICT_PATTERNS)


def _empty_activity() -> dict[str, int]:
    return dict.fromkeys(
        ("shell", "test", "test_failed", "search", "fetch", "subagent_spawn", "files_changed"), 0
    )


def _work_log(
    signals: Sequence[Mapping[str, Any]], globs: Sequence[str]
) -> tuple[WorkLogEntry, ...]:
    grouped: dict[tuple[str | None, str | None], dict[str, Any]] = {}
    for signal in signals:
        if (kind := str(signal.get("kind") or "")) not in FILE_KINDS:
            continue
        path = signal["path"] if isinstance(signal.get("path"), str) else None
        ext = signal["ext"] if isinstance(signal.get("ext"), str) else None
        entry = grouped.setdefault(
            (path, None) if path is not None else (None, ext),
            {"kinds": set(), "change_bytes": 0, "errors": 0},
        )
        entry["kinds"].add(kind)
        entry["change_bytes"] += int(signal.get("changeBytes") or 0)
        entry["errors"] += bool(signal.get("isError"))
    entries = [
        WorkLogEntry(
            path=path,
            ext=ext,
            kinds=tuple(sorted(entry["kinds"])),
            change_bytes=entry["change_bytes"],
            errors=entry["errors"],
            important=path is not None and path_matches_importance(path, globs),
        )
        for (path, ext), entry in grouped.items()
    ]
    entries.sort(key=lambda entry: (not entry.important, -entry.change_bytes))
    return tuple(entries[:WORK_LOG_MAX_ENTRIES])


def _activity_from_signals(
    signals: Sequence[Mapping[str, Any]], work_log: Sequence[WorkLogEntry]
) -> dict[str, int]:
    activity = _empty_activity()
    for signal in signals:
        if (kind := str(signal.get("kind") or "")) in _ACTIVITY_KINDS:
            activity[kind] += 1
            if kind == "test" and signal.get("isError"):
                activity["test_failed"] += 1
    activity["files_changed"] = len(work_log)
    return activity


def _activity_from_turns(
    turns: Sequence[RunTurn], work_log: Sequence[WorkLogEntry]
) -> dict[str, int]:
    activity = _empty_activity()
    for turn in turns:
        for name in turn.tool_names:
            if (kind := tool_kind(name)) in _ACTIVITY_KINDS:
                activity[kind] += 1
    activity["files_changed"] = len(work_log)
    return activity


def assemble_run(
    turns: Sequence[RunTurn],
    signals: Sequence[Mapping[str, Any]],
    *,
    globs: Sequence[str],
    agent_type: str | None,
) -> RunDigestInput | None:
    """What of one run is worth a digest, or ``None`` when nothing is (the run is skipped).

    *signals* are content-free per-tool-use structural records (``kind``, ``path``, ``ext``,
    ``changeBytes``, ``isError``); with none, activity falls back to counting tool names.
    """
    ordered = sorted(drop_client_utility_pairs(turns), key=lambda turn: (turn.ts, turn.id))
    reports = [
        turn
        for turn in ordered
        if turn.role == "assistant" and len(turn.content.strip()) >= FINAL_REPORT_MIN_CHARS
    ]
    last_report = reports[-1] if reports else None
    final_report = (
        _truncate(last_report.content, FINAL_REPORT_MAX_CHARS, _REPORT_TRUNCATED)
        if last_report
        else None
    )
    candidates = [
        turn
        for turn in ordered
        if turn.role == "assistant"
        and turn is not last_report
        and (
            any(tool_kind(name) in STRONG_WORK_KINDS for name in turn.tool_names)
            or _has_verdict(turn.content)
        )
    ]
    selected: list[str] = []
    total = 0
    for turn in reversed(candidates):
        content = _truncate(turn.content, SIGNAL_TURN_MAX_CHARS)
        if total + len(content) > SIGNAL_TURNS_MAX_TOTAL_CHARS:
            continue
        selected.append(content)
        total += len(content)
    signal_turns = tuple(reversed(selected))
    work_log = _work_log(signals, globs)
    if not final_report and not signal_turns and not work_log:
        return None
    activity = (
        _activity_from_signals(signals, work_log)
        if signals
        else _activity_from_turns(ordered, work_log)
    )
    verdict = any(_has_verdict(turn.content) for turn in candidates)
    importance = min(
        1.0,
        0.5
        + 0.2 * any(entry.important for entry in work_log)
        + 0.1 * bool(activity["test"] or verdict),
    )
    return RunDigestInput(
        final_report=final_report,
        signal_turns=signal_turns,
        work_log=work_log,
        activity=activity,
        source_ids=tuple(turn.id for turn in turns),
        newest_ts=max((turn.ts for turn in turns), default=""),
        agent_type=sanitize_agent_type(agent_type) or UNSPECIFIED_AGENT_TYPE,
        importance=importance,
    )


def _work_log_path(entry: WorkLogEntry) -> str:
    return entry.path or f"*.{entry.ext or ''}"


def _extractive_content(inp: RunDigestInput) -> tuple[str, str]:
    if inp.final_report:
        lines = [line.strip() for line in inp.final_report.splitlines() if line.strip()]
        return (lines[0][:100] if lines else "Subagent run"), inp.final_report[:1_200]
    return "Subagent run", "\n".join(inp.signal_turns)[:1_200]


def render_agent_report_content(inp: RunDigestInput, digest: AgentDigest | None) -> str:
    """The stored row text: the digest (or an extractive fallback) plus files and test counts."""
    if digest:
        content = f"{digest.title}\n{digest.summary}"
        if digest.decisions:
            content += f"\nDecisions: {'; '.join(digest.decisions)}"
    else:
        title, summary = _extractive_content(inp)
        content = f"{title}\n{summary}"
    if inp.work_log:
        content += "\nFiles: " + ", ".join(
            f"{_work_log_path(entry)} ({'/'.join(entry.kinds)})" for entry in inp.work_log[:12]
        )
    if inp.activity["test"]:
        content += f"\nTests: {inp.activity['test']} run, {inp.activity['test_failed']} failed"
    return content[:AGENT_ROW_MAX_CHARS]


async def ready_runs(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    project: str | None = None,
    limit: int = MAX_RUNS_PER_TICK,
) -> list[AgentRunKey]:
    """Up to *limit* idle, fully consolidated runs, oldest first, from a bounded candidate scan."""
    idle_before = clock.iso_after_seconds(-AGENT_RUN_IDLE_S)
    async with sm() as session:
        candidates = await session_memory.pending_agent_runs(
            session,
            user_id=user_id,
            idle_before=idle_before,
            project=project,
            limit=CANDIDATE_RUNS_PER_QUERY,
        )
        ready: list[AgentRunKey] = []
        for run in candidates:
            if len(ready) == limit:
                break
            if await session_memory.agent_run_ready(
                session,
                user_id=user_id,
                session_id=run.session_id,
                agent_id=run.agent_id,
                project=run.project,
                idle_before=idle_before,
            ):
                ready.append(run)
    return ready


async def load_turns(session: AsyncSession, run: AgentRunKey, *, user_id: str) -> list[RunTurn]:
    """The run's pending turns (at most ``MAX_TURNS_PER_RUN``), oldest first."""
    rows = await session_memory.agent_run_turns(
        session,
        user_id=user_id,
        session_id=run.session_id,
        agent_id=run.agent_id,
        project=run.project,
        limit=MAX_TURNS_PER_RUN,
    )
    return [RunTurn.from_row(row) for row in rows]
