"""The opt-in daily write of ``accessCount`` and ``lastAccessedAt``.

With ``memoryAccessWriteDaily`` a row is written at most once for each UTC day. The tests of the
readers run each reader twice: once with a write for each access and once with the daily write. The
PostgreSQL tests of the row locks are in test_memory_retention_pg.py.
"""

from __future__ import annotations

import asyncio
import random
from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, call

import pytest
from fastapi import Request
from sqlalchemy import delete, event, select
from sqlalchemy.ext.asyncio import AsyncSession

from memtrunk_memory.admin import settings_view
from memtrunk_memory.ingestion import consolidation, enrichment
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.injection.mcp_recall_record import _persist_mcp_recall
from memtrunk_memory.repositories import access_stamp, injection_event, purge, session_memory
from memtrunk_memory.retrieval import access_write
from memtrunk_memory.retrieval.time_aware import apply_time_aware
from memtrunk_memory.shared import access_mode, knob_store
from memtrunk_memory.shared.knob_defaults import MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.knob_registry import KNOBS_BY_KEY
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from tests.settings_support import reset_settings_caches
from tests.test_memory_retention_batches import MODES, _configure

KEY = "memoryAccessWriteDaily"
MORNING = "2026-03-10T08:00:00.000Z"
EVENING = "2026-03-10T23:59:59.999Z"
NEXT_DAY = "2026-03-11T00:00:00.000Z"
OLD = "2020-01-01T00:00:00.000Z"


@pytest.fixture(autouse=True)
def _default_access_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (
        "MEMORY_ACCESS_WRITE_DAILY",
        "MEMORY_ACCESS_WEIGHT",
        "MEMORY_DECAY_ACCESS_GRACE_DAYS",
        "MEMORY_CANDIDATE_SCORER_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
    reset_settings_caches()
    yield
    reset_settings_caches()


def _env(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    reset_settings_caches()


def _daily(monkeypatch: pytest.MonkeyPatch, on: bool = True) -> None:
    _env(monkeypatch, "MEMORY_ACCESS_WRITE_DAILY", "true" if on else "false")


def _row(content: str, **extra: Any) -> SessionMemory:
    values: dict[str, Any] = {"userId": "a", "project": "/p", "ts": OLD, "tier": "working"} | extra
    return SessionMemory(role="user", content=content, enrichedAt=OLD, **values)


async def _add(*rows: SessionMemory) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()
        return [row.id for row in rows]


async def _stamps(ids: list[int]) -> list[tuple[int, str | None]]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(
            select(SessionMemory).where(SessionMemory.id.in_(ids)).order_by(SessionMemory.id)
        )
        return [(row.accessCount, row.lastAccessedAt) for row in rows]


async def _write(ids: list[int], stamp: str) -> None:
    await access_write.write_access(get_memory_sessionmaker(), memory_ids=ids, stamp_iso=stamp)


@pytest.fixture
def statements(db_engine) -> Iterator[list[str]]:
    seen: list[str] = []

    def capture(_conn, _cursor, statement, _parameters, _context, _executemany) -> None:
        if "session_memory" in statement.lower():
            seen.append(statement.split()[0].upper())

    event.listen(db_engine.sync_engine, "before_cursor_execute", capture)
    yield seen
    event.remove(db_engine.sync_engine, "before_cursor_execute", capture)


class _NoSession:
    def __call__(self) -> Any:
        raise AssertionError("the call opened a session")


class _Sessions:
    """The memory sessionmaker, with a count of the sessions that it opened."""

    def __init__(self) -> None:
        self.opened = 0

    def __call__(self) -> AsyncSession:
        self.opened += 1
        return get_memory_sessionmaker()()


async def test_one_call_writes_more_rows_than_one_slice(db_engine, monkeypatch) -> None:
    _daily(monkeypatch)
    ids = await _add(*(_row(f"row {n}") for n in range(2 * access_stamp._SLICE + 1)))

    await _write(ids, MORNING)

    assert await _stamps(ids) == [(1, MORNING)] * len(ids)


# ─── the two recall paths ───────────────────────────────────────────


async def _proxy_recall(monkeypatch: pytest.MonkeyPatch, ids: list[int], now: str) -> None:
    m = recall_injection
    scope = m._RecallScope(
        "/p", "/p", ProjectInjectScope(frozenset(), frozenset()), "a", False, None, {}
    )
    rows = [{"id": i, "content": "m", "tier": "episodic", "rerankScore": 1.0} for i in ids]
    monkeypatch.setattr(m, "now_iso", lambda: now)
    monkeypatch.setattr(m, "memory_injection_enabled", lambda: True)
    monkeypatch.setattr(m, "_memory_opt_in", lambda request: True)
    monkeypatch.setattr(m, "_project_memory_enabled", AsyncMock(return_value=True))
    monkeypatch.setattr(m, "_recall_scope", AsyncMock(return_value=scope))
    monkeypatch.setattr(m, "_ledger_context", lambda **kwargs: None)
    monkeypatch.setattr(m, "loop_reading_enabled", lambda: False)
    monkeypatch.setattr(m, "mechanism_note_armed", lambda: False)
    monkeypatch.setattr(m, "recall", AsyncMock(return_value=rows))
    monkeypatch.setattr(m, "effective_recall_config_fingerprint", lambda: "test")
    monkeypatch.setattr(m, "effective_injection_max_chars", lambda: 1000)
    monkeypatch.setattr(
        m,
        "build_recalled_memory_block_with_ids",
        lambda rows, now, query=None, pack_order=False: SimpleNamespace(
            text="recalled", rendered_ids=list(ids), rendered_chars=[1] * len(ids)
        ),
    )
    monkeypatch.setattr(injection_event, "record", AsyncMock(return_value=1))
    monkeypatch.setattr(m.low_confidence_alert, "maybe_alert_low_confidence", AsyncMock())
    try:
        await m._build_recalled_memory(
            Request({"type": "http"}),
            lambda: "remember work",
            "a",
            "/p",
            attribution_session_id="s",
        )
        await m.drain_pending_writes()
    finally:
        m._reset_state()


async def _mcp_recall(_monkeypatch: pytest.MonkeyPatch, ids: list[int], now: str) -> None:
    await _persist_mcp_recall(
        user_id="a",
        session_id=None,
        project="/p",
        rows=[{"id": i, "tier": "episodic"} for i in ids],
        rendered_ids=ids,
        rendered_chars=[1] * len(ids),
        block_chars=1,
        stamp_iso=now,
    )


PATHS = [_proxy_recall, _mcp_recall]


@pytest.mark.parametrize("path", PATHS)
async def test_with_the_setting_off_record_access_gets_the_same_call(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch, path
) -> None:
    access = AsyncMock()
    monkeypatch.setattr(session_memory, "record_access", access)
    ids = await _add(_row("one"), _row("two"))

    await path(monkeypatch, ids, MORNING)
    await path(monkeypatch, ids, EVENING)

    sm = get_memory_sessionmaker()
    assert access.await_args_list == [
        call(sm, memory_ids=ids, stamp_iso=MORNING),
        call(sm, memory_ids=ids, stamp_iso=EVENING),
    ]
    assert await _stamps(ids) == [(0, None)] * 2


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("daily", [False, True])
async def test_two_recalls_of_one_day_write_once_only_in_daily_mode(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch, path, daily: bool
) -> None:
    _daily(monkeypatch, daily)
    ids = await _add(_row("one"))

    await path(monkeypatch, ids, MORNING)
    await path(monkeypatch, ids, EVENING)

    assert await _stamps(ids) == [(1, MORNING) if daily else (2, EVENING)]


# ─── the daily write ────────────────────────────────────────────────


async def test_the_next_day_writes_again(db_engine, monkeypatch: pytest.MonkeyPatch) -> None:
    _daily(monkeypatch)
    ids = await _add(_row("one"), _row("two", accessCount=4, lastAccessedAt=OLD))

    await _write(ids, MORNING)
    await _write(ids, EVENING)
    assert await _stamps(ids) == [(1, MORNING), (5, MORNING)]

    await _write(ids, NEXT_DAY)
    assert await _stamps(ids) == [(2, NEXT_DAY), (6, NEXT_DAY)]


async def test_a_second_process_reads_and_does_not_write(
    db_engine, monkeypatch: pytest.MonkeyPatch, statements: list[str]
) -> None:
    _daily(monkeypatch)
    ids = await _add(_row("one"), _row("two"))
    await _write(ids, MORNING)
    access_write.reset_for_testing()
    statements.clear()

    await _write(ids, EVENING)
    await _write(ids, EVENING)

    assert statements == ["SELECT"]
    assert await _stamps(ids) == [(1, MORNING)] * 2


async def test_a_known_row_opens_no_session(db_engine, monkeypatch: pytest.MonkeyPatch) -> None:
    _daily(monkeypatch)
    known, new = await _add(_row("known"), _row("new"))
    await _write([known], MORNING)

    await access_write.write_access(_NoSession(), memory_ids=[known, known], stamp_iso=EVENING)
    await access_write.write_access(_NoSession(), memory_ids=[], stamp_iso=EVENING)
    await _write([known, new], EVENING)

    assert await _stamps([known, new]) == [(1, MORNING), (1, EVENING)]


async def test_the_update_keeps_the_day_guard_when_the_read_is_out_of_date(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process can stamp a row between the read and the update."""
    _daily(monkeypatch)
    monkeypatch.setattr(access_write, "ids_stamped_since", AsyncMock(return_value=set()))
    ids = await _add(_row("stamped", accessCount=3, lastAccessedAt=MORNING))

    await _write(ids, EVENING)

    assert await _stamps(ids) == [(3, MORNING)]


async def test_two_concurrent_calls_count_a_row_once(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    _daily(monkeypatch)
    ids = await _add(_row("one"), _row("two"))

    await asyncio.gather(_write(ids, MORNING), _write(ids, MORNING))

    assert await _stamps(ids) == [(1, MORNING)] * 2


async def test_a_row_that_the_update_did_not_write_is_not_remembered(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A skipped row and an erased row look the same: the update returns no id for them."""
    _daily(monkeypatch)
    sessions = _Sessions()

    for _ in range(2):
        await access_write.write_access(sessions, memory_ids=[999], stamp_iso=MORNING)

    assert sessions.opened == 2


async def test_a_failed_commit_remembers_nothing(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _daily(monkeypatch)
    ids = await _add(_row("one"))
    with monkeypatch.context() as patch:
        patch.setattr(AsyncSession, "commit", AsyncMock(side_effect=RuntimeError("lost")))
        with pytest.raises(RuntimeError):
            await _write(ids, MORNING)

    await _write(ids, EVENING)

    assert await _stamps(ids) == [(1, EVENING)]


async def test_a_write_of_the_next_day_during_a_write_gets_no_ids_of_this_day(
    db_engine_concurrent, monkeypatch: pytest.MonkeyPatch
) -> None:
    _daily(monkeypatch)
    first, second = await _add(_row("first"), _row("second"))
    read = access_write.ids_stamped_since

    async def read_after_midnight(session: AsyncSession, ids: list[int], **kwargs: Any) -> set[int]:
        monkeypatch.setattr(access_write, "ids_stamped_since", read)
        await _write([second], NEXT_DAY)
        return await read(session, ids, **kwargs)

    monkeypatch.setattr(access_write, "ids_stamped_since", read_after_midnight)
    await _write([first], EVENING)
    await _write([first], NEXT_DAY)

    assert await _stamps([first, second]) == [(2, NEXT_DAY), (1, NEXT_DAY)]


async def test_the_process_memory_has_a_size_limit(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _daily(monkeypatch)
    monkeypatch.setattr(access_write, "_MAX_KNOWN_IDS", 2)
    ids = await _add(_row("one"), _row("two"), _row("three"))
    for memory_id in ids:
        await _write([memory_id], MORNING)

    assert access_write._known == {ids[2]}
    await _write(ids, EVENING)
    assert await _stamps(ids) == [(1, MORNING)] * 3


@pytest.mark.parametrize("stamp", [EVENING, NEXT_DAY])
@pytest.mark.parametrize("daily", [False, True])
async def test_an_erased_row_does_not_come_back(
    db_engine, monkeypatch: pytest.MonkeyPatch, daily: bool, stamp: str
) -> None:
    _daily(monkeypatch, daily)
    ids = await _add(_row("erased"))
    await _write(ids, MORNING)
    await purge.delete_by_user(get_memory_sessionmaker(), "a")

    await _write([*ids, 999], stamp)

    async with get_memory_sessionmaker()() as session:
        assert list(await session.scalars(select(SessionMemory.id))) == []


@pytest.mark.parametrize(
    ("name", "value"),
    [("MEMORY_ACCESS_WEIGHT", "0.01"), ("MEMORY_CANDIDATE_SCORER_PROVIDER", "fake")],
)
async def test_a_reader_that_needs_exact_values_gets_a_write_for_each_call(
    db_engine, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    _daily(monkeypatch)
    _env(monkeypatch, name, value)
    ids = await _add(_row("one"))

    await _write(ids, MORNING)
    await _write(ids, EVENING)

    assert not access_mode.daily_access_write_in_effect()
    assert await _stamps(ids) == [(2, EVENING)]


# ─── each reader, with both write modes ─────────────────────────────


@pytest.mark.parametrize("weight", ["0.0", "0.5"])
async def test_the_access_term_of_the_ranking_gives_the_same_scores(
    db_engine, monkeypatch: pytest.MonkeyPatch, weight: str
) -> None:
    _env(monkeypatch, "MEMORY_ACCESS_WEIGHT", weight)
    history = [(0, "2026-03-08T10:00:00.000Z"), (0, MORNING), (0, EVENING), (1, MORNING)]
    scores = []
    for daily in (False, True):
        _daily(monkeypatch, daily)
        access_write.reset_for_testing()
        ids = await _add(_row("often"), _row("once"), _row("never"))
        for index, stamp in history:
            await _write([ids[index]], stamp)
        rows = [
            {"id": n, "ts": OLD, "score": 0.5, "accessCount": count, "lastAccessedAt": last}
            for n, (count, last) in enumerate(await _stamps(ids))
        ]
        ranked = apply_time_aware(
            rows,
            now=NEXT_DAY,
            recency_weight=0.0,
            access_weight=access_mode.effective_access_weight(),
        )
        scores.append([(row["id"], row["score"]) for row in ranked])

    assert scores[0] == scores[1]
    assert len({score for _id, score in scores[0]}) == (1 if weight == "0.0" else 3)


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def _freeze(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return now

    monkeypatch.setattr(access_mode, "datetime", Clock)


def _histories(rng: random.Random, now: datetime, cutoff: datetime) -> list[list[datetime]]:
    """Access times of each row around *cutoff*. The first rows sit on the edges."""
    day = cutoff.replace(hour=0, minute=0, second=0, microsecond=0)
    ms = timedelta(milliseconds=1)
    edges = [[], [cutoff], [cutoff - ms], [day], [day - ms], [cutoff - timedelta(days=1) - ms]]
    edges += [[day, cutoff], [day, cutoff - ms]]
    earliest, latest = -3 * 86_400, int((now - cutoff).total_seconds())
    pool = [
        cutoff + timedelta(seconds=rng.randint(earliest, upper))
        for upper in (0, latest)
        for _ in range(6)
    ]
    return edges + [rng.sample(pool, rng.randint(1, 4)) for _ in range(24)]


async def _replay(ids: list[int], histories: list[list[datetime]]) -> None:
    """Write the accesses in time order. Rows with the same access time share one call."""
    rows_at: defaultdict[datetime, list[int]] = defaultdict(list)
    for memory_id, history in zip(ids, histories, strict=True):
        for moment in history:
            rows_at[moment].append(memory_id)
    for moment in sorted(rows_at):
        await _write(rows_at[moment], _iso(moment))


def _check_kept(
    histories: list[list[datetime]], cutoff: datetime, exact: set[int], daily: set[int]
) -> None:
    last = {n: max(history) for n, history in enumerate(histories) if history}
    assert exact == {n for n, moment in last.items() if moment >= cutoff}
    # A daily stamp is on the day of the last access, so the day decides.
    assert daily == {n for n, moment in last.items() if moment.date() >= cutoff.date()}
    assert exact <= daily
    assert not {n for n in daily if last[n] < cutoff - timedelta(days=1)}


async def _run_both_modes(
    monkeypatch: pytest.MonkeyPatch, grace: timedelta, run_reader: Any, rounds: int
) -> int:
    """Run *run_reader* on equal rows with exact stamps and with daily stamps, at random times.
    Return the number of rows that only the daily mode keeps."""
    rng = random.Random(20_260_310)
    extra = 0
    for _ in range(rounds):
        now = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(
            milliseconds=rng.randint(0, 365 * 86_400_000)
        )
        _freeze(monkeypatch, now)
        cutoff = (now - grace).replace(microsecond=0)  # The stored format of a cutoff drops them.
        histories = _histories(rng, now, cutoff)
        kept = []
        for daily in (False, True):
            _daily(monkeypatch, daily)
            access_write.reset_for_testing()
            kept.append(await run_reader(histories))
        _check_kept(histories, cutoff, *kept)
        extra += len(kept[1] - kept[0])
    return extra


async def _decay_reader(histories: list[list[datetime]]) -> set[int]:
    async with get_memory_sessionmaker()() as session:
        await session.execute(delete(SessionMemory))
        await session.commit()
    ids = await _add(
        *(_row(str(n), tier="semantic", confidence=0.9) for n in range(len(histories)))
    )
    await _replay(ids, histories)

    await consolidation.decay_derived_memories(get_memory_sessionmaker())

    async with get_memory_sessionmaker()() as session:
        kept = await session.scalars(
            select(SessionMemory.content).where(SessionMemory.lastDecayedAt.is_(None))
        )
        return {int(content) for content in kept}


async def test_the_decay_keeps_each_row_that_exact_stamps_keep(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra = await _run_both_modes(monkeypatch, timedelta(days=14), _decay_reader, rounds=3)

    assert extra > 0


@pytest.mark.parametrize("mode", MODES)
async def test_the_sweep_keeps_each_row_that_exact_stamps_keep(
    db_engine, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    await _configure(mode)

    async def sweep_reader(histories: list[list[datetime]]) -> set[int]:
        async with get_memory_sessionmaker()() as session:
            await session.execute(delete(SessionMemory))
            await session.commit()
        ids = await _add(*(_row(str(n)) for n in range(len(histories))))
        # The row of today starts a new active day, so the older day can expire.
        await _add(_row("today", ts=_iso(datetime.now(UTC))))
        await _replay(ids, histories)

        await enrichment.run_memory_sweep(get_memory_sessionmaker())

        async with get_memory_sessionmaker()() as session:
            kept = await session.scalars(select(SessionMemory.content))
            return {int(content) for content in kept if content != "today"}

    extra = await _run_both_modes(monkeypatch, timedelta(days=1), sweep_reader, rounds=2)

    assert extra > 0


@pytest.mark.parametrize("daily", [False, True])
async def test_the_creation_date_cutoff_of_the_calendar_sweep_does_not_move(
    db_engine, monkeypatch: pytest.MonkeyPatch, daily: bool
) -> None:
    now = datetime(2025, 6, 10, 18, 0, tzinfo=UTC)
    _freeze(monkeypatch, now)
    _daily(monkeypatch, daily)
    await _configure("calendar-days")
    cutoff = now - timedelta(days=1)
    await _add(
        _row("before", ts=_iso(cutoff - timedelta(seconds=1))),
        _row("after", ts=_iso(cutoff + timedelta(seconds=1))),
    )

    await enrichment.run_memory_sweep(get_memory_sessionmaker())

    async with get_memory_sessionmaker()() as session:
        assert list(await session.scalars(select(SessionMemory.content))) == ["after"]


def test_the_grace_cutoff_moves_only_in_daily_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    _freeze(monkeypatch, datetime(2025, 6, 10, 18, 30, 1, 5_000, tzinfo=UTC))
    exact = "2025-06-08T18:30:01.000Z"

    assert access_mode.access_grace_cutoffs(2) == (exact, exact)
    _daily(monkeypatch)
    assert access_mode.access_grace_cutoffs(2) == (exact, "2025-06-08T00:00:00.000Z")


# ─── the setting ────────────────────────────────────────────────────


def test_the_setting_is_a_tri_state_knob_with_the_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert KNOBS_BY_KEY[KEY].tri_state
    assert KNOBS_BY_KEY[KEY].env_var == "MEMORY_ACCESS_WRITE_DAILY"
    assert MEMORY_KNOB_DEFAULTS[KEY] is None
    assert access_mode.access_write_daily_enabled() is False
    _daily(monkeypatch)
    assert access_mode.access_write_daily_enabled() is True


async def test_a_stored_value_wins_over_the_env_value(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _daily(monkeypatch)
    await knob_store.set_knobs({KEY: False})

    assert access_mode.access_write_daily_enabled() is False
    view = settings_view.memory_settings_view(knob_store.knob_snapshot())
    assert view[KEY] is False
    assert view["settingStatus"][KEY] == {"effective": False, "inherited": False}


@pytest.mark.parametrize(
    ("daily", "name", "value", "exit_key"),
    [
        (True, "MEMORY_ACCESS_WEIGHT", "0.5", "memoryAccessWeight"),
        (True, "MEMORY_CANDIDATE_SCORER_PROVIDER", "fake", "MEMORY_CANDIDATE_SCORER_PROVIDER"),
        (True, "MEMORY_ACCESS_WEIGHT", "0.0", None),
        (False, "MEMORY_ACCESS_WEIGHT", "0.5", None),
    ],
)
def test_the_settings_view_says_why_the_daily_write_cannot_act(
    monkeypatch: pytest.MonkeyPatch, daily: bool, name: str, value: str, exit_key: str | None
) -> None:
    _daily(monkeypatch, daily)
    _env(monkeypatch, name, value)

    view = settings_view.memory_settings_view({})

    status = view["settingStatus"][KEY]
    assert view[KEY] is daily and status["effective"] is daily
    assert status.get("inertExit") == exit_key
    assert ("inertReason" in status) is (exit_key is not None)
