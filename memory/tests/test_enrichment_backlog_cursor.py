"""The backlog cursor of the enrichment tick (``memoryEnrichmentRescanMinutes``).

A wrong cursor loses memories with no error, so each rule of the cursor has a test that fails
without the rule. The last test compares a worker with the cursor and one without it over many
random steps.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import delete, event, func, select, update

from memtrunk_memory.admin import settings_view
from memtrunk_memory.clients.embedder_client import get_embedder, reset_models_for_testing
from memtrunk_memory.ingestion import backlog_cursor, enrichment
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import (
    MemoryDataMigration,
    MemoryPrincipalProject,
    SessionMemory,
    SessionMemoryChunk,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.capture_support import insert_capture_turns
from tests.settings_support import reset_settings_caches

_KEY = "memoryEnrichmentRescanMinutes"
_ENV = "MEMORY_ENRICHMENT_RESCAN_MINUTES"
_LONG = "a turn that is long enough to enrich"
_SHORT = "too short"
_OLD = "2026-01-01T00:00:00.000Z"
_STEP = backlog_cursor.SETTLE_SECONDS


class _Clock:
    def __init__(self) -> None:
        self.now = 10_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(backlog_cursor, "_clock", fake)
    return fake


@pytest.fixture(autouse=True)
def _worker(db_engine: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The cursor on, the fake embedder and no live lane. A lane test turns the lane on."""
    monkeypatch.setenv(_ENV, "1440")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setattr(enrichment, "effective_live_share_pct", lambda: 0)
    reset_settings_caches()
    reset_models_for_testing()
    yield
    reset_models_for_testing()
    reset_settings_caches()


def _recent() -> str:
    moment = datetime.now(UTC) - timedelta(seconds=5)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.000Z")


async def _turn(
    turn_id: int,
    *,
    content: str = _LONG,
    project: str | None = "/p",
    user: str = "u1",
    ts: str = _OLD,
    session_id: str = "s",
) -> int:
    row = {
        "id": turn_id,
        "ts": ts,
        "userId": user,
        "sessionId": session_id,
        "project": project,
        "role": "user",
        "content": content,
    }
    async with get_memory_sessionmaker()() as session:
        await insert_capture_turns(session, [row])
        await session.commit()
    return turn_id


async def _enrich(*turn_ids: int) -> None:
    async with get_memory_sessionmaker()() as session:
        for turn_id in turn_ids:
            session.add(
                SessionMemory(
                    sessionContentId=turn_id,
                    userId="u1",
                    ts=_OLD,
                    role="user",
                    content="m",
                    importance=0.5,
                    enrichedAt=_OLD,
                )
            )
        await session.commit()


async def _forget_memory(turn_id: int) -> None:
    """The one change that the cursor does not see: the memory row of an old turn is gone."""
    async with get_memory_sessionmaker()() as session:
        await session.execute(
            delete(SessionMemory).where(SessionMemory.sessionContentId == turn_id)
        )
        await session.commit()


async def _project(project: str, *, user: str = "u1", **flags: bool) -> None:
    values = {"enabled": False, "injectDisabled": False} | flags
    async with get_memory_sessionmaker()() as session:
        await session.merge(MemoryPrincipalProject(userId=user, project=project, **values))
        await session.commit()


async def _tick(batch: int = 100) -> set[int]:
    rows = await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=batch)
    assert rows is not None
    return {row["id"] for row in rows}


async def _settle(clock: _Clock) -> set[int]:
    """Two ticks, five minutes apart, so that the cursor can reach the highest id of the first."""
    await _tick()
    clock.now += _STEP
    return await _tick()


def _cursor() -> int:
    return backlog_cursor._state.after_id


@contextmanager
def _statements(engine: Any) -> Iterator[list[str]]:
    seen: list[str] = []

    def record(_conn, _cursor_, statement, *_args) -> None:
        seen.append(" ".join(statement.split()))

    event.listen(engine.sync_engine, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", record)


# The statements of a default tick before the cursor existed, captured from that code.
_NOT_ARCHIVED = (
    "NOT (EXISTS (SELECT session_memory_archive.id FROM session_memory_archive "
    'WHERE session_memory_archive."sessionContentId" = memory_capture_turn.id))'
)
_FLOOR_SQL = (
    "CASE WHEN (length(CAST(memory_capture_turn.content AS BLOB)) >= ?) THEN ? "
    "ELSE length(memory_capture_turn.content) END >= ?"
)
_SCOPES_SQL = (
    'SELECT memory_principal_project."userId", memory_principal_project.project, '
    'memory_principal_project.enabled, memory_principal_project."injectDisabled" '
    "FROM memory_principal_project WHERE memory_principal_project.enabled IS 1 "
    'OR memory_principal_project."injectDisabled" IS 1'
)
_PAIRS_SQL = (
    'SELECT DISTINCT memory_capture_turn."userId", memory_capture_turn.project '
    "FROM memory_capture_turn LEFT OUTER JOIN session_memory "
    'ON session_memory."sessionContentId" = memory_capture_turn.id '
    f"WHERE session_memory.id IS NULL AND {_NOT_ARCHIVED} "
    "AND memory_capture_turn.project IS NOT NULL "
    f'AND memory_capture_turn."userId" IN (?) AND {_FLOOR_SQL}'
)
_BACKLOG_SQL = (
    'SELECT memory_capture_turn.id, memory_capture_turn."captureKey", memory_capture_turn.ts, '
    'memory_capture_turn."userId", memory_capture_turn.project, '
    'memory_capture_turn."sessionId", memory_capture_turn."agentId", memory_capture_turn.role, '
    'memory_capture_turn.content, memory_capture_turn."toolUses", '
    'memory_capture_turn."sessionKind", memory_capture_turn."originClass", '
    'memory_capture_turn."correlationId", memory_capture_turn."retentionExempt" '
    "FROM memory_capture_turn LEFT OUTER JOIN session_memory "
    'ON session_memory."sessionContentId" = memory_capture_turn.id '
    f"WHERE session_memory.id IS NULL AND {_NOT_ARCHIVED} "
    'AND NOT (EXISTS (SELECT memory_principal_project."userId" FROM memory_principal_project '
    'WHERE memory_principal_project."userId" = memory_capture_turn."userId" '
    "AND memory_principal_project.project = memory_capture_turn.project "
    f'AND memory_principal_project."injectDisabled" IS 1)) AND {_FLOOR_SQL} '
    "AND (memory_capture_turn.project IS NULL OR NOT "
    '(memory_capture_turn."userId" = ? AND memory_capture_turn.project = ?)) '
    "ORDER BY memory_capture_turn.ts ASC, memory_capture_turn.id ASC LIMIT ? OFFSET ?"
)


async def test_the_default_adds_only_the_second_check_of_the_switches(
    db_engine: Any, monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    monkeypatch.delenv(_ENV)
    reset_settings_caches()
    await _project("/off", injectDisabled=True)
    await _turn(1, project="/off/sub")
    await _turn(2)

    for _ in range(2):
        with _statements(db_engine) as seen:
            assert await _tick() == {2}
        assert seen == [_SCOPES_SQL, _PAIRS_SQL, _BACKLOG_SQL, _SCOPES_SQL]
        clock.now += _STEP

    await _enrich(2)
    with _statements(db_engine) as seen:
        assert await _tick() == set()
    assert seen == [_SCOPES_SQL, _PAIRS_SQL, _BACKLOG_SQL]

    assert backlog_cursor._state == backlog_cursor._State()


async def test_an_idle_tick_reads_only_the_turns_above_the_cursor(
    db_engine: Any, clock: _Clock
) -> None:
    await _project("/off", injectDisabled=True)
    await _turn(1)
    await _turn(2, content=_SHORT)
    await _turn(3, project="/off/sub")
    await _enrich(1)
    assert await _settle(clock) == set()
    assert _cursor() == 3

    with _statements(db_engine) as seen:
        assert await _tick() == set()

    # One read for the rules and one for the pair scan. A tick with no row reads no more.
    assert seen.count(_SCOPES_SQL) == 2
    pairs, backlog = (sql for sql in seen if "FROM memory_capture_turn LEFT OUTER JOIN" in sql)
    assert "(memory_capture_turn.id > 3 OR memory_capture_turn.ts >= '" in pairs
    assert "AND memory_capture_turn.id > 3 ORDER BY" in backlog


async def test_the_cursor_waits_five_minutes_before_it_moves(clock: _Clock) -> None:
    await _turn(1, content=_SHORT)

    await _tick()
    clock.now += _STEP - 1
    await _tick()
    assert _cursor() == 0

    clock.now += 1
    await _tick()
    assert _cursor() == 1


async def test_a_new_turn_is_found_at_once_and_the_backlog_keeps_its_time_order(
    clock: _Clock,
) -> None:
    await _turn(1)
    await _enrich(1)
    await _settle(clock)
    await _turn(2, ts="2026-03-01T00:00:00.000Z")
    await _turn(3, ts="2020-01-01T00:00:00.000Z")

    assert await _tick() == {2, 3}
    assert await _tick(batch=1) == {3}


async def test_a_turn_that_failed_to_enrich_stays_selectable(clock: _Clock) -> None:
    await _turn(1)
    await _turn(2)
    await _turn(3)
    await _turn(4)
    await _enrich(1, 2, 4)

    await _settle(clock)

    for _ in range(3):
        clock.now += _STEP
        assert await _tick() == {3}
        assert _cursor() == 2


@pytest.mark.parametrize("top_content", [_SHORT, _LONG], ids=["no-hit", "first-hit"])
async def test_a_lower_id_that_commits_late_is_found(clock: _Clock, top_content: str) -> None:
    await _turn(100, content=top_content)
    await _tick()
    clock.now += 10
    await _tick()

    await _turn(90)
    clock.now += _STEP - 20

    assert 90 in await _tick()


async def test_the_rescan_time_clears_the_cursor(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_ENV, "30")
    reset_settings_caches()
    await _turn(1)
    await _enrich(1)
    await _settle(clock)
    await _forget_memory(1)

    # The documented case: the cursor passed the turn, so the tick does not see it yet.
    assert await _tick() == set()
    # The last full search is the second tick of _settle, so the rescan is due 30 minutes later.
    clock.now += 30 * 60 - 1
    assert await _tick() == set()
    clock.now += 1
    assert await _tick() == {1}


async def test_a_lower_content_floor_clears_the_cursor(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _turn(1, content=_SHORT)
    assert await _settle(clock) == set()
    assert _cursor() == 1

    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", "0")
    reset_settings_caches()

    assert await _tick() == {1}


async def test_a_project_that_is_switched_on_again_clears_the_cursor(clock: _Clock) -> None:
    await _project("/p", injectDisabled=True)
    await _turn(1)
    assert await _settle(clock) == set()
    assert _cursor() == 1

    await _project("/p")

    assert await _tick() == {1}


async def test_a_change_of_the_cascade_exclusions_clears_the_cursor(
    db_engine: Any, clock: _Clock
) -> None:
    await _turn(1, project="/root/sub")
    await _turn(2, content=_SHORT)
    await _enrich(1)
    await _settle(clock)

    await _project("/root", injectDisabled=True)
    with _statements(db_engine) as seen:
        await _tick()
    # A new exclusion starts the search at 0 again, in the same tick.
    assert [
        sql for sql in seen if "memory_capture_turn.id > 0 AND memory_capture_turn.id <=" in sql
    ]

    await _forget_memory(1)
    await _settle(clock)
    assert _cursor() == 2
    await _project("/root/sub", enabled=True)
    assert await _tick() == {1}


async def test_a_data_copy_clears_the_cursor(clock: _Clock) -> None:
    await _turn(1000, content=_SHORT)
    await _settle(clock)
    await _turn(500)
    assert await _tick() == set()

    record = {"sourceFingerprint": "a", "sourceHead": "h", "commandVersion": "1", "tables": {}}
    async with get_memory_sessionmaker()() as session:
        session.add(MemoryDataMigration(**record, verifiedAt="2026-01-01T00:00:00+00:00"))
        await session.commit()
    assert await _tick() == {500}

    await _enrich(500)
    await _settle(clock)
    await _turn(400)
    async with get_memory_sessionmaker()() as session:
        await session.execute(
            update(MemoryDataMigration).values(verifiedAt="2026-01-02T00:00:00+00:00")
        )
        await session.commit()
    assert await _tick() == {400}


async def _boom(*_args: Any, **_kwargs: Any) -> Any:
    raise TimeoutError("statement timeout")


@pytest.mark.parametrize(
    ("target", "name"),
    [
        (enrichment, "_cascade_disabled_pairs"),
        (session_memory, "get_unenriched_for_sessions"),
        (session_memory, "get_unenriched"),
    ],
    ids=["exclusions", "live-lane", "backlog"],
)
async def test_an_error_in_the_selection_clears_the_cursor(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch, target: Any, name: str
) -> None:
    monkeypatch.setattr(enrichment, "effective_live_share_pct", lambda: 50)
    await _turn(1)
    await _enrich(1)
    await _settle(clock)
    await _forget_memory(1)
    # The cursor moves only when the highest settled id is above it.
    await _turn(2, content=_SHORT)
    clock.now += _STEP
    await _tick()
    clock.now += _STEP
    assert _cursor() == 1

    with monkeypatch.context() as broken:
        broken.setattr(target, name, _boom)
        rows = await enrichment._select_batch_rows(get_memory_sessionmaker(), batch=10)

    # Only a failed live lane leaves the tick with a selection.
    assert (rows is None) == (name != "get_unenriched_for_sessions")
    assert await _tick() == {1}


async def test_the_setting_at_zero_drops_the_cursor(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _turn(1)
    await _enrich(1)
    await _settle(clock)
    await _forget_memory(1)

    monkeypatch.setenv(_ENV, "0")
    reset_settings_caches()
    await _tick()
    monkeypatch.setenv(_ENV, "1440")
    reset_settings_caches()

    assert await _tick() == {1}


async def test_a_switch_that_flips_back_during_the_search_loses_no_turn(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _turn(1)
    await _tick()
    clock.now += _STEP
    real = backlog_cursor.first_enrichable_turn_id

    async def off_during_the_search(*args: Any, **kwargs: Any) -> int | None:
        await _project("/p", injectDisabled=True)
        return await real(*args, **kwargs)

    with monkeypatch.context() as racing:
        racing.setattr(backlog_cursor, "first_enrichable_turn_id", off_during_the_search)
        await _tick()
    await _project("/p")

    assert _cursor() == 0
    assert await _tick() == {1}


async def test_the_pair_scan_covers_the_live_lane_below_the_cursor(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrichment, "effective_live_share_pct", lambda: 50)
    await _project("/off", injectDisabled=True)
    await _turn(1, project="/off/sub", ts=_recent(), session_id="live")
    await _enrich(1)
    await _settle(clock)
    assert _cursor() == 1
    await _forget_memory(1)

    assert await _tick() == set()


def _project_key(rng: random.Random) -> str:
    return rng.choice(["/p", "/root", "/root/sub", "/root/sub/deep", "/q"])


async def _without_cursor() -> set[int]:
    """What a worker with no cursor selects: the two legs with no start id."""
    sm = get_memory_sessionmaker()
    floor = enrichment.effective_min_content_chars()
    pairs = await enrichment._cascade_disabled_pairs(sm, min_content_chars=floor)
    rows = await session_memory.get_unenriched(
        sm, limit=10_000, exclude_pairs=pairs, min_content_chars=floor
    )
    return {row["id"] for row in rows}


async def test_random_steps_select_the_same_turns_with_and_without_the_cursor(
    clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(enrichment, "effective_live_share_pct", lambda: 50)
    rng = random.Random(4)
    next_id = 1
    late: dict[int, float] = {}
    forgotten: set[int] = set()
    cursors: set[int] = set()

    async def add(turn_id: int) -> None:
        await _turn(
            turn_id,
            content=rng.choice([_LONG, _LONG, _SHORT]),
            project=_project_key(rng),
            user=rng.choice(["u1", "u2"]),
            ts=rng.choice([_OLD, "2025-06-01T00:00:00.000Z", _recent()]),
            session_id=rng.choice(["s", "live"]),
        )

    for _step in range(150):
        action = rng.choices(
            ["add", "reserve", "enrich", "switch", "floor", "forget", "wait"],
            weights=[26, 8, 30, 10, 4, 3, 19],
        )[0]
        if action == "add":
            await add(next_id)
            next_id += 1
        elif action == "reserve":
            # A higher id commits first, as a slow transaction lets it.
            late[next_id] = clock.now
            await add(next_id + 1)
            next_id += 2
        elif action == "enrich" and (open_turns := sorted(await _without_cursor())):
            await _enrich(*open_turns[: rng.choice([1, 3, len(open_turns)])])
        elif action == "switch":
            await _project(
                _project_key(rng),
                user=rng.choice(["u1", "u2"]),
                enabled=rng.random() < 0.3,
                injectDisabled=rng.random() < 0.5,
            )
        elif action == "floor":
            monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", rng.choice(["0", "20"]))
            reset_settings_caches()
        elif action == "forget":
            async with get_memory_sessionmaker()() as session:
                top = await session.scalar(select(func.max(SessionMemory.sessionContentId)))
            if top:
                await _forget_memory(top)
                forgotten.add(top)
        else:
            clock.now += rng.randint(20, 200)
        # A reserved id commits within the five minutes that the cursor allows for it.
        for turn_id, reserved_at in list(late.items()):
            if clock.now - reserved_at > 90 or rng.random() < 0.15:
                await add(turn_id)
                del late[turn_id]

        with_cursor = await _tick(batch=10_000)
        without_cursor = await _without_cursor()

        assert with_cursor <= without_cursor, _step
        assert without_cursor - with_cursor <= forgotten, _step
        cursors.add(_cursor())

    assert len(cursors) > 5, "the cursor did not move, so the comparison proves nothing"


async def test_the_chunk_backfill_pauses_after_each_memory_that_it_splits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[int] = []
    chunks: list[int] = []

    async def pause() -> None:
        async with get_memory_sessionmaker()() as session:
            chunks.append(await session.scalar(select(func.count(SessionMemoryChunk.id))))
        pauses.append(1)

    beats: list[str] = []
    monkeypatch.setattr(enrichment, "_throttle_pause", pause)
    monkeypatch.setattr(enrichment, "touch_heartbeat", beats.append)
    monkeypatch.setenv("MEMORY_CHUNK_MIN_CONTENT_CHARS", "10")
    monkeypatch.setenv("MEMORY_CHUNK_TARGET_CHARS", "20")
    monkeypatch.setenv("MEMORY_CHUNK_OVERLAP_CHARS", "0")
    reset_settings_caches()
    knob_store._cache = {
        "memoryChunkMinContentChars": 10,
        "memoryChunkTargetChars": 20,
        "memoryChunkOverlapChars": 0,
    }
    knob_store._normalized_cache = None
    embedder = get_embedder()
    assert embedder is not None
    model = "fake-model"
    async with get_memory_sessionmaker()() as session:
        for turn_id in (1, 2):
            session.add(
                SessionMemory(
                    sessionContentId=turn_id,
                    userId="u1",
                    ts=_OLD,
                    role="user",
                    content="one two three four five six seven eight nine ten " * 3,
                    importance=0.5,
                    enrichedAt=_OLD,
                    embedding=[0.1] * 384,
                    embeddingModel=model,
                )
            )
        await session.commit()

    written = await enrichment._backfill_chunks(
        get_memory_sessionmaker(), embedder=embedder, model=model
    )

    assert written == 2
    assert len(pauses) == 2
    assert beats == [enrichment._WORKER_NAME] * 2
    # Each pause comes after the write of its memory.
    assert chunks[0] > 0 and chunks[1] > chunks[0]

    async def refused(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(enrichment, "_embed_chunk_texts", refused)
    async with get_memory_sessionmaker()() as session:
        await session.execute(delete(SessionMemoryChunk))
        await session.commit()
    pauses.clear()
    beats.clear()
    assert (
        await enrichment._backfill_chunks(get_memory_sessionmaker(), embedder=embedder, model=model)
        == 0
    )
    assert len(pauses) == 2
    assert beats == [enrichment._WORKER_NAME] * 2


@pytest.mark.parametrize(
    ("env", "stored", "effective"),
    [
        ("", None, 0),
        ("5", None, 5),
        ("5", 0, 0),
        ("", 30, 30),
        ("", 5000, 1440),
        ("9999", None, 1440),
    ],
)
async def test_the_setting_resolves_and_the_settings_view_reports_it(
    monkeypatch: pytest.MonkeyPatch, env: str, stored: int | None, effective: int
) -> None:
    monkeypatch.setenv(_ENV, env)
    reset_settings_caches()
    knob_store._cache = {} if stored is None else {_KEY: stored}
    knob_store._normalized_cache = None

    assert backlog_cursor.effective_rescan_minutes() == effective
    server = knob_store.knob_snapshot()
    assert settings_view.memory_settings_view(server)[_KEY] == effective
    assert settings_view.setting_status(server)[_KEY] == {
        "effective": effective,
        "inherited": stored is None,
    }
