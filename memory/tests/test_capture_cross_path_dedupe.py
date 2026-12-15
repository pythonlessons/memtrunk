"""One conversation turn that reaches the inbox from two paths is stored once.

The proxy path writes the key ``rt:<hash>``. The hook path writes the key ``imp:<id>``. The two
keys never match, so the unique key cannot see that both rows hold one turn. The twin check at the
two live write paths finds the twin by user, session, role, content and time. First arrival wins.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select

from memtrunk_memory import mcp_server
from memtrunk_memory._facade.capture import capture_turns
from memtrunk_memory.ingestion.direct_ingest import execute_service_ingest
from memtrunk_memory.repositories import capture_inbox
from memtrunk_memory.shared.capture import CaptureTurn
from memtrunk_memory.shared.memory_service_wire import IngestServiceRequest
from memtrunk_memory.shared.models import MemoryCaptureTurn
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.capture_support import insert_capture_turns

USER = "u1"
SESSION = "s1"
PROJECT = "/work/proj"
T0 = "2026-01-01T10:00:00.000Z"
SAID = "please rename the helper to parse_ts"


def at(seconds: float, base: str = T0) -> str:
    moment = datetime.fromisoformat(base) + timedelta(seconds=seconds)
    return f"{moment:%Y-%m-%dT%H:%M:%S}.{moment.microsecond // 1000:03d}Z"


async def hook(
    content: str = SAID,
    *,
    user: str = USER,
    session: str | None = SESSION,
    role: str = "user",
    ts: str = T0,
    turn_id: str = "t1",
) -> Any:
    request = IngestServiceRequest(
        user_id=user,
        project=PROJECT,
        session_id=session,
        turns=[{"role": role, "content": content, "ts": ts, "turn_id": turn_id}],
        check_capture_consent=False,
    )
    return await execute_service_ingest(request)


def live_turn(
    content: str = SAID,
    *,
    key: str | None = None,
    user: str = USER,
    session: str | None = SESSION,
    role: str = "user",
    ts: str = T0,
) -> CaptureTurn:
    return CaptureTurn(
        capture_key=key or f"rt:{uuid4().hex}",
        ts=ts,
        user_id=user,
        role=role,
        content=content,
        project=PROJECT,
        session_id=session,
        session_kind="interactive",
        origin_class="owner",
    )


async def proxy(content: str = SAID, **fields: Any) -> Any:
    return await capture_turns([live_turn(content, **fields)])


async def stored() -> list[dict[str, Any]]:
    columns = [attr.key for attr in MemoryCaptureTurn.__mapper__.column_attrs]
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(select(MemoryCaptureTurn).order_by(MemoryCaptureTurn.id))
        return [{name: getattr(row, name) for name in columns} for row in rows]


def families(rows: list[dict[str, Any]]) -> list[str]:
    return [row["captureKey"].split(":", 1)[0] for row in rows]


async def test_a_hook_turn_then_its_proxy_twin_is_stored_once_as_the_hook_row(db_engine) -> None:
    await hook()
    result = await proxy(ts=at(5))
    assert (result.accepted, result.duplicates, result.rejected) == (0, 1, 0)
    assert families(await stored()) == ["imp"]


async def test_a_proxy_turn_then_its_hook_twin_is_stored_once_as_the_proxy_row(db_engine) -> None:
    await proxy()
    result = await hook(ts=at(5))
    assert (result.ingested_turns, result.skipped_duplicates) == (0, 1)
    assert families(await stored()) == ["rt"]


async def test_the_mcp_tool_drops_the_twin_of_a_proxy_row(db_engine) -> None:
    await proxy()
    status, reply = await mcp_server.handle_payload(
        mcp_server.mcp_actor(USER),
        "key-1",
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_capture_turn",
                "arguments": {
                    "session_id": SESSION,
                    "project": PROJECT,
                    "turns": [{"role": "user", "content": SAID, "ts": at(5), "turn_id": "t1"}],
                },
            },
        },
    )
    assert status == 200 and reply["result"]["isError"] is False, reply
    assert families(await stored()) == ["rt"]


async def test_the_facade_drops_the_twin_of_a_hook_row(db_engine) -> None:
    await hook()
    await capture_turns([live_turn(ts=at(5)), live_turn("another sentence", ts=at(5))])
    rows = await stored()
    assert families(rows) == ["imp", "rt"]
    assert rows[1]["content"] == "another sentence"


@pytest.mark.parametrize("hook_first", [True, False])
async def test_different_content_is_two_rows(db_engine, hook_first: bool) -> None:
    first, second = (hook, proxy) if hook_first else (proxy, hook)
    await first(SAID)
    await second("please rename the helper to parse_time", ts=at(5))
    assert len(await stored()) == 2


async def test_a_reused_turn_id_in_two_sessions_stays_two_rows(db_engine) -> None:
    await hook(session="A", turn_id="t1")
    await hook(session="B", turn_id="t1")
    assert len(await stored()) == 2


async def test_a_proxy_twin_in_one_session_never_drops_the_hook_turn_of_another(db_engine) -> None:
    await proxy(session="A")
    await hook(session="B", turn_id="t1", ts=at(5))
    assert families(await stored()) == ["rt", "imp"]


@pytest.mark.parametrize(
    ("seconds", "expected"), [(119, 1), (120, 1), (121, 2), (-120, 1), (-121, 2)]
)
async def test_the_window_is_120_seconds_either_way(db_engine, seconds: int, expected: int) -> None:
    await hook()
    await proxy(ts=at(seconds))
    assert len(await stored()) == expected


@pytest.mark.parametrize("field", ["role", "user"])
async def test_a_different_role_or_user_is_two_rows(db_engine, field: str) -> None:
    await hook()
    await proxy(ts=at(5), **{"role": "assistant"} if field == "role" else {"user": "u2"})
    assert len(await stored()) == 2


async def test_a_different_user_is_two_rows_in_the_other_direction(db_engine) -> None:
    await proxy(user="u2")
    await hook(ts=at(5))
    assert len(await stored()) == 2


async def test_rows_that_existed_before_are_never_changed(db_engine) -> None:
    await hook()
    await proxy("an older proxy sentence", ts=at(-3000))
    before = await stored()
    await proxy(ts=at(5))
    await hook("an older proxy sentence", ts=at(-2995), turn_id="t9")
    await hook("a new sentence", ts=at(9), turn_id="t2")
    after = await stored()
    assert after[: len(before)] == before
    assert [row["content"] for row in after[len(before) :]] == ["a new sentence"]


async def test_a_hook_replay_is_still_deduped_by_its_key(db_engine) -> None:
    await hook()
    replay = await hook()
    assert (replay.ingested_turns, replay.skipped_duplicates) == (0, 1)
    assert len(await stored()) == 1


async def test_a_live_replay_is_still_deduped_by_its_key(db_engine) -> None:
    await proxy(key="rt:fixed")
    replay = await proxy(key="rt:fixed")
    assert (replay.accepted, replay.duplicates) == (0, 1)
    assert len(await stored()) == 1


async def test_two_live_turns_with_the_same_content_and_different_keys_stay_two_rows(
    db_engine,
) -> None:
    await proxy()
    await proxy(ts=at(5))
    assert families(await stored()) == ["rt", "rt"]


async def test_insert_turns_called_directly_never_runs_the_twin_check(db_engine) -> None:
    await proxy()
    async with get_memory_sessionmaker()() as session, session.begin():
        inserted = await capture_inbox.insert_turns(
            session, [live_turn(key="imp:ingest:s1:t1", ts=at(5))]
        )
    assert inserted == 1
    assert families(await stored()) == ["rt", "imp"]


@pytest.mark.parametrize("empty", [None, ""])
async def test_an_empty_session_never_matches(db_engine, empty: str | None) -> None:
    await hook(session=empty)
    await proxy(session=empty, ts=at(5))
    assert len(await stored()) == 2


async def test_a_proxy_row_without_a_session_never_matches_a_hook_row_of_a_session(
    db_engine,
) -> None:
    await proxy(session=None)
    await hook(ts=at(5))
    assert len(await stored()) == 2


async def test_content_that_differs_only_in_spacing_is_a_twin(db_engine) -> None:
    await hook("fix the bug now")
    await proxy("  fix  the\tbug\n\nnow \n", ts=at(5))
    assert families(await stored()) == ["imp"]


@pytest.mark.parametrize(
    "ts",
    [
        "2026-01-01T10:00:05Z",
        "2026-01-01T10:00:05+00:00",
        "2026-01-01T10:00:05.123456+00:00",
        "2026-01-01T10:00:05.1Z",
        "2026-01-01T10:00:05",
        "2026-01-01T12:00:05+02:00",
    ],
)
async def test_the_proxy_timestamp_may_use_any_iso_form(db_engine, ts: str) -> None:
    await hook()
    await proxy(ts=ts)
    assert families(await stored()) == ["imp"]


async def test_the_stored_timestamp_of_a_proxy_row_may_use_any_iso_form(db_engine) -> None:
    await proxy(ts="2026-01-01T10:00:00.123456+00:00")
    await hook(ts=at(5))
    assert families(await stored()) == ["rt"]


@pytest.mark.parametrize("bad", ["not a time", "2026-13-45", "10:00"])
async def test_an_unparsable_timestamp_never_matches(db_engine, bad: str) -> None:
    await proxy(ts=bad)
    await hook(ts=at(5))
    assert len(await stored()) == 2


async def test_only_the_newest_200_rows_of_a_role_are_read(db_engine) -> None:
    rows = [
        {
            "captureKey": f"rt:{n}",
            "userId": USER,
            "sessionId": SESSION,
            "role": "user",
            "project": PROJECT,
            "content": SAID if n == 0 else f"filler {n}",
            "ts": at(0 if n == 0 else 1000 + n),
        }
        for n in range(capture_inbox.CANDIDATE_ROWS + 1)
    ]
    async with get_memory_sessionmaker()() as session, session.begin():
        await insert_capture_turns(session, rows)
    await hook(ts=at(5))
    assert len(await stored()) == capture_inbox.CANDIDATE_ROWS + 2


async def test_a_failed_twin_check_stores_the_turn_as_before_and_logs_no_content(
    db_engine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    await proxy()

    async def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError(f"cannot read {SAID}")

    monkeypatch.setattr(capture_inbox, "_recent_rows", boom)
    with caplog.at_level(logging.INFO):
        result = await hook(ts=at(5))
    assert result.ingested_turns == 1
    assert families(await stored()) == ["rt", "imp"]
    warned = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("twin check failed" in line for line in warned)
    assert SAID not in caplog.text


async def test_a_failed_twin_check_stores_the_live_turn_too(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await hook()

    async def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("down")

    monkeypatch.setattr(capture_inbox, "_recent_rows", boom)
    result = await proxy(ts=at(5))
    assert result.accepted == 1
    assert families(await stored()) == ["imp", "rt"]


async def test_the_drop_is_logged_once_with_the_count_and_no_content(
    db_engine, caplog: pytest.LogCaptureFixture
) -> None:
    await hook("first sentence", turn_id="t1")
    await hook("second sentence", turn_id="t2", ts=at(1))
    with caplog.at_level(logging.INFO):
        await capture_turns(
            [live_turn("first sentence", ts=at(5)), live_turn("second sentence", ts=at(6))]
        )
    lines = [r.getMessage() for r in caplog.records if "cross-path" in r.getMessage()]
    assert len(lines) == 1
    assert (
        "dropped 2" in lines[0]
        and f"user_id={USER}" in lines[0]
        and f"session_id={SESSION}" in lines[0]
    )
    assert "sentence" not in lines[0]


async def test_a_call_that_drops_nothing_logs_nothing(
    db_engine, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        await hook()
    assert not [r for r in caplog.records if "cross-path" in r.getMessage()]
