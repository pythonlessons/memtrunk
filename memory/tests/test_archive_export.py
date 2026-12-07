"""The admin export of the archive: auth, gate, bounds, content rules and the abort and audit design."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from memtrunk_memory.admin import archive_export
from memtrunk_memory.admin.envelope import AdminStream, MemoryActor, MemoryAdminError
from memtrunk_memory.admin.registry import ADMIN_OPERATIONS, admin_stream
from memtrunk_memory.admin.wire import ArchiveExportBody
from memtrunk_memory.repositories import session_memory_archive
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import SessionMemoryArchive
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.zstd_codec import compress_text
from tests.service_support import AUTH, ServiceFactory
from tests.test_memory_archive_batch import _principal

OP = "archive.export"
_TS = "2026-01-01T00:00:00.000Z"


def _actor(**over: Any) -> MemoryActor:
    fields: dict[str, Any] = {
        "user_id": "admin-1",
        "role": "master_admin",
        "auth_enabled": True,
        "can_read_all": True,
        "is_master_admin": True,
        "read_only": False,
        "impersonating": False,
    }
    return MemoryActor(**{**fields, **over})


def _gate(value: object) -> None:
    knob_store._cache = {} if value is None else {"memoryArchiveExportEnabled": value}
    knob_store._normalized_cache = None


@pytest.fixture(autouse=True)
def _open_gate_and_free_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    _gate(True)
    monkeypatch.setattr(archive_export, "_flight_started", None)


def _row(memory_id: int, user_id: str = "a", *, text: str | None = "text", **extra: Any) -> Any:
    blob, codec, raw = compress_text(text) if text is not None else (None, None, None)
    fields = {
        "memoryId": memory_id,
        "userId": user_id,
        "project": "/p",
        "sessionId": "s1",
        "ts": _TS,
        "role": "user",
        "tier": "working",
        "contentZ": blob,
        "codec": codec,
        "rawBytes": raw,
        "archivedAt": "2026-02-01T00:00:00.000Z",
    }
    return SessionMemoryArchive(**{**fields, **extra})


async def _seed(*rows: SessionMemoryArchive) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()


async def _run(
    body: dict[str, Any] | None = None, actor: MemoryActor | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any], AdminStream]:
    stream = await admin_stream(OP, actor or _actor(), body=body or {})
    lines = [json.loads(chunk) async for chunk in stream.chunks]
    assert "_meta" in lines[-1] and not any("_meta" in line for line in lines[:-1])
    return lines[:-1], lines[-1]["_meta"], stream


def test_the_operation_is_a_master_admin_post_stream_with_a_gateway_route() -> None:
    op = ADMIN_OPERATIONS[OP]
    assert (op.kind, op.method, op.path) == ("stream", "post", "/v1/admin/archive/export")
    assert op.policy.name == "MASTER_ADMIN"
    assert op.request_model is ArchiveExportBody
    assert op.gateway_route == ("post", "/api/memory/archive/export")


@pytest.mark.parametrize(
    "actor",
    [
        {"role": "org_admin", "is_master_admin": False},
        {"role": "member", "can_read_all": False, "is_master_admin": False},
        {"read_only": True},
        {"impersonating": True, "impersonator_id": "root"},
    ],
)
async def test_only_a_master_admin_who_is_not_read_only_or_impersonating_may_export(
    db_engine, actor: dict[str, Any]
) -> None:
    await _seed(_row(1))
    with pytest.raises(MemoryAdminError) as info:
        await admin_stream(OP, _actor(**actor), body={})
    assert info.value.status_code == 403
    assert archive_export._flight_started is None


@pytest.mark.parametrize("value", [None, False, 1, "true"])
async def test_the_export_stays_closed_unless_the_gate_is_the_boolean_true(
    db_engine, value: object
) -> None:
    _gate(value)
    with pytest.raises(MemoryAdminError) as info:
        await admin_stream(OP, _actor(), body={})
    assert (info.value.status_code, info.value.detail) == (403, "Archive export is switched off")
    assert archive_export._flight_started is None


@pytest.mark.parametrize(
    "body",
    [
        {"pageSize": 0},
        {"pageSize": 501},
        {"maxRows": 0},
        {"maxRows": 200_001},
        {"userId": ""},
        {"archivedSince": "x"},
        {"unknown": 1},
    ],
)
async def test_a_body_outside_its_bounds_is_a_422_and_takes_no_flight(
    db_engine, body: dict[str, Any]
) -> None:
    with pytest.raises(MemoryAdminError) as info:
        await admin_stream(OP, _actor(), body=body)
    assert info.value.status_code == 422
    assert archive_export._flight_started is None


def test_the_body_bounds_are_the_documented_ones() -> None:
    default = ArchiveExportBody()
    assert (default.pageSize, default.maxRows) == (200, 50_000)
    ArchiveExportBody(pageSize=500, maxRows=200_000)
    with pytest.raises(ValidationError):
        ArchiveExportBody(pageSize=501)


async def test_the_stream_is_ndjson_with_private_headers_and_a_start_audit_row(db_engine) -> None:
    await _seed(_row(1))
    stream = await admin_stream(OP, _actor(), body={"userId": "a", "project": "/p"})
    assert stream.media_type == "application/x-ndjson"
    assert stream.headers["Cache-Control"] == "private, no-store"
    (event,) = stream.audit
    assert (event.action, event.target_type, event.target_id) == (
        "memory.archive_export",
        "user",
        "a",
    )
    assert event.after is not None and event.after["phase"] == "start"
    assert event.after["scope"] == {
        "userId": "a",
        "project": "/p",
        "archivedSince": None,
        "archivedUntil": None,
    }
    assert "text" not in json.dumps(event.after)
    [_ async for _ in stream.chunks]


async def test_an_export_of_all_owners_audits_the_archive_as_its_target(db_engine) -> None:
    stream = await admin_stream(OP, _actor(), body={})
    assert (stream.audit[0].target_type, stream.audit[0].target_id) == ("archive", None)
    [_ async for _ in stream.chunks]


async def test_rows_carry_text_only_for_a_consenting_owner_and_a_state_for_each_case(
    db_engine,
) -> None:
    await _principal("a", opted_in=True)
    await _principal("b", opted_in=True)
    broken = _row(4, "a", text="corrupt")
    broken.contentZ = broken.contentZ[:-3]
    await _seed(
        _row(1, "a", text="kept text"),
        _row(2, "a", text=None),
        _row(3, "b", text="was stored"),
        broken,
    )
    await _principal("b", opted_in=False)

    rows, meta, _ = await _run()

    by_memory = {row["memoryId"]: row for row in rows}
    assert (by_memory[1]["contentState"], by_memory[1]["content"]) == ("text", "kept text")
    assert (by_memory[2]["contentState"], by_memory[2]["content"]) == ("not_stored", None)
    assert (by_memory[3]["contentState"], by_memory[3]["content"]) == ("consent_withdrawn", None)
    assert (by_memory[4]["contentState"], by_memory[4]["content"]) == ("unreadable", None)
    assert (meta["rows"], meta["complete"], meta["reason"]) == (4, True, None)
    assert "was stored" not in json.dumps(rows)


async def test_a_row_stays_one_line_for_splitlines_whatever_its_text_holds(db_engine) -> None:
    text = "a\u2028b\u2029c\u0085d\ne\rf\r\ng\x0bh\x1ci naïve 你好"
    await _principal("a", opted_in=True)
    await _seed(_row(1, "a", text=text), _row(2, "a", text="plain", project="p\u2028q"))

    stream = await admin_stream(OP, _actor(), body={})
    body = b"".join([chunk async for chunk in stream.chunks]).decode()

    lines = body.splitlines()
    assert len(lines) == 3 and body.count("\n") == 3
    assert json.loads(lines[0])["content"] == text
    assert json.loads(lines[1])["project"] == "p\u2028q"
    assert "_meta" in json.loads(lines[2])
    assert "naïve 你好" in lines[0]


async def test_rows_come_in_id_order_in_pages_that_never_exceed_the_page_size(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    await _seed(*(_row(n) for n in range(1, 8)))
    limits: list[int] = []
    real = session_memory_archive.page

    async def spy(session: Any, **kwargs: Any) -> Any:
        limits.append(kwargs["limit"])
        return await real(session, **kwargs)

    monkeypatch.setattr(session_memory_archive, "page", spy)

    rows, meta, _ = await _run({"pageSize": 3})

    assert [row["memoryId"] for row in rows] == list(range(1, 8))
    assert [row["id"] for row in rows] == sorted(row["id"] for row in rows)
    assert max(limits) == 3 and len(limits) == 3
    assert (meta["rows"], meta["complete"]) == (7, True)


async def test_a_cap_below_the_data_ends_the_stream_incomplete_with_the_row_limit(
    db_engine,
) -> None:
    await _principal("a", opted_in=True)
    await _seed(*(_row(n) for n in range(1, 6)))

    rows, meta, _ = await _run({"maxRows": 3, "pageSize": 2})

    assert len(rows) == 3
    assert (meta["rows"], meta["complete"], meta["reason"]) == (3, False, "row_limit")


async def test_a_cap_equal_to_the_data_is_still_complete(db_engine) -> None:
    await _principal("a", opted_in=True)
    await _seed(*(_row(n) for n in range(1, 4)))

    _, meta, _ = await _run({"maxRows": 3, "pageSize": 3})

    assert (meta["rows"], meta["complete"], meta["reason"]) == (3, True, None)


async def test_the_filters_narrow_the_rows(db_engine) -> None:
    await _principal("a", opted_in=True)
    await _principal("b", opted_in=True)
    await _seed(
        _row(1, "a"),
        _row(2, "a", project="/q"),
        _row(3, "b"),
        _row(4, "a", archivedAt="2026-03-01T00:00:00.000Z"),
    )

    async def ids(body: dict[str, Any]) -> list[int]:
        return [row["memoryId"] for row in (await _run(body))[0]]

    assert await ids({"userId": "a"}) == [1, 2, 4]
    assert await ids({"userId": "a", "project": "/p"}) == [1, 4]
    assert await ids({"archivedSince": "2026-03-01T00:00:00.000Z"}) == [4]
    assert await ids({"archivedUntil": "2026-03-01T00:00:00.000Z"}) == [1, 2, 3]
    assert await ids({"userId": "zzz"}) == []


async def test_an_empty_archive_streams_only_the_meta_line(db_engine) -> None:
    rows, meta, _ = await _run()
    assert rows == []
    assert (meta["rows"], meta["bytes"], meta["complete"]) == (0, 0, True)


async def test_the_byte_cap_ends_the_stream_incomplete(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _principal("a", opted_in=True)
    await _seed(*(_row(n, text="x" * 400) for n in range(1, 6)))
    monkeypatch.setattr(archive_export, "MAX_BYTES", 1500)

    rows, meta, _ = await _run()

    assert 0 < len(rows) < 5
    assert (meta["complete"], meta["reason"]) == (False, "byte_limit")
    assert meta["bytes"] <= 1500


async def test_the_time_cap_ends_the_stream_incomplete(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed(_row(1))
    monkeypatch.setattr(archive_export, "MAX_SECONDS", 0.0)

    rows, meta, _ = await _run()

    assert rows == []
    assert (meta["complete"], meta["reason"]) == (False, "time_limit")


async def test_a_failure_after_the_stream_opened_closes_it_with_an_error_reason_and_frees_the_flight(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _seed(_row(1))

    async def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(session_memory_archive, "page", boom)

    rows, meta, _ = await _run()

    assert rows == []
    assert (meta["complete"], meta["reason"]) == (False, "error")
    assert "secret detail" not in json.dumps(meta)
    assert archive_export._flight_started is None


async def test_one_export_runs_at_a_time_and_the_next_starts_after_the_first_ends(
    db_engine,
) -> None:
    await _principal("a", opted_in=True)
    await _seed(_row(1))
    first = await admin_stream(OP, _actor(), body={})

    with pytest.raises(MemoryAdminError) as info:
        await admin_stream(OP, _actor(), body={})
    assert info.value.status_code == 429 and info.value.headers == {"Retry-After": "120"}

    [_ async for _ in first.chunks]
    second = await admin_stream(OP, _actor(), body={})
    [_ async for _ in second.chunks]


async def test_a_stream_that_the_client_drops_frees_the_flight_when_it_is_closed(db_engine) -> None:
    await _principal("a", opted_in=True)
    await _seed(*(_row(n) for n in range(1, 5)))
    stream = await admin_stream(OP, _actor(), body={"pageSize": 1})

    assert json.loads(await anext(stream.chunks))["memoryId"] == 1
    assert archive_export._flight_started is not None
    await stream.chunks.aclose()  # type: ignore[attr-defined]

    assert archive_export._flight_started is None


async def test_the_release_callback_frees_a_stream_that_never_started_and_is_safe_twice(
    db_engine,
) -> None:
    stream = await admin_stream(OP, _actor(), body={})
    assert stream.release is not None and archive_export._flight_started is not None

    stream.release()
    stream.release()

    assert archive_export._flight_started is None
    await admin_stream(OP, _actor(), body={})


async def test_a_release_of_an_old_stream_never_frees_a_newer_flight(db_engine) -> None:
    old = await admin_stream(OP, _actor(), body={})
    assert old.release is not None
    archive_export._flight_started = None
    newer = await admin_stream(OP, _actor(), body={})

    old.release()

    assert archive_export._flight_started is not None
    assert newer.release is not None
    newer.release()


async def test_a_flight_older_than_its_limit_no_longer_blocks_the_next_export(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        archive_export,
        "_flight_started",
        archive_export.time.monotonic()
        - archive_export.MAX_SECONDS
        - archive_export._FLIGHT_GRACE_SECONDS
        - 1,
    )
    stream = await admin_stream(OP, _actor(), body={})
    [_ async for _ in stream.chunks]


async def test_the_service_streams_the_export_over_post_with_the_start_audit_in_a_header(
    make_service: ServiceFactory,
) -> None:
    await _principal("a", opted_in=True)
    await _seed(_row(1, text="over http"))
    client = await make_service()
    headers = {**AUTH, "X-Memory-Actor": _actor().model_dump_json()}

    response = await client.post("/v1/admin/archive/export", headers=headers, json={"userId": "a"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(line) for line in response.text.splitlines()]
    assert (lines[0]["content"], lines[1]["_meta"]["complete"]) == ("over http", True)
    (audit,) = json.loads(response.headers["x-memory-audit"])
    assert (audit["action"], audit["after"]["phase"]) == ("memory.archive_export", "start")
    assert archive_export._flight_started is None


async def test_the_service_refuses_a_member_and_a_closed_gate_before_any_byte(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    member = _actor(role="member", can_read_all=False, is_master_admin=False)

    denied = await client.post(
        "/v1/admin/archive/export",
        headers={**AUTH, "X-Memory-Actor": member.model_dump_json()},
        json={},
    )
    _gate(None)
    closed = await client.post(
        "/v1/admin/archive/export",
        headers={**AUTH, "X-Memory-Actor": _actor().model_dump_json()},
        json={},
    )

    assert (denied.status_code, closed.status_code) == (403, 403)
    assert "x-memory-audit" not in denied.headers and "x-memory-audit" not in closed.headers
