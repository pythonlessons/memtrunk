"""Tests for standalone memory request correlation, HTTP metrics, timeout, periodic, and fail-closed scope."""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from sqlalchemy import select

from memtrunk_memory import __main__ as cli
from memtrunk_memory import routes_recall
from memtrunk_memory.admin import embedder as embedder_admin
from memtrunk_memory.admin.envelope import MemoryActor
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.shared import extensions, knob_store
from memtrunk_memory.shared.memory_service_wire import REQUEST_ID_HEADER
from memtrunk_memory.shared.models import MemoryInjectionEvent, MemoryInjectionQuery, MemoryPrincipal
from memtrunk_memory.shared.platform import metrics as memory_metrics
from memtrunk_memory.shared.platform import periodic
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.request_context import bind_request_id, get_request_id, reset_request_id
from memtrunk_memory.shared.selection import NoSelection
from tests.service_support import AUTH, ServiceFactory

_NOW = "2026-01-01T00:00:00.000Z"


def _actor() -> MemoryActor:
    return MemoryActor(
        user_id="admin-1",
        role="master_admin",
        org_id=None,
        email="admin@example.com",
        auth_enabled=False,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
        impersonator_id=None,
        request_path="/api/memory/embedder/logs/stream",
    )


async def test_standalone_recall_binds_x_request_id_into_injection_rows(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    await knob_store.set_knobs({"memoryInjectionEnabled": True, "memoryRecallQueryCapture": "all"})
    async with get_memory_sessionmaker()() as session:
        session.add(
            MemoryPrincipal(
                userId="u-corr",
                enabled=True,
                approvedAt=_NOW,
                role="user",
                orgId=None,
                memoryEnabled=True,
                memorySelfEnabled=True,
                memoryAdminEnabled=True,
                sessionContentOptIn=True,
                captureUnattributedEnabled=True,
                links={},
                memoryGrants={},
                memorySelf={},
                syncedAt=_NOW,
            )
        )
        await session.commit()

    monkeypatch.setattr(
        recall_injection,
        "recall",
        AsyncMock(
            return_value=[
                {
                    "id": 101,
                    "sessionId": "s-other",
                    "ts": _NOW,
                    "role": "assistant",
                    "content": "Deployment uses blue-green rollout.",
                    "score": 0.91,
                    "tier": "semantic",
                }
            ]
        ),
    )

    client = await make_service()
    assert (
        await client.put("/v1/policy", headers=AUTH, json={"sessionCaptureEnabled": True})
    ).status_code == 200
    rid = "req-corr-1234abcd"
    response = await client.post(
        "/v1/recall",
        headers={**AUTH, REQUEST_ID_HEADER: rid},
        json={
            "user_id": "u-corr",
            "project": "/proj",
            "query_text": "How do deploys work?",
            "attribution_session_id": "attr-sess-1",
            "recall_query_consent": True,
            "proxy_memory_enabled": True,
        },
    )
    assert response.status_code == 200
    assert response.headers[REQUEST_ID_HEADER.lower()] == rid
    assert get_request_id() is None

    await recall_injection.drain_pending_writes()

    async with get_memory_sessionmaker()() as session:
        event = (await session.scalars(select(MemoryInjectionEvent))).one()
        query = (await session.scalars(select(MemoryInjectionQuery))).one()
    assert event.correlationId == rid
    assert query.correlationId == rid


async def test_hop_and_live_sessions_receive_bound_x_request_id_and_record_http_metrics(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    memory_metrics._reset_registry()
    seen: dict[str, str | None] = {}

    async def spy_hop(_req: object) -> object:
        seen["hop"] = get_request_id()
        return await original_hop(_req)  # type: ignore[arg-type]

    async def spy_live(_req: object) -> object:
        seen["live"] = get_request_id()
        return await original_live(_req)  # type: ignore[arg-type]

    original_hop = routes_recall.execute_service_hop
    original_live = routes_recall.execute_service_live_sessions
    monkeypatch.setattr(routes_recall, "execute_service_hop", spy_hop)
    monkeypatch.setattr(routes_recall, "execute_service_live_sessions", spy_live)

    client = await make_service()
    hop_res = await client.post(
        "/v1/hop",
        headers={**AUTH, REQUEST_ID_HEADER: "rid-hop-01"},
        json={"user_id": "u1", "query": "deploy"},
    )
    live_res = await client.post(
        "/v1/live-sessions",
        headers={**AUTH, REQUEST_ID_HEADER: "rid-live-02"},
        json={"user_id": "u1", "session_id": "s1"},
    )
    bad_rid_res = await client.get(
        "/healthz",
        headers={REQUEST_ID_HEADER: "bad\nheader\rvalue"},
    )
    assert hop_res.status_code == 200
    assert hop_res.headers[REQUEST_ID_HEADER.lower()] == "rid-hop-01"
    assert live_res.status_code == 200
    assert live_res.headers[REQUEST_ID_HEADER.lower()] == "rid-live-02"
    assert seen == {"hop": "rid-hop-01", "live": "rid-live-02"}

    generated = bad_rid_res.headers[REQUEST_ID_HEADER.lower()]
    assert generated and "\n" not in generated and generated != "bad\nheader\rvalue"

    metrics_text = (await client.get("/metrics", headers=AUTH)).text
    assert 'memtrunk_memory_http_requests_total{method="POST",route="/v1/hop",status="200"}' in metrics_text
    assert (
        'memtrunk_memory_http_requests_total{method="POST",route="/v1/live-sessions",status="200"}'
        in metrics_text
    )
    assert 'memtrunk_memory_http_request_duration_seconds_count{method="POST",route="/v1/hop"}' in metrics_text


async def test_unhandled_500_logs_request_id_and_records_500_metric(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    memory_metrics._reset_registry()
    monkeypatch.setattr(
        routes_recall,
        "execute_service_live_sessions",
        AsyncMock(side_effect=RuntimeError("boom-secret-trace")),
    )
    client = await make_service()
    with caplog.at_level(logging.ERROR, logger="memtrunk_memory"):
        res = await client.post(
            "/v1/live-sessions",
            headers={**AUTH, REQUEST_ID_HEADER: "rid-err-500"},
            json={"user_id": "u1", "session_id": "s1"},
        )
    assert res.status_code == 500
    assert res.headers[REQUEST_ID_HEADER.lower()] == "rid-err-500"
    assert any("rid-err-500" in rec.message for rec in caplog.records)
    metrics_text = (await client.get("/metrics", headers=AUTH)).text
    assert (
        'memtrunk_memory_http_requests_total{method="POST",route="/v1/live-sessions",status="500"}'
        in metrics_text
    )


async def test_recall_scope_fails_closed_to_single_project_on_settings_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    req = MagicMock()
    req.state = MagicMock()
    with (
        patch.object(recall_injection, "server_settings", side_effect=RuntimeError("db down")),
        patch.object(
            recall_injection, "_expand_project_scope", AsyncMock(return_value="proj-a")
        ),
        patch.object(
            recall_injection, "_expand_linked_source_scope", AsyncMock(return_value="proj-a")
        ),
        patch.object(recall_injection, "_expand_share_scope", AsyncMock(return_value="u1")),
        patch.object(recall_injection, "_inject_scope", AsyncMock(return_value=MagicMock())),
        patch.object(recall_injection, "_suppression_scope", AsyncMock(return_value=None)),
        caplog.at_level(logging.WARNING, logger="memtrunk_memory"),
    ):
        scope = await recall_injection._recall_scope(req, "u1", "proj-a")
    assert (scope.cross_project, scope.effective_project) == (False, "proj-a")
    assert any("keeping project isolation" in rec.message for rec in caplog.records)


async def test_selection_provider_exception_logs_error_type_without_leaking_message(
    db_engine, caplog: pytest.LogCaptureFixture
) -> None:
    class _RaisingProvider(NoSelection):
        async def select(self, ctx, plan):
            raise ValueError("/secret/private-artifact-path")

    req = MagicMock()
    req.state = MagicMock(proxy_memory_enabled=True)
    rows = [
        {
            "id": 1,
            "sessionId": "s-other",
            "ts": _NOW,
            "role": "user",
            "content": "hello",
            "score": 0.9,
        }
    ]
    with (
        patch.object(recall_injection, "memory_injection_enabled", return_value=True),
        patch.object(recall_injection, "_memory_opt_in", return_value=True),
        patch.object(recall_injection, "open_principal", AsyncMock(return_value=MagicMock())),
        patch.object(recall_injection, "_project_memory_enabled", AsyncMock(return_value=True)),
        patch.object(recall_injection, "recall", AsyncMock(return_value=rows)),
        patch.object(recall_injection, "_synthesized_only_for", AsyncMock(return_value=False)),
        patch.object(extensions, "get_selection", return_value=_RaisingProvider()),
        caplog.at_level(logging.WARNING, logger="memtrunk_memory"),
    ):
        result = await recall_injection._build_recalled_memory(
            req,
            lambda: "How do deploys work?",
            "u1",
            "/proj",
            attribution_session_id="attr-1",
        )
    assert result is not None and result.block is not None
    assert "ValueError" in caplog.text
    assert "private-artifact-path" not in caplog.text


async def test_embedder_logs_stream_uses_finite_idle_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_timeouts: list[object] = []

    class _FakeStream:
        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self):
            yield b"data: hi\n\n"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class _FakeClient:
        def __init__(self, *, timeout=None, **_kwargs) -> None:
            captured_timeouts.append(timeout)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def stream(self, *_args, **_kwargs) -> _FakeStream:
            return _FakeStream()

    monkeypatch.setattr(embedder_admin, "effective_embedder_url", lambda: "http://embedder.test")
    monkeypatch.setattr(embedder_admin.httpx, "AsyncClient", _FakeClient)

    stream = await embedder_admin.logs_stream(_actor(), MagicMock())
    chunks = [chunk async for chunk in stream.chunks]
    assert chunks == [b"data: hi\n\n"]
    assert len(captured_timeouts) == 1
    timeout = captured_timeouts[0]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.read is not None and 15.0 < timeout.read <= 120.0


@pytest.mark.parametrize("fatal_exc", [KeyboardInterrupt, SystemExit])
async def test_periodic_worker_reraises_keyboard_interrupt_and_system_exit(
    monkeypatch: pytest.MonkeyPatch, fatal_exc: type[BaseException]
) -> None:
    periodic._heartbeats.pop("FatalTest", None)
    monkeypatch.setattr(periodic.asyncio, "sleep", AsyncMock(return_value=None))

    async def tick() -> None:
        raise fatal_exc()

    with pytest.raises(fatal_exc):
        await periodic.run_periodic(tick, lambda: 1.0, label="FatalTest", initial_delay=0)
    periodic._heartbeats.pop("FatalTest", None)


def test_configure_logging_includes_bound_request_id(capsys: pytest.CaptureFixture[str]) -> None:
    pkg_logger = logging.getLogger("memtrunk_memory")
    before_handlers = list(pkg_logger.handlers)
    before_propagate = pkg_logger.propagate
    before_level = pkg_logger.level
    pkg_logger.handlers.clear()
    try:
        cli.configure_logging()
        token = bind_request_id("rid-cli-99")
        try:
            pkg_logger.info("hello standalone")
        finally:
            reset_request_id(token)
        err = capsys.readouterr().err
        assert "[rid=rid-cli-99]" in err
    finally:
        pkg_logger.handlers[:] = before_handlers
        pkg_logger.propagate = before_propagate
        pkg_logger.level = before_level
