"""The memory admin operations driven directly through their dispatchers, with no gateway route.

Covers what the route tests cannot see: the actor envelope's wire shape, each operation's own policy
check (negative controls for a gateway that forgot a guard), parameter validation, and the three
result kinds. The route tests keep proving the HTTP behaviour end to end.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import respx
from httpx import ConnectError, Response
from pydantic import ValidationError

from memtrunk_memory.admin import embedder as embedder_admin
from memtrunk_memory.admin import registry
from memtrunk_memory.admin import settings as settings_admin
from memtrunk_memory.admin import summarizer as summarizer_admin
from memtrunk_memory.admin.policy import Policy, enforce
from memtrunk_memory.api import (
    ADMIN_OPERATIONS,
    AdminBinary,
    AdminResult,
    AdminStream,
    MemoryActor,
    MemoryAdminError,
    memory_admin_binary,
    memory_admin_call,
    memory_admin_stream,
)
from memtrunk_memory.clients.embedder_client import EmbedderEndpointConfig
from memtrunk_memory.owner_export import MAX_OWNERS
from memtrunk_memory.repositories.purge import PURGE_TABLES
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.text_scrub import REDACTED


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


_MEMBER = {"role": "member", "can_read_all": False, "is_master_admin": False}

# One valid parameter set per operation, so a policy test never depends on validation passing.
_PARAMS: dict[str, dict[str, Any]] = {
    "consolidation.dead_letter": {},
    "consolidation.requeue": {"path": {"job_id": 1}},
    "dedup.sweep": {"body": {"userId": "u"}},
    "settings.get": {},
    "settings.put": {"body": {"updates": {}}},
    "embedder.test": {"body": {"url": "http://embedder.test"}},
    "embedder.logs": {},
    "embedder.logs_stream": {},
    "archive.export": {"body": {}},
    "export.owner": {},
    "purge.user": {"path": {"user_id": "u"}, "body": {"dryRun": True}},
    "sessions.inventory": {"query": {"project": "/p"}},
    "sessions.erase": {"body": {"project": "/p", "sessionIds": ["s"]}},
    "reads.subject": {"query": {}},
    "reads.recall": {"query": {"query": "q"}},
    "reads.overview": {"body": {"deepEnabledProjects": [], "deepDisabledProjects": []}},
    "reads.memories": {},
    "reads.entities": {},
    "reads.graph": {"query": {"entity": "e"}},
    "mcp.tools": {},
    "mcp.recall": {"body": {"arguments": {"query": "q"}}},
    "mcp.remember": {"body": {"arguments": {"content": "c"}}},
    "mcp.capture_turn": {
        "body": {"arguments": {"session_id": "s", "turns": [{"role": "user", "content": "c"}]}}
    },
    "mcp.consolidate": {"body": {"arguments": {"session_id": "s"}}},
    "mcp.entities": {"body": {"arguments": {}}},
    "mcp.graph": {"body": {"arguments": {"entity": "e"}}},
    "mcp.status": {"body": {"arguments": {}}},
    "ingest.write": {"body": {"turns": [], "captureAllowed": False}},
    "projects.share": {"body": {"project": "/p", "state": "off"}},
    "projects.share_fan_out": {"body": {"oldProject": "/a", "newProject": "/b"}},
    "reads.owned": {"body": {"ids": [1]}},
    "projects.known_sources": {},
    "projects.source_add": {"body": {"project": "/a", "sourceProject": "/b"}},
    "projects.source_recall": {"body": {"project": "/a", "sourceProject": "/b", "state": "on"}},
    "projects.delete": {"body": {"project": "/p"}},
    "summarizer.list": {},
    "summarizer.put": {"body": {"task": "digest", "candidates": []}},
    "summarizer.test": {"body": {"task": "digest", "candidate": {"provider": "api"}}},
    "summarizer.crosscheck_eligible": {"body": {"candidate": {"provider": "api"}}},
    "summarizer.digest_available": {},
    "summarizer.digest_availability": {"body": {"userIds": []}},
    "fallback_summarizer.get": {},
    "fallback_summarizer.put": {"body": {"provider": "anthropic", "model": "m"}},
}


def _dispatch(op_id: str, actor: MemoryActor, **override: Any):
    op = ADMIN_OPERATIONS[op_id]
    call = {"json": memory_admin_call, "binary": memory_admin_binary, "stream": memory_admin_stream}
    return call[op.kind](op_id, actor, **{**_PARAMS[op_id], **override})


# ─── the actor envelope ─────────────────────────────────────────────────────


def test_actor_envelope_json_roundtrip_is_exact_and_versioned() -> None:
    actor = _actor(org_id="o1", email="a@b.c", impersonator_id="root", request_path="/api/x")
    assert MemoryActor.model_validate_json(actor.model_dump_json()) == actor
    assert actor.v == 1


def test_actor_envelope_rejects_unknown_fields_a_future_version_and_mutation() -> None:
    with pytest.raises(ValidationError):
        MemoryActor.model_validate({**_actor().model_dump(), "principal": {}})
    with pytest.raises(ValidationError):
        MemoryActor.model_validate({**_actor().model_dump(), "v": 2})
    with pytest.raises(ValidationError):
        _actor().user_id = "someone-else"  # type: ignore[misc]


# ─── policy: every operation enforces its own gate ──────────────────────────


@pytest.mark.parametrize(
    ("policy", "overrides", "allowed"),
    [
        (Policy.ANY, _MEMBER, True),
        (Policy.READ_ALL, {}, True),
        (Policy.READ_ALL, _MEMBER, False),
        (Policy.ADMIN, {"role": "org_admin"}, True),
        (Policy.ADMIN, {"role": "master_admin"}, True),
        (Policy.ADMIN, _MEMBER, False),
        (Policy.ADMIN, {"role": "org_admin", "read_only": True}, False),
        (Policy.ADMIN, {"role": "org_admin", "impersonating": True}, False),
        (Policy.MASTER_ADMIN, {}, True),
        (Policy.MASTER_ADMIN, {"is_master_admin": False, "role": "admin"}, False),
        (Policy.MASTER_ADMIN, {"read_only": True}, False),
        (Policy.MASTER_ADMIN, {"impersonating": True}, False),
    ],
)
def test_policy_matrix(policy: Policy, overrides: dict[str, Any], allowed: bool) -> None:
    if allowed:
        enforce(policy, _actor(**overrides))
        return
    with pytest.raises(MemoryAdminError) as raised:
        enforce(policy, _actor(**overrides))
    assert raised.value.status_code == 403


@pytest.mark.parametrize(
    "op_id",
    sorted(
        op_id
        for op_id, op in ADMIN_OPERATIONS.items()
        if op.policy is Policy.MASTER_ADMIN and op_id in _PARAMS
    ),
)
async def test_a_master_admin_operation_refuses_a_member_before_doing_anything(op_id: str) -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await _dispatch(op_id, _actor(**_MEMBER))
    assert raised.value.status_code == 403


@pytest.mark.parametrize(
    "op_id",
    sorted(
        op_id
        for op_id, op in ADMIN_OPERATIONS.items()
        if op.policy is Policy.READ_ALL and op_id in _PARAMS
    ),
)
async def test_a_read_all_operation_refuses_a_caller_who_cannot_read_everything(
    op_id: str,
) -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await _dispatch(op_id, _actor(**_MEMBER))
    assert raised.value.status_code == 403


def test_every_operation_has_a_parameter_set_here() -> None:
    added = {op.op_id for op in extensions.get_admin_operations(registry._op)}
    assert set(_PARAMS) == set(ADMIN_OPERATIONS) - added


# ─── dispatch ───────────────────────────────────────────────────────────────


async def test_a_dispatcher_refuses_an_operation_of_another_kind_and_an_unknown_one() -> None:
    with pytest.raises(ValueError, match="binary operation"):
        await memory_admin_call("export.owner", _actor())
    with pytest.raises(KeyError):
        await memory_admin_call("no.such.operation", _actor())


async def test_an_unknown_body_field_is_a_422_not_a_destructive_default() -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await memory_admin_call("dedup.sweep", _actor(), body={"userId": "u", "dry_run": True})
    assert raised.value.status_code == 422
    assert isinstance(raised.value.detail, list)


async def test_a_path_parameter_is_coerced_and_a_bad_one_is_a_422(db_engine) -> None:
    with pytest.raises(MemoryAdminError) as missing:
        await memory_admin_call("consolidation.requeue", _actor(), path={"job_id": "9999"})
    assert (missing.value.status_code, missing.value.detail) == (
        404,
        "No dead-lettered job with that id",
    )
    with pytest.raises(MemoryAdminError) as invalid:
        await memory_admin_call("consolidation.requeue", _actor(), path={"job_id": "abc"})
    assert invalid.value.status_code == 422


async def test_the_dead_letter_view_of_an_empty_queue(db_engine) -> None:
    result = await memory_admin_call("consolidation.dead_letter", _actor())
    assert isinstance(result, AdminResult)
    assert result.body["deadLetter"] == [] and result.body["gate"] is None
    assert result.body["degraded"] is False and result.audit == ()


# ─── sessions ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "overrides",
    [{"auth_enabled": False}, {"read_only": True}, {"impersonating": True}],
    ids=["local-mode", "read-only", "impersonating"],
)
async def test_session_removal_requires_an_authenticated_writing_owner(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await _dispatch("sessions.erase", _actor(**overrides))
    assert (raised.value.status_code, raised.value.detail) == (
        403,
        "Session removal requires an authenticated owner",
    )


async def test_session_removal_reports_what_the_gateway_needs_for_its_half(db_engine) -> None:
    result = await _dispatch("sessions.erase", _actor(**_MEMBER))
    assert set(result.body) == {"deleted", "spansOtherProjects"}
    assert result.body["spansOtherProjects"] == []
    assert all(count == 0 for count in result.body["deleted"].values())


async def test_the_session_inventory_is_scoped_to_the_actor(db_engine) -> None:
    result = await _dispatch("sessions.inventory", _actor(**_MEMBER))
    assert result.body["project"] == "/p" and result.body["sessions"] == []


async def test_the_none_project_is_a_valid_exact_key_for_the_inventory(db_engine) -> None:
    result = await memory_admin_call(
        "sessions.inventory", _actor(**_MEMBER), query={"project": "(none)"}
    )
    assert result.body["project"] == "(none)"
    with pytest.raises(MemoryAdminError) as blank:
        await memory_admin_call("sessions.inventory", _actor(), query={"project": "  "})
    assert blank.value.status_code == 422


# ─── purge ──────────────────────────────────────────────────────────────────


async def test_the_memory_purge_step_reports_every_table_and_never_raises(db_engine) -> None:
    result = await _dispatch("purge.user", _actor())
    assert set(result.body["deleted"]) == set(PURGE_TABLES)
    assert result.body["remaining"] == result.body["deleted"]
    assert result.body["failedTable"] is None and result.audit == ()


# ─── export (binary) ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "overrides",
    [{"user_id": "local"}, {"impersonating": True}, {"impersonator_id": "root"}],
    ids=["local-user", "impersonating", "impersonator-set"],
)
async def test_the_export_is_the_authenticated_owners_own(overrides: dict[str, Any]) -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await _dispatch("export.owner", _actor(**_MEMBER, **overrides))
    assert raised.value.status_code == 403


async def test_the_export_refuses_query_parameters() -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await _dispatch("export.owner", _actor(**_MEMBER), query={"userId": "x"})
    assert (raised.value.status_code, raised.value.detail) == (
        400,
        "Memory export does not accept query parameters",
    )


async def test_the_export_returns_bytes_headers_and_a_count_only_audit_event(db_engine) -> None:
    from memtrunk_memory import owner_export

    owner_export._owners.clear()
    result = await _dispatch("export.owner", _actor(user_id="owner-1", **_MEMBER))
    assert isinstance(result, AdminBinary) and result.media_type == "application/json"
    assert result.headers["Cache-Control"] == "private, no-store"
    assert result.headers["Content-Disposition"].startswith('attachment; filename="memtrunk-')
    (event,) = result.audit
    assert event.action == "memory.owner_export" and event.target_id == "owner-1"
    assert event.after == {"formatVersion": 1, "rowCount": 0, "bytes": len(result.body)}


async def test_the_export_limiter_surfaces_as_a_429_carrying_retry_after(db_engine) -> None:
    from memtrunk_memory import owner_export

    owner_export._owners.clear()
    actor = _actor(user_id="owner-2", **_MEMBER)
    await _dispatch("export.owner", actor)
    with pytest.raises(MemoryAdminError) as raised:
        await _dispatch("export.owner", actor)
    assert raised.value.status_code == 429
    assert int(raised.value.headers["Retry-After"]) >= 1
    assert MAX_OWNERS > 1


# ─── embedder operations ────────────────────────────────────────────────────


@pytest.fixture
def embedder_url(monkeypatch) -> str:
    url = "http://embedder.test"
    monkeypatch.setattr(embedder_admin, "effective_embedder_url", lambda: url)
    monkeypatch.setattr(embedder_admin, "effective_embedder_token", lambda: "tok")
    return url


@pytest.mark.parametrize(
    ("health", "expected"),
    [
        (
            {"status": "disabled", "lastError": None},
            {"ok": False, "error": "no embedder URL configured (in-process mode)"},
        ),
        ({"status": "unhealthy", "lastError": "boom"}, {"ok": False, "error": "boom"}),
        (
            {
                "status": "ok",
                "lastError": None,
                "model": "m",
                "dim": 4,
                "reranker": True,
                "rerankerModel": "r",
                "version": "1",
                "latencyMs": 2.0,
                "ignored": "dropped",
            },
            {
                "ok": True,
                "model": "m",
                "dim": 4,
                "reranker": True,
                "rerankerModel": "r",
                "version": "1",
                "latencyMs": 2.0,
            },
        ),
    ],
)
async def test_the_connection_test_maps_the_probe_onto_the_console_shape(
    monkeypatch, health: dict[str, Any], expected: dict[str, Any]
) -> None:
    probe = AsyncMock(return_value=health)
    monkeypatch.setattr(embedder_admin, "probe_embedder_health", probe)
    result = await _dispatch("embedder.test", _actor(), body={"url": "http://x", "authToken": "t"})
    assert result.body == expected
    probe.assert_awaited_once_with("http://x", "t")


async def test_the_logs_are_empty_with_a_reason_when_no_embedder_is_configured(
    monkeypatch,
) -> None:
    monkeypatch.setattr(embedder_admin, "effective_embedder_url", lambda: "")
    assert (await _dispatch("embedder.logs", _actor())).body == {
        "logs": [],
        "error": "no embedder URL configured",
    }


@respx.mock
async def test_the_logs_relay_the_embedder_history_with_the_bearer_token(embedder_url) -> None:
    route = respx.get(f"{embedder_url}/logs").mock(
        return_value=Response(200, json={"logs": [{"msg": "hi"}]})
    )
    assert (await _dispatch("embedder.logs", _actor())).body == {
        "logs": [{"msg": "hi"}],
        "error": None,
    }
    assert route.calls.last.request.headers["authorization"] == "Bearer tok"


@respx.mock
async def test_an_unreachable_embedder_is_data_in_the_logs_not_a_failure(embedder_url) -> None:
    respx.get(f"{embedder_url}/logs").mock(side_effect=ConnectError("refused"))
    body = (await _dispatch("embedder.logs", _actor())).body
    assert body["logs"] == [] and body["error"].startswith("ConnectError")


async def _drain(result: AdminStream) -> bytes:
    return b"".join([chunk async for chunk in result.chunks])


async def test_the_log_stream_is_a_settled_stream_object_with_sse_headers(monkeypatch) -> None:
    monkeypatch.setattr(embedder_admin, "effective_embedder_url", lambda: "")
    result = await _dispatch("embedder.logs_stream", _actor())
    assert isinstance(result, AdminStream) and result.media_type == "text/event-stream"
    assert result.headers == {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    assert await _drain(result) == b": no embedder URL configured\n\n"


@respx.mock
async def test_the_log_stream_relays_chunks_and_degrades_to_a_comment_frame(embedder_url) -> None:
    respx.get(f"{embedder_url}/logs/stream").mock(
        return_value=Response(200, content=b"data: a\n\n")
    )
    assert await _drain(await _dispatch("embedder.logs_stream", _actor())) == b"data: a\n\n"
    respx.get(f"{embedder_url}/logs/stream").mock(side_effect=ConnectError("refused"))
    frame = await _drain(await _dispatch("embedder.logs_stream", _actor()))
    assert frame == b": embedder logs unavailable: ConnectError\n\n"


# ─── settings ───────────────────────────────────────────────────────────────


async def test_a_non_http_embedder_url_is_a_422_and_writes_nothing(db_engine) -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await memory_admin_call(
            "settings.put", _actor(), body={"updates": {"memoryEmbedderUrl": "ftp://x"}}
        )
    assert (raised.value.status_code, raised.value.detail) == (
        422,
        "memoryEmbedderUrl must be http(s)://",
    )


async def test_the_settings_audit_event_never_carries_a_credential(db_engine) -> None:
    updates = {
        "memoryRecallK": 12,
        "memoryEmbedderAuthToken": "sekrit-token",
        "memoryEmbedderEndpoints": [{"url": "http://e1:8082", "authToken": "sekrit-e1"}],
    }
    result = await memory_admin_call(
        "settings.put", _actor(), body={"updates": updates, "resetKeys": []}
    )
    (event,) = result.audit
    assert event.action == "memory.settings" and event.target_type == "setting"
    assert event.after["memoryRecallK"] == 12
    assert (
        event.after["memoryEmbedderAuthToken"]
        == event.before["memoryEmbedderAuthToken"]
        == REDACTED
    )
    assert event.after["memoryEmbedderEndpoints"] == [
        {"url": "http://e1:8082", "weight": None, "authTokenSet": True}
    ]
    assert "sekrit" not in repr(event) and "sekrit" not in repr(result.body)
    assert result.body["memoryEmbedderAuthTokenSet"] is True


async def test_an_endpoint_keeps_its_stored_token_unless_the_put_retypes_it(db_engine) -> None:
    first = {"memoryEmbedderEndpoints": [{"url": "http://e1:8082/", "authToken": "kept"}]}
    await memory_admin_call("settings.put", _actor(), body={"updates": first})
    from memtrunk_memory.shared import knob_store

    reordered = {
        "memoryEmbedderEndpoints": [
            {"url": "http://e2:8082", "authToken": None},
            {"url": "http://e1:8082", "authToken": None},
        ]
    }
    await memory_admin_call("settings.put", _actor(), body={"updates": reordered})
    stored = {
        e["url"]: e["authToken"] for e in knob_store.knob_snapshot()["memoryEmbedderEndpoints"]
    }
    assert stored == {"http://e2:8082": None, "http://e1:8082": "kept"}
    cleared = {"memoryEmbedderEndpoints": [{"url": "http://e1:8082", "authToken": ""}]}
    await memory_admin_call("settings.put", _actor(), body={"updates": cleared})
    assert knob_store.knob_snapshot()["memoryEmbedderEndpoints"][0]["authToken"] == ""


async def test_a_put_applies_side_effects_after_the_write_and_never_fails_on_them(
    db_engine, monkeypatch
) -> None:
    reset = MagicMock()
    push = AsyncMock(side_effect=RuntimeError("embedder down"))
    monkeypatch.setattr(settings_admin, "reset_model_singletons", reset)
    monkeypatch.setattr(settings_admin, "push_onnx_batch_size", push)
    updates = {"memoryEmbedderTimeoutSec": 30.0, "memoryEmbedderOnnxBatchSize": 8}
    result = await memory_admin_call("settings.put", _actor(), body={"updates": updates})
    reset.assert_called_once_with()
    push.assert_awaited_once_with(8)
    assert result.body["memoryEmbedderOnnxBatchSize"] == 8


async def test_a_reset_key_clears_the_onnx_override_through_the_embedder(
    db_engine, monkeypatch
) -> None:
    clear, push = AsyncMock(return_value=[]), AsyncMock()
    monkeypatch.setattr(settings_admin, "clear_onnx_batch_size_override_accepted", clear)
    monkeypatch.setattr(settings_admin, "push_onnx_batch_size", push)
    await memory_admin_call(
        "settings.put",
        _actor(),
        body={
            "updates": {"memoryEmbedderOnnxBatchSize": None},
            "resetKeys": ["memoryEmbedderOnnxBatchSize"],
        },
    )
    clear.assert_awaited_once_with()
    push.assert_not_awaited()


CLEARED = EmbedderEndpointConfig("http://embedder.test", "tok", None)


async def _put_switch(value: bool | None) -> None:
    body = {
        "updates": {"memoryRerankerEnabled": value},
        "resetKeys": [] if value is not None else ["memoryRerankerEnabled"],
    }
    await memory_admin_call("settings.put", _actor(), body=body)


async def _reset_batch_size() -> None:
    body = {
        "updates": {"memoryEmbedderOnnxBatchSize": None},
        "resetKeys": ["memoryEmbedderOnnxBatchSize"],
    }
    await memory_admin_call("settings.put", _actor(), body=body)


async def test_a_changed_reranker_switch_is_pushed_to_the_embedder(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    push = AsyncMock()
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push)
    for value in (True, False):
        await _put_switch(value)
        await drain_reranker_pushes()
        push.assert_awaited_with(value, endpoints=None)
    assert push.await_count == 2


async def test_an_unchanged_reranker_switch_is_not_pushed(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    push = AsyncMock()
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push)
    await _put_switch(True)
    await drain_reranker_pushes()
    push.reset_mock()
    await _put_switch(True)
    await drain_reranker_pushes()
    push.assert_not_awaited()


async def test_a_put_without_the_reranker_switch_pushes_no_switch(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    push = AsyncMock()
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push)
    await memory_admin_call(
        "settings.put", _actor(), body={"updates": {"memoryRerankMaxChars": 900}}
    )
    await drain_reranker_pushes()
    push.assert_not_awaited()


async def test_a_reranker_switch_reset_pushes_a_null_and_keeps_the_batch_size_override(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    push, clear = AsyncMock(), AsyncMock(return_value=[])
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push)
    monkeypatch.setattr(settings_admin, "clear_onnx_batch_size_override_accepted", clear)
    await _put_switch(True)
    await drain_reranker_pushes()
    push.reset_mock()
    await _put_switch(None)
    await drain_reranker_pushes()
    push.assert_awaited_once_with(None, endpoints=None)
    clear.assert_not_awaited()


async def test_a_reset_of_an_unset_reranker_switch_pushes_nothing(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    push = AsyncMock()
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push)
    await _put_switch(None)
    await drain_reranker_pushes()
    push.assert_not_awaited()


@pytest.mark.parametrize("stored", [True, False])
async def test_a_batch_size_reset_pushes_the_stored_reranker_switch_again(
    db_engine, monkeypatch, drain_reranker_pushes, stored: bool
) -> None:
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push := AsyncMock())
    monkeypatch.setattr(
        settings_admin, "clear_onnx_batch_size_override_accepted", AsyncMock(return_value=[CLEARED])
    )
    await _put_switch(stored)
    await drain_reranker_pushes()
    push.reset_mock()
    await _reset_batch_size()
    await drain_reranker_pushes()
    push.assert_awaited_once_with(stored, endpoints=[CLEARED])


async def test_a_batch_size_reset_with_no_stored_switch_pushes_no_switch(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push := AsyncMock())
    monkeypatch.setattr(
        settings_admin, "clear_onnx_batch_size_override_accepted", AsyncMock(return_value=[CLEARED])
    )
    await _reset_batch_size()
    await drain_reranker_pushes()
    push.assert_not_awaited()


async def test_a_failed_batch_size_clear_does_not_push_the_switch(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push := AsyncMock())
    await _put_switch(True)
    await drain_reranker_pushes()
    push.reset_mock()
    monkeypatch.setattr(
        settings_admin, "clear_onnx_batch_size_override_accepted", AsyncMock(return_value=[])
    )
    await _reset_batch_size()
    await drain_reranker_pushes()
    push.assert_not_awaited()


async def test_a_batch_size_reset_with_a_switch_change_pushes_the_switch_once(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push := AsyncMock())
    monkeypatch.setattr(
        settings_admin, "clear_onnx_batch_size_override_accepted", AsyncMock(return_value=[CLEARED])
    )
    await memory_admin_call(
        "settings.put",
        _actor(),
        body={
            "updates": {"memoryEmbedderOnnxBatchSize": None, "memoryRerankerEnabled": True},
            "resetKeys": ["memoryEmbedderOnnxBatchSize"],
        },
    )
    await drain_reranker_pushes()
    push.assert_awaited_once_with(True, endpoints=None)


async def test_a_failed_reranker_push_never_fails_the_put(
    db_engine, monkeypatch, drain_reranker_pushes
) -> None:
    push = AsyncMock(side_effect=RuntimeError("embedder down"))
    monkeypatch.setattr(settings_admin, "push_reranker_enabled", push)
    result = await memory_admin_call(
        "settings.put", _actor(), body={"updates": {"memoryRerankerEnabled": True}}
    )
    await drain_reranker_pushes()
    push.assert_awaited_once_with(True, endpoints=None)
    assert result.body["memoryRerankerEnabled"] is True


async def test_the_settings_view_is_readable_by_any_actor(db_engine) -> None:
    result = await _dispatch("settings.get", _actor(**_MEMBER))
    assert "embedderHealth" in result.body and "settingStatus" in result.body
    assert result.body["embedderHealthThrottleHours"] == 12


# ─── reads: whose memory a read targets ─────────────────────────────────────


@pytest.fixture
def admin_access(monkeypatch):
    def set_gate(value: bool) -> None:
        monkeypatch.setattr(
            "memtrunk_memory.admin.reads.knob_snapshot", lambda: {"memoryAdminAccess": value}
        )

    return set_gate


async def test_a_read_naming_another_user_is_widened_and_audited_only_for_a_reader_with_the_gate_on(
    admin_access,
) -> None:
    admin_access(True)
    widened = await memory_admin_call(
        "reads.subject", _actor(request_path="/api/memory/graph"), query={"userId": "other"}
    )
    assert widened.body == {"userId": "other"}
    (event,) = widened.audit
    assert (event.action, event.target_id) == ("memory.adminRead", "other")
    assert event.after == {"path": "/api/memory/graph"}


@pytest.mark.parametrize(
    ("gate", "overrides", "requested"),
    [
        (False, {}, "other"),
        (True, _MEMBER, "other"),
        (True, {}, "admin-1"),
        (True, {}, None),
    ],
    ids=["gate-off", "cannot-read-all", "names-themselves", "names-nobody"],
)
async def test_a_read_that_cannot_widen_stays_on_the_caller_and_is_never_audited(
    admin_access, gate: bool, overrides: dict[str, Any], requested: str | None
) -> None:
    admin_access(gate)
    result = await memory_admin_call(
        "reads.subject", _actor(**overrides), query={"userId": requested}
    )
    assert result.body == {"userId": "admin-1"} and result.audit == ()


async def test_the_read_operations_themselves_never_audit(admin_access, db_engine) -> None:
    admin_access(True)
    for op_id, params in (
        ("reads.memories", {"query": {"userId": "other"}}),
        ("reads.entities", {"query": {"userId": "other"}}),
        ("reads.graph", {"query": {"entity": "e", "userId": "other"}}),
    ):
        assert (await memory_admin_call(op_id, _actor(), **params)).audit == ()


async def test_the_overview_splits_the_backlog_by_the_deep_sets_the_gateway_sends(
    db_engine, monkeypatch
) -> None:
    monkeypatch.setattr(
        "memtrunk_memory.admin.reads.stats_awaiting_consolidation_by_project",
        AsyncMock(return_value={"/a": 3, "/b": 2, "(none)": 1}),
    )
    result = await memory_admin_call(
        "reads.overview",
        _actor(),
        body={"deepEnabledProjects": ["/a"], "deepDisabledProjects": []},
    )
    assert result.body["awaitingConsolidationEligible"] == {"/a": 3}
    assert result.body["awaitingConsolidationGated"] == {"/b": 2, "(none)": 1}
    assert result.body["degraded"] is False and result.audit == ()


async def test_the_overview_rejects_an_unknown_body_field() -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await memory_admin_call(
            "reads.overview",
            _actor(),
            body={"deepEnabledProjects": [], "deepDisabledProjects": [], "subjectId": "x"},
        )
    assert raised.value.status_code == 422


# ─── mcp ────────────────────────────────────────────────────────────────────


async def test_the_mcp_tool_list_names_the_seven_tools() -> None:
    result = await _dispatch("mcp.tools", _actor(**_MEMBER))
    assert [tool["name"] for tool in result.body["tools"]] == [
        "memory_recall",
        "memory_remember",
        "memory_capture_turn",
        "memory_consolidate",
        "memory_entities",
        "memory_graph",
        "memory_status",
    ]


async def test_an_mcp_argument_error_is_a_422_whose_paths_start_at_the_arguments() -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await memory_admin_call(
            "mcp.recall", _actor(**_MEMBER), body={"arguments": {"query": "", "k": 99}}
        )
    assert raised.value.status_code == 422
    assert {tuple(error["loc"]) for error in raised.value.detail} == {
        ("arguments", "query"),
        ("arguments", "k"),
    }


async def test_an_mcp_graph_call_with_no_entity_is_refused(db_engine) -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await memory_admin_call(
            "mcp.graph", _actor(**_MEMBER), body={"arguments": {"limit": 5}}
        )
    assert (raised.value.status_code, raised.value.detail) == (422, "entity is required")


# ─── projects ───────────────────────────────────────────────────────────────


async def test_joining_a_share_pool_is_refused_while_the_admin_switch_is_off(
    db_engine, monkeypatch
) -> None:
    monkeypatch.setattr("memtrunk_memory.admin.projects.bool_setting", lambda _key: False)
    with pytest.raises(MemoryAdminError) as raised:
        await _dispatch("projects.share", _actor(**_MEMBER), body={"project": "/p", "state": "on"})
    assert raised.value.status_code == 400
    left = await _dispatch("projects.share", _actor(**_MEMBER))
    assert left.body == {"project": "/p", "shared": False}
    (event,) = left.audit
    assert (event.action, event.before, event.after) == (
        "user.projectShare",
        {"project": "/p", "shared": False},
        {"project": "/p", "shared": False},
    )


async def test_the_share_fan_out_does_nothing_while_the_admin_switch_is_off(
    db_engine, monkeypatch
) -> None:
    monkeypatch.setattr("memtrunk_memory.admin.projects.bool_setting", lambda _key: False)
    result = await _dispatch("projects.share_fan_out", _actor(**_MEMBER))
    assert result.body == {"joined": False}


async def test_the_project_delete_step_counts_only_memorys_rows(db_engine) -> None:
    for project in ("/p", "(none)"):
        result = await _dispatch(
            "projects.delete", _actor(**_MEMBER), body={"project": project}
        )
        assert result.body == {
            "deletedMemories": 0,
            "deletedLabels": 0,
            "deletedExcerpts": 0,
            "deletedRecallQueries": 0,
        }
        assert result.audit == ()


async def test_a_source_recall_toggle_on_an_undeclared_pair_is_a_404(db_engine) -> None:
    with pytest.raises(MemoryAdminError) as raised:
        await _dispatch("projects.source_recall", _actor(**_MEMBER))
    assert (raised.value.status_code, raised.value.detail) == (
        404,
        "No project memory source found",
    )


# ─── summarizer ─────────────────────────────────────────────────────────────


async def test_the_summarizer_list_names_every_task_in_order_even_when_none_is_configured(
    db_engine,
) -> None:
    result = await _dispatch("summarizer.list", _actor(**_MEMBER))
    assert [entry["task"] for entry in result.body["configs"]] == [
        "digest",
        "facts",
        "procedures",
        "adjudicator",
        "synthesis",
        "usefulness",
        "crosscheck",
    ]
    assert all(entry["candidates"] == [] for entry in result.body["configs"])


async def test_clearing_a_chain_audits_the_before_and_after_summaries(db_engine) -> None:
    result = await _dispatch("summarizer.put", _actor(**_MEMBER))
    assert result.body == {"task": "digest", "candidates": []}
    (event,) = result.audit
    assert event.action == "user.summarizerConfig"
    assert event.before == event.after == {"task": "digest", "candidates": []}


async def test_a_summarizer_test_with_no_resolvable_key_says_so_without_probing(
    db_engine,
) -> None:
    result = await _dispatch("summarizer.test", _actor(**_MEMBER))
    assert result.body == {"ok": False, "message": "summarizer key could not be resolved"}


async def test_a_summarizer_candidate_with_no_inbound_key_is_not_crosscheck_eligible(
    db_engine,
) -> None:
    result = await _dispatch("summarizer.crosscheck_eligible", _actor(**_MEMBER))
    assert result.body == {"eligible": False}


async def test_a_summarizer_probe_reports_how_long_it_took(db_engine, monkeypatch) -> None:
    monkeypatch.setattr(
        summarizer_admin, "probe_api_summarizer", AsyncMock(return_value=(True, "HTTP 200"))
    )
    candidate = {
        "provider": "anthropic",
        "keySource": "raw",
        "apiKey": "TEST-KEY",
        "apiKeyProvided": True,
        "model": "m",
        "baseUrl": "https://api.anthropic.com",
    }
    result = await _dispatch(
        "summarizer.test",
        _actor(**_MEMBER),
        body={"task": "digest", "candidate": candidate},
    )
    assert result.body["ok"] is True and result.body["message"] == "HTTP 200"
    assert isinstance(result.body["latencyMs"], int) and result.body["latencyMs"] >= 0
