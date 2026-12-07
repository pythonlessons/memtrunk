"""The standalone service application: roles and lifespan, /healthz, and the /v1 surface.

The auth matrix lives in test_service_auth.py; here every route is exercised with a valid
credential, against the suite's SQLite engine.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

import memtrunk_memory
from memtrunk_memory import app as service_app
from memtrunk_memory import service_workers
from memtrunk_memory.admin.envelope import AdminBinary, AdminStream, AuditEvent
from memtrunk_memory.admin.registry import ADMIN_OPERATIONS
from memtrunk_memory.repositories.events import emit_memory_event
from memtrunk_memory.repositories.purge import PURGE_TABLES
from memtrunk_memory.roles import runs_workers, serves_api
from memtrunk_memory.shared import gateway_policy
from memtrunk_memory.shared.models import (
    MemoryCaptureTurn,
    MemoryGatewayPolicy,
    MemoryPrincipal,
    MemoryPrincipalOrg,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.platform.vector_type import VECTOR_DIM
from memtrunk_memory.shared.process import is_standalone_service
from tests.service_support import AUTH, ServiceFactory

_NOW = "2026-01-01T00:00:00.000Z"


@pytest.mark.parametrize(
    ("role", "api", "workers"), [("api", True, False), ("worker", False, True), ("all", True, True)]
)
def test_roles_split_the_two_halves(role: str, api: bool, workers: bool) -> None:
    assert serves_api(role) is api  # type: ignore[arg-type]
    assert runs_workers(role) is workers  # type: ignore[arg-type]


class _Spies:
    """Records the order of every worker start/stop and lock call a lifespan makes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[str] = []
        names = (
            "agent",
            "enrichment",
            "consolidation",
            "signals",
            "sweep",
            "sampler",
        )
        monkeypatch.setattr(
            service_app,
            "_WORKERS",
            tuple((self._call(f"start:{n}"), self._acall(f"stop:{n}")) for n in names),
        )
        monkeypatch.setattr(service_app.extensions, "get_workers", lambda: ())
        monkeypatch.setattr(service_app, "acquire_memory_worker_lock", self._acall("lock"))
        monkeypatch.setattr(service_app, "release_memory_worker_lock", self._acall("unlock"))

    def _call(self, label: str):
        return lambda: self.calls.append(label)

    def _acall(self, label: str):
        async def record() -> None:
            self.calls.append(label)

        return record


async def test_worker_role_holds_singleton_lock(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    spies = _Spies(monkeypatch)
    client = await make_service(role="worker")
    assert spies.calls[0] == "lock"
    assert [c for c in spies.calls if c.startswith("start:")] == [
        f"start:{n}"
        for n in (
            "agent",
            "enrichment",
            "consolidation",
            "signals",
            "sweep",
            "sampler",
        )
    ]
    assert (await client.get("/healthz")).json()["role"] == "worker"


async def test_the_worker_lock_is_taken_first_and_released_last(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    spies = _Spies(monkeypatch)
    monkeypatch.setenv("MEMORY_ROLE", "all")
    from tests.settings_support import reset_settings_caches

    reset_settings_caches()
    app = service_app.create_app()
    async with app.router.lifespan_context(app):
        assert spies.calls[0] == "lock" and len(spies.calls) == 7
    assert spies.calls[-1] == "unlock"
    stops = [c for c in spies.calls if c.startswith("stop:")]
    assert stops == [
        f"stop:{n}"
        for n in reversed(
            ["agent", "enrichment", "consolidation", "signals", "sweep", "sampler"]
        )
    ]
    assert spies.calls.index(stops[-1]) < spies.calls.index("unlock")


async def test_a_contended_lock_refuses_to_boot_and_starts_nothing(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    spies = _Spies(monkeypatch)

    async def contended() -> None:
        raise RuntimeError("memory workers are already running against this database")

    monkeypatch.setattr(service_app, "acquire_memory_worker_lock", contended)
    monkeypatch.setenv("MEMORY_ROLE", "worker")
    from tests.settings_support import reset_settings_caches

    reset_settings_caches()
    app = service_app.create_app()
    with pytest.raises(RuntimeError, match="already running"):
        async with app.router.lifespan_context(app):
            pytest.fail("the service must not serve past a failed lock")
    assert spies.calls == []
    assert not is_standalone_service()


async def test_api_role_never_starts_workers(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    spies = _Spies(monkeypatch)
    client = await make_service(role="api")
    assert spies.calls == []
    assert (await client.get("/healthz")).status_code == 200
    assert (await client.get("/healthz")).json()["workers"].keys() <= {
        service_workers.DIM_PROBE_LABEL
    }


def test_the_worker_set_is_the_five_memory_workers_plus_the_service_sampler() -> None:
    from memtrunk_memory import api

    starts = [start for start, _ in service_app._WORKERS]
    assert starts == [
        api.start_agent_report,
        api.start_memory_enrichment,
        api.start_memory_consolidation,
        api.start_memory_injection_signal_scan,
        service_workers.start_injection_event_sweep,
        service_workers.start_embedder_health_sampler,
    ]


async def test_a_worker_process_serves_only_health_and_metrics(
    make_service: ServiceFactory,
) -> None:
    client = await make_service(role="worker")
    assert (await client.get("/healthz")).status_code == 200
    assert (await client.get("/metrics", headers=AUTH)).status_code == 200
    for method, path in (("POST", "/v1/recall"), ("POST", "/mcp"), ("GET", "/v1/events")):
        assert (await client.request(method, path, headers=AUTH)).status_code == 404


async def test_the_standalone_flag_is_cleared_when_the_service_stops(db_engine) -> None:
    app = service_app.create_app()
    async with app.router.lifespan_context(app):
        assert is_standalone_service()
    assert not is_standalone_service()


@pytest.fixture
async def embedder(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        yield router


async def _wait_for(client: httpx.AsyncClient, check: Any) -> dict[str, Any]:
    for _ in range(100):
        body = (await client.get("/healthz")).json()
        if check(body):
            return body
        await asyncio.sleep(0.02)
    return body


async def test_healthz_reports_dim_mismatch(
    make_service: ServiceFactory, embedder: respx.MockRouter
) -> None:
    embedder.get("http://embedder.test/healthz").mock(
        return_value=httpx.Response(200, json={"embedder": True, "dim": 768, "model": "wide"})
    )
    client = await make_service(MEMORY_EMBEDDER_URL="http://embedder.test")
    body = await _wait_for(client, lambda b: b["embedderDim"]["actual"] is not None)
    assert body["embedderDim"] == {"expected": VECTOR_DIM, "actual": 768, "ok": False}
    assert body["status"] == "degraded"
    assert (await client.get("/healthz")).status_code == 200


async def test_healthz_is_ok_when_the_embedder_width_matches(
    make_service: ServiceFactory, embedder: respx.MockRouter
) -> None:
    embedder.get("http://embedder.test/healthz").mock(
        return_value=httpx.Response(200, json={"embedder": True, "dim": VECTOR_DIM})
    )
    client = await make_service(MEMORY_EMBEDDER_URL="http://embedder.test")
    body = await _wait_for(client, lambda b: b["embedderDim"]["actual"] is not None)
    assert body["embedderDim"] == {"expected": VECTOR_DIM, "actual": VECTOR_DIM, "ok": True}
    assert body["status"] == "ok"


async def test_healthz_does_not_degrade_while_no_embedder_answers(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    body = (await client.get("/healthz")).json()
    assert body["embedderDim"] == {"expected": VECTOR_DIM, "actual": None, "ok": None}
    assert body["status"] == "ok"


async def test_one_wrong_endpoint_among_several_degrades(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memtrunk_memory.clients.embedder_client import EmbedderEndpointConfig

    endpoints = [EmbedderEndpointConfig(f"http://e{i}.test", None, None) for i in range(2)]
    monkeypatch.setattr(service_workers, "effective_embedder_endpoints", lambda: endpoints)
    dims = iter([VECTOR_DIM, 1024])
    monkeypatch.setattr(
        service_workers,
        "probe_embedder_health",
        AsyncMock(side_effect=lambda *_: {"dim": next(dims)}),
    )
    verdict = await service_workers.probe_embedder_dim()
    assert (verdict.actual, verdict.ok) == (VECTOR_DIM, False)


async def test_healthz_carries_the_version_the_warnings_and_the_worker_heartbeats(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    body = (await client.get("/healthz")).json()
    assert body["version"] == memtrunk_memory.__version__
    assert body["llmEndpointConfigured"] is False
    assert body["warnings"] and isinstance(body["workers"], dict)


async def test_metrics_render_memorys_own_registry(make_service: ServiceFactory) -> None:
    client = await make_service()
    response = await client.get("/metrics", headers=AUTH)
    assert response.headers["content-type"].startswith("text/plain")
    assert "memtrunk_memory_" in response.text


# ─── wire routes shared with the gateway ──────────────────────────────────────


async def test_recall_live_sessions_and_hop_answer_their_wire_shapes(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    recall = await client.post(
        "/v1/recall", headers=AUTH, json={"user_id": "u", "query_text": "hi"}
    )
    assert recall.status_code == 200 and {"block", "replay", "shed"} <= recall.json().keys()
    live = await client.post(
        "/v1/live-sessions", headers=AUTH, json={"user_id": "u", "session_id": "s"}
    )
    assert live.json() == {"block": None}
    hop = await client.post("/v1/hop", headers=AUTH, json={"user_id": "u", "query": "x"})
    assert hop.json() == {"rendered": None, "new_ids": []}


@pytest.mark.parametrize("path", ["/v1/recall", "/v1/live-sessions", "/v1/hop", "/v1/ingest"])
async def test_a_malformed_wire_body_is_a_422(make_service: ServiceFactory, path: str) -> None:
    client = await make_service()
    assert (await client.post(path, headers=AUTH, json={"nope": 1})).status_code == 422
    assert (await client.post(path, headers=AUTH, content=b"not json")).status_code == 422


async def test_ingest_through_the_gateway_token_names_its_own_user(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    body = {
        "user_id": "gw-user",
        "remember": True,
        "turns": [{"role": "assistant", "content": "Deploys roll blue then green."}],
        "concepts": ["deploy"],
    }
    response = await client.post("/v1/ingest", headers=AUTH, json=body)
    assert response.status_code == 200, response.text
    (memory_id,) = response.json()["remembered_ids"]
    async with get_memory_sessionmaker()() as session:
        row = await session.get(SessionMemory, memory_id)
    assert row is not None and row.userId == "gw-user"


async def test_an_ingest_consent_refusal_is_a_400(make_service: ServiceFactory) -> None:
    client = await make_service()
    body = {"user_id": "u", "turns": [{"role": "user", "content": "hello there friend"}]}
    response = await client.post("/v1/ingest", headers=AUTH, json=body)
    assert response.status_code == 400


# ─── capture and document sync ────────────────────────────────────────────────


def _turn(key: str = "k1", **over: Any) -> dict[str, Any]:
    return {
        "capture_key": key,
        "ts": _NOW,
        "user_id": "u",
        "role": "user",
        "content": "a turn",
        **over,
    }


async def test_capture_is_idempotent_and_counts_the_malformed(make_service: ServiceFactory) -> None:
    client = await make_service()
    first = await client.post("/v1/capture", headers=AUTH, json={"turns": [_turn("a"), _turn("b")]})
    assert first.json() == {"accepted": 2, "duplicates": 0, "rejected": 0}
    again = await client.post(
        "/v1/capture", headers=AUTH, json={"turns": [_turn("a"), _turn("c", role="system")]}
    )
    assert again.json() == {"accepted": 0, "duplicates": 1, "rejected": 1}
    async with get_memory_sessionmaker()() as session:
        keys = set(await session.scalars(select(MemoryCaptureTurn.captureKey)))
    assert keys == {"a", "b"}


async def test_capture_refuses_an_unknown_field_rather_than_dropping_it(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    response = await client.post("/v1/capture", headers=AUTH, json={"turns": [_turn(extra="x")]})
    assert response.status_code == 422


async def test_a_failed_capture_write_is_a_retryable_503(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    monkeypatch.setattr(service_app, "capture_turns", AsyncMock(return_value=None))
    response = await client.post("/v1/capture", headers=AUTH, json={"turns": [_turn()]})
    assert response.status_code == 503


def _excerpt(**over: Any) -> dict[str, Any]:
    return {"user_id": "u", "ts": _NOW, "tool": "Bash", "excerpt": "build ok", **over}


@pytest.mark.parametrize(
    "body",
    [
        {"excerpts": [_excerpt(extra="x")]},
        {"excerpts": [{"ts": _NOW, "tool": "Bash", "excerpt": "no user"}]},
        {"excerpts": [_excerpt(is_error="maybe")]},
        {"turns": []},
        {},
    ],
    ids=["unknown_field", "missing_user", "bad_bool", "wrong_envelope", "empty_body"],
)
async def test_a_malformed_excerpt_body_is_a_422(make_service: ServiceFactory, body: dict) -> None:
    client = await make_service()
    assert (await client.post("/v1/capture/excerpts", headers=AUTH, json=body)).status_code == 422


@pytest.mark.parametrize(
    "body",
    [
        {"excerpts": [_excerpt(ts="t" * 65)]},
        {"excerpts": [_excerpt(user_id="u" * 513)]},
        {"excerpts": [_excerpt(project="p" * 513)]},
        {"excerpts": [_excerpt(session_id="s" * 513)]},
        {"excerpts": [_excerpt(agent_id="a" * 513)]},
        {"excerpts": [_excerpt(parent_agent_id="a" * 513)]},
        {"excerpts": [_excerpt(correlation_id="c" * 513)]},
        {"excerpts": [_excerpt(tool="t" * 65)]},
        {"excerpts": [_excerpt(excerpt="x" * 8001)]},
        {"excerpts": [_excerpt() for _ in range(65)]},
    ],
    ids=[
        "ts",
        "user_id",
        "project",
        "session_id",
        "agent_id",
        "parent_agent_id",
        "correlation_id",
        "tool",
        "excerpt_text",
        "excerpt_count",
    ],
)
async def test_an_oversize_excerpt_body_is_a_422(make_service: ServiceFactory, body: dict) -> None:
    client = await make_service()
    assert (await client.post("/v1/capture/excerpts", headers=AUTH, json=body)).status_code == 422


async def test_the_turn_body_still_refuses_an_excerpt_field(make_service: ServiceFactory) -> None:
    client = await make_service()
    response = await client.post(
        "/v1/capture", headers=AUTH, json={"turns": [_turn(excerpt="smuggled")]}
    )
    assert response.status_code == 422


async def test_docs_sync_applies_then_skips_an_unchanged_document(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    row = {
        "user_id": "u",
        "project": "/p",
        "doc_path": "CLAUDE.md",
        "kind": "content",
        "content": "# Rules\nbe kind",
        "doc_hash": "h1",
        "source_session": None,
        "ts": _NOW,
    }
    assert (await client.post("/v1/docs/sync", headers=AUTH, json={"rows": [row]})).json() == {
        "applied": 1,
        "unchanged": 0,
        "failed": 0,
    }
    assert (await client.post("/v1/docs/sync", headers=AUTH, json={"rows": [row]})).json()[
        "unchanged"
    ] == 1


async def test_a_failed_doc_sync_is_a_retryable_503(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    monkeypatch.setattr(service_app, "sync_docs", AsyncMock(return_value=None))
    assert (await client.post("/v1/docs/sync", headers=AUTH, json={"rows": []})).status_code == 503


# ─── the identity mirror, the policy and the outbox ───────────────────────────


def _principal(**over: Any) -> dict[str, Any]:
    return {
        "enabled": True,
        "approvedAt": _NOW,
        "role": "user",
        "orgId": "org-1",
        "memoryEnabled": True,
        "memorySelfEnabled": True,
        "memoryAdminEnabled": True,
        "sessionContentOptIn": True,
        "captureUnattributedEnabled": False,
        "agentMemoryOptInAt": None,
        "usefulnessJudgeOptInAt": None,
        "usefulnessJudgeEnabledAt": None,
        "usefulnessCrosscheckOptInAt": None,
        "usefulnessJudgeEnabled": False,
        "links": {"/work/repo": "git:example.com/repo"},
        "projects": [
            {
                "project": "/work/repo",
                "enabled": True,
                "injectDisabled": False,
                "captureEnabled": True,
                "deepMemoryEnabled": False,
                "deepMemoryDisabled": False,
            }
        ],
        **over,
    }


async def test_principals_and_orgs_are_mirrored_idempotently_and_deleted(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    put = await client.put("/v1/principals/user-1", headers=AUTH, json=_principal())
    assert put.json() == {"changed": True}
    assert (await client.put("/v1/principals/user-1", headers=AUTH, json=_principal())).json() == {
        "changed": False
    }
    assert (
        await client.put("/v1/principals/user-1", headers=AUTH, json=_principal(enabled=False))
    ).json() == {"changed": True}
    org = await client.put(
        "/v1/principals/orgs/org-1", headers=AUTH, json={"memoryEnabled": True, "active": True}
    )
    assert org.json() == {"changed": True}
    async with get_memory_sessionmaker()() as session:
        principal = await session.get(MemoryPrincipal, "user-1")
        assert principal is not None and principal.enabled is False
        assert await session.get(MemoryPrincipalOrg, "org-1") is not None
    assert (await client.delete("/v1/principals/user-1", headers=AUTH)).json() == {"deleted": True}
    assert (await client.delete("/v1/principals/user-1", headers=AUTH)).json() == {"deleted": True}
    assert (await client.delete("/v1/principals/orgs/org-1", headers=AUTH)).json() == {
        "deleted": True
    }
    async with get_memory_sessionmaker()() as session:
        assert await session.get(MemoryPrincipal, "user-1") is None
        assert await session.get(MemoryPrincipalOrg, "org-1") is None


async def test_the_fallback_summarizer_flag_defaults_closed_and_is_mirrored(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    assert "summarizerFallbackAllowed" not in _principal()
    assert (await client.put("/v1/principals/user-1", headers=AUTH, json=_principal())).json() == {
        "changed": True
    }
    async with get_memory_sessionmaker()() as session:
        principal = await session.get(MemoryPrincipal, "user-1", populate_existing=True)
        assert principal is not None and principal.summarizerFallbackAllowed is False
    allowed = _principal(summarizerFallbackAllowed=True)
    assert (await client.put("/v1/principals/user-1", headers=AUTH, json=allowed)).json() == {
        "changed": True
    }
    async with get_memory_sessionmaker()() as session:
        principal = await session.get(MemoryPrincipal, "user-1", populate_existing=True)
        assert principal is not None and principal.summarizerFallbackAllowed is True
    assert (await client.put("/v1/principals/user-1", headers=AUTH, json=_principal())).json() == {
        "changed": True
    }, "an older push that omits the flag closes it again"


async def test_a_principal_body_naming_another_user_is_refused(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    response = await client.put(
        "/v1/principals/user-1", headers=AUTH, json=_principal(userId="someone-else")
    )
    assert response.status_code == 422


async def test_prune_removes_every_mirror_row_the_inventory_no_longer_lists(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    for user in ("keep", "drop"):
        await client.put(f"/v1/principals/{user}", headers=AUTH, json=_principal(orgId=None))
    pruned = await client.post(
        "/v1/principals/prune", headers=AUTH, json={"user_ids": ["keep"], "org_ids": []}
    )
    assert pruned.json() == {"removed": 1}
    async with get_memory_sessionmaker()() as session:
        assert {r.userId for r in await session.scalars(select(MemoryPrincipal))} == {"keep"}


async def test_project_sources_are_declared_idempotently_and_listed_by_kind(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    declaration = {
        "user_id": "u1",
        "project": "git:host/repo",
        "source_project": "git:host/sub",
        "submodule_path": "vendor/sub",
        "branch": "main",
    }
    first = await client.put("/v1/project-sources", headers=AUTH, json=declaration)
    again = await client.put("/v1/project-sources", headers=AUTH, json=declaration)
    assert first.status_code == again.status_code == 200
    assert first.json()["id"] == again.json()["id"]
    listed = await client.get(
        "/v1/project-sources", headers=AUTH, params={"user_id": "u1", "kind": "submodule-auto"}
    )
    assert listed.json() == {"sources": {"git:host/repo": ["git:host/sub"]}}
    manual = await client.get(
        "/v1/project-sources", headers=AUTH, params={"user_id": "u1", "kind": "manual"}
    )
    assert manual.json() == {"sources": {}}
    other = await client.get("/v1/project-sources", headers=AUTH, params={"user_id": "u2"})
    assert other.json() == {"sources": {}}


async def test_a_declaration_that_loses_a_concurrent_insert_is_a_409_and_writes_nothing(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    lost = AsyncMock(side_effect=IntegrityError("INSERT", {}, Exception("unique")))
    monkeypatch.setattr(service_app, "upsert_project_source_declaration", lost)
    response = await client.put(
        "/v1/project-sources",
        headers=AUTH,
        json={"user_id": "u1", "project": "git:host/repo", "source_project": "git:host/sub"},
    )
    assert response.status_code == 409
    assert response.json() == {"detail": "declaration lost a concurrent insert"}
    lost.assert_awaited_once()
    listed = await client.get("/v1/project-sources", headers=AUTH, params={"user_id": "u1"})
    assert listed.json() == {"sources": {}}


async def test_the_pushed_policy_is_committed_and_warms_this_process(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    assert gateway_policy.current_policy().sessionCaptureEnabled is False
    overrides = {"anthropic": {"claude-x": {"input": 1.5, "output": 7.5}}}
    response = await client.put(
        "/v1/policy",
        headers=AUTH,
        json={"sessionCaptureEnabled": True, "priceOverrides": overrides},
    )
    assert response.json() == {"ok": True}
    assert gateway_policy.current_policy().sessionCaptureEnabled is True
    async with get_memory_sessionmaker()() as session:
        row = await session.get(MemoryGatewayPolicy, 1)
        assert row is not None and row.priceOverrides == overrides


async def test_events_are_listed_oldest_first_then_acked_once(make_service: ServiceFactory) -> None:
    client = await make_service()
    for n in range(3):
        await emit_memory_event(
            get_memory_sessionmaker(),
            kind="memoryLowConfidence",
            severity="warning",
            audience="admins",
            title=f"event {n}",
            message="m",
            dedupe_key=f"d{n}",
        )
    listed = (await client.get("/v1/events", headers=AUTH, params={"limit": 2})).json()["events"]
    assert [e["title"] for e in listed] == ["event 0", "event 1"]
    assert {"id", "kind", "severity", "audience", "subject_user_id", "dedupe_key"} <= listed[
        0
    ].keys()
    ids = [e["id"] for e in listed]
    assert (await client.post("/v1/events/ack", headers=AUTH, json={"ids": ids})).json() == {
        "acked": 2
    }
    assert (await client.post("/v1/events/ack", headers=AUTH, json={"ids": ids})).json() == {
        "acked": 0
    }
    rest = (await client.get("/v1/events", headers=AUTH)).json()["events"]
    assert [e["title"] for e in rest] == ["event 2"]
    assert (await client.get("/v1/events", headers=AUTH, params={"limit": 0})).status_code == 422


# ─── the admin surface ────────────────────────────────────────────────────────

_ADMIN = {
    "user_id": "admin-1",
    "role": "master_admin",
    "auth_enabled": True,
    "can_read_all": True,
    "is_master_admin": True,
    "read_only": False,
    "impersonating": False,
}
_MEMBER = {
    **_ADMIN,
    "user_id": "m",
    "role": "user",
    "can_read_all": False,
    "is_master_admin": False,
}


def _as(actor: dict[str, Any]) -> dict[str, str]:
    return {**AUTH, "X-Memory-Actor": json.dumps(actor)}


async def test_a_json_operation_answers_result_and_audit(make_service: ServiceFactory) -> None:
    client = await make_service()
    response = await client.get("/v1/admin/consolidation/dead-letter", headers=_as(_ADMIN))
    assert response.status_code == 200
    assert set(response.json()) == {"result", "audit"} and response.json()["audit"] == []


async def test_the_actor_may_travel_in_an_envelope_instead_of_the_header(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    envelope = await client.request(
        "GET", "/v1/admin/consolidation/dead-letter", headers=AUTH, json={"actor": _ADMIN}
    )
    assert envelope.status_code == 200
    posted = await client.post(
        "/v1/admin/dedup-sweep",
        headers=AUTH,
        json={"actor": _ADMIN, "body": {"userId": "nobody", "dryRun": True}},
    )
    assert posted.status_code == 200, posted.text
    via_header = await client.post(
        "/v1/admin/dedup-sweep", headers=_as(_ADMIN), json={"userId": "nobody", "dryRun": True}
    )
    assert via_header.json()["result"] == posted.json()["result"]


async def test_a_missing_or_invalid_actor_is_a_422_that_echoes_no_input(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    assert (
        await client.get("/v1/admin/consolidation/dead-letter", headers=AUTH)
    ).status_code == 422
    bad = await client.get(
        "/v1/admin/consolidation/dead-letter",
        headers={**AUTH, "X-Memory-Actor": json.dumps({**_ADMIN, "role": 7, "secret": "leak-me"})},
    )
    assert bad.status_code == 422 and "leak-me" not in bad.text
    not_json = await client.get(
        "/v1/admin/consolidation/dead-letter", headers={**AUTH, "X-Memory-Actor": "{"}
    )
    assert not_json.status_code == 422


async def test_an_operations_own_policy_is_enforced_whatever_the_caller_forgot(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    denied = await client.get("/v1/admin/consolidation/dead-letter", headers=_as(_MEMBER))
    assert denied.status_code == 403 and "Admin or auditor" in denied.json()["detail"]
    master_only = await client.post("/v1/admin/consolidation/1/requeue", headers=_as(_MEMBER))
    assert master_only.status_code == 403


async def test_path_parameters_and_validation_errors_reach_the_operation(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    missing = await client.post("/v1/admin/consolidation/1/requeue", headers=_as(_ADMIN))
    assert missing.status_code == 404
    not_int = await client.post("/v1/admin/consolidation/abc/requeue", headers=_as(_ADMIN))
    assert not_int.status_code == 422
    bad_body = await client.post("/v1/admin/dedup-sweep", headers=_as(_ADMIN), json={"wrong": 1})
    assert bad_body.status_code == 422


async def test_every_registry_operation_is_mounted_with_its_method_and_path(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    for op in ADMIN_OPERATIONS.values():
        path = op.path.replace("{job_id}", "1").replace("{labelId}", "1").replace("{user_id}", "u")
        response = await client.request(op.method.upper(), path, headers=_as(_MEMBER))
        assert response.status_code != 405, op.op_id
        assert not (response.status_code == 404 and response.json().get("detail") == "Not Found"), (
            op.op_id
        )


async def test_a_binary_operation_carries_its_audit_rows_in_a_header(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    audit = (AuditEvent("memory.export", "user", "u", after={"count": 3}),)
    monkeypatch.setattr(
        service_app,
        "admin_binary",
        AsyncMock(
            return_value=AdminBinary(b"zip-bytes", "application/zip", {"X-Name": "x"}, audit)
        ),
    )
    response = await client.get("/v1/admin/export", headers=_as(_ADMIN))
    assert (
        response.content == b"zip-bytes" and response.headers["content-type"] == "application/zip"
    )
    assert response.headers["x-name"] == "x"
    assert json.loads(response.headers["x-memory-audit"]) == [
        {
            "action": "memory.export",
            "target_type": "user",
            "target_id": "u",
            "before": None,
            "after": {"count": 3},
        }
    ]


async def test_a_stream_operation_relays_its_chunks_and_releases_when_done(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    released: list[bool] = []

    async def chunks() -> AsyncIterator[bytes]:
        yield b"one\n"
        yield b"two\n"

    monkeypatch.setattr(
        service_app,
        "admin_stream",
        AsyncMock(
            return_value=AdminStream(
                chunks(),
                "text/plain",
                {},
                (AuditEvent("memory.usefulness.export", "user"),),
                lambda: released.append(True),
            )
        ),
    )
    response = await client.get("/v1/admin/embedder/logs/stream", headers=_as(_ADMIN))
    assert response.text == "one\ntwo\n"
    assert json.loads(response.headers["x-memory-audit"])[0]["action"] == "memory.usefulness.export"
    assert released == [True]


async def test_an_audit_header_past_its_bound_fails_the_call_and_still_releases_the_stream(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    released: list[bool] = []
    huge = (AuditEvent("memory.x", "user", after={"blob": "x" * 5000}),)

    async def chunks() -> AsyncIterator[bytes]:
        yield b"never sent"

    monkeypatch.setattr(
        service_app,
        "admin_stream",
        AsyncMock(
            return_value=AdminStream(
                chunks(), "text/plain", {}, huge, lambda: released.append(True)
            )
        ),
    )
    response = await client.get("/v1/admin/embedder/logs/stream", headers=_as(_ADMIN))
    assert response.status_code == 500
    assert released == [True]


async def test_an_operation_error_keeps_its_status_detail_and_headers(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memtrunk_memory.admin.envelope import MemoryAdminError

    client = await make_service()
    monkeypatch.setattr(
        service_app,
        "admin_call",
        AsyncMock(side_effect=MemoryAdminError(429, "slow down", {"Retry-After": "7"})),
    )
    response = await client.get("/v1/admin/settings", headers=_as(_ADMIN))
    assert response.status_code == 429 and response.json() == {"detail": "slow down"}
    assert response.headers["retry-after"] == "7"


async def test_the_observability_snapshot_and_meta_reads_serve_the_gateway_port(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    snapshot = (await client.get("/v1/admin/observability/snapshot", headers=AUTH)).json()
    assert snapshot.keys() == {"consolidation_counts", "embed_worker", "embedder_health", "errors"}
    assert (await client.get("/v1/admin/meta/purge-tables", headers=AUTH)).json() == {
        "tables": list(PURGE_TABLES)
    }
    thresholds = (await client.get("/v1/admin/meta/dedup-thresholds", headers=AUTH)).json()
    assert thresholds == {"candidateFloor": 0.78, "semanticDuplicateCeiling": 0.995}
    meta = (await client.get("/v1/admin/meta/summarizer-meta", headers=AUTH)).json()
    assert meta["providers"] == ["anthropic", "gemini", "openai"] and "digest" in meta["tasks"]
    labels = (await client.get("/v1/admin/meta/worker-labels", headers=AUTH)).json()
    assert "MemoryEnrichment" in labels["roleLabels"] and labels["watchdogLabel"]
    settings = (await client.get("/v1/admin/meta/settings-snapshot", headers=AUTH)).json()
    assert settings["memoryInjectionEventRetentionDays"] == 30
    assert (await client.get("/v1/admin/meta/pending-endpoints", headers=AUTH)).json() == {
        "rows": []
    }


async def test_store_endpoint_seals_a_key_and_reports_whether_it_stored(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = await make_service()
    store = AsyncMock(return_value=True)
    monkeypatch.setattr(service_app, "memory_store_endpoint", store)
    body = {
        "user_id": "u",
        "task": "digest",
        "candidate_id": "c1",
        "provider": "openai",
        "base_url": None,
        "api_key": "sk-test",
    }
    response = await client.post("/v1/admin/meta/store-endpoint", headers=AUTH, json=body)
    assert response.json() == {"stored": True}
    store.assert_awaited_once_with(**body)
    assert "sk-test" not in response.text


# ─── MCP ──────────────────────────────────────────────────────────────────────


def _rpc(method: str, rpc_id: int | None = 1, **params: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
    if rpc_id is not None:
        message["id"] = rpc_id
    return message


async def _mcp_headers() -> dict[str, str]:
    from memtrunk_memory import auth

    created = await auth.create_service_api_key(user_id="mcp-user")
    return {"Authorization": f"Bearer {created.key}"}


async def test_mcp_initialize_lists_seven_tools_for_a_service_key(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    headers = await _mcp_headers()
    init = (await client.post("/mcp", headers=headers, json=_rpc("initialize"))).json()
    assert init["result"]["serverInfo"]["name"] == "memtrunk-memory"
    tools = (await client.post("/mcp", headers=headers, json=_rpc("tools/list", 2))).json()
    assert [t["name"] for t in tools["result"]["tools"]] == [
        "memory_recall",
        "memory_remember",
        "memory_capture_turn",
        "memory_consolidate",
        "memory_entities",
        "memory_graph",
        "memory_status",
    ]
    assert (await client.post("/mcp", headers=headers, json=_rpc("ping", 3))).json()["result"] == {}


async def test_mcp_runs_a_tool_as_the_keys_user(make_service: ServiceFactory) -> None:
    client = await make_service()
    headers = await _mcp_headers()
    status = _rpc("tools/call", 4, name="memory_status", arguments={})
    reply = (await client.post("/mcp", headers=headers, json=status)).json()["result"]
    assert reply["isError"] is False and reply["structuredContent"]["userId"] == "mcp-user"
    remember = _rpc(
        "tools/call", 5, name="memory_remember", arguments={"content": "Tabs are preferred."}
    )
    stored = (await client.post("/mcp", headers=headers, json=remember)).json()["result"]
    (memory_id,) = stored["structuredContent"]["remembered_ids"]
    async with get_memory_sessionmaker()() as session:
        row = await session.get(SessionMemory, memory_id)
    assert row is not None and row.userId == "mcp-user"


async def test_mcp_with_a_gateway_token_needs_the_user_header(make_service: ServiceFactory) -> None:
    client = await make_service()
    refused = await client.post("/mcp", headers=AUTH, json=_rpc("ping"))
    assert refused.status_code == 400
    served = await client.post(
        "/mcp", headers={**AUTH, "X-Memory-User-Id": "u-1"}, json=_rpc("ping")
    )
    assert served.json()["result"] == {}


async def test_mcp_protocol_errors_are_json_rpc_errors(make_service: ServiceFactory) -> None:
    client = await make_service()
    headers = await _mcp_headers()
    parse = await client.post("/mcp", headers=headers, content=b"{")
    assert parse.status_code == 200 and parse.json()["error"]["code"] == -32700
    unknown = (await client.post("/mcp", headers=headers, json=_rpc("nope"))).json()
    assert unknown["error"]["code"] == -32601
    bad_tool = (
        await client.post("/mcp", headers=headers, json=_rpc("tools/call", name="memory_delete"))
    ).json()
    assert bad_tool["error"]["code"] == -32602
    bad_args = (
        await client.post(
            "/mcp",
            headers=headers,
            json=_rpc("tools/call", name="memory_recall", arguments={"k": "x"}),
        )
    ).json()
    assert (
        bad_args["error"]["code"] == -32602
        and "x" not in bad_args["error"]["message"].split("(")[0]
    )
    envelope = (await client.post("/mcp", headers=headers, json={"id": 1})).json()
    assert envelope["error"]["code"] == -32600


async def test_mcp_notifications_and_batches(make_service: ServiceFactory) -> None:
    client = await make_service()
    headers = await _mcp_headers()
    notified = await client.post(
        "/mcp", headers=headers, json=_rpc("notifications/initialized", None)
    )
    assert notified.status_code == 202
    batch = await client.post(
        "/mcp",
        headers=headers,
        json=[_rpc("ping", 1), _rpc("notifications/x", None), _rpc("ping", 2)],
    )
    assert [r["id"] for r in batch.json()] == [1, 2]
    assert (await client.post("/mcp", headers=headers, json=[])).json()["error"]["code"] == -32600
    only_notices = await client.post("/mcp", headers=headers, json=[_rpc("n", None)])
    assert only_notices.status_code == 202
    assert (await client.get("/mcp", headers=headers)).status_code == 405


async def test_ingest_by_service_key_fixes_the_user_to_the_keys_owner(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    headers = await _mcp_headers()
    body = {
        "remember": True,
        "tier": "semantic",
        "concepts": ["k"],
        "turns": [{"role": "assistant", "content": "The key owner prefers tabs."}],
    }
    ok = await client.post("/v1/ingest", headers=headers, json=body)
    assert ok.status_code == 200, ok.text
    async with get_memory_sessionmaker()() as session:
        row = await session.get(SessionMemory, ok.json()["remembered_ids"][0])
    assert row is not None and row.userId == "mcp-user"
    own = await client.post("/v1/ingest", headers=headers, json={**body, "user_id": "mcp-user"})
    assert own.status_code == 200
    other = await client.post(
        "/v1/ingest", headers=headers, json={**body, "user_id": "someone-else"}
    )
    assert other.status_code == 403
    assert (await client.post("/v1/ingest", headers=headers, json=[1])).status_code == 422


async def test_a_service_key_never_honors_a_user_header_or_argument_naming_another_user(
    make_service: ServiceFactory,
) -> None:
    from memtrunk_memory import auth

    client = await make_service()
    alice = {
        "Authorization": f"Bearer {(await auth.create_service_api_key(user_id='alice')).key}",
        auth.USER_HEADER: "bob",
    }

    def call(rpc_id: int, name: str, **arguments: Any) -> dict[str, Any]:
        return _rpc("tools/call", rpc_id, name=name, arguments={"user_id": "bob", **arguments})

    status = (await client.post("/mcp", headers=alice, json=call(1, "memory_status"))).json()
    assert status["result"]["structuredContent"]["userId"] == "alice"
    remember = call(2, "memory_remember", content="Alice prefers tabs.")
    stored = (await client.post("/mcp", headers=alice, json=remember)).json()
    assert stored["result"]["isError"] is False
    recall = await client.post("/mcp", headers=alice, json=call(3, "memory_recall", query="tabs"))
    assert recall.json()["result"]["isError"] is False
    turns = [{"role": "assistant", "content": "Alice also prefers spaces."}]
    body = {"remember": True, "tier": "semantic", "concepts": ["k"], "turns": turns}
    ingested = await client.post("/v1/ingest", headers=alice, json=body)
    assert ingested.status_code == 200, ingested.text
    async with get_memory_sessionmaker()() as session:
        owners = set((await session.scalars(select(SessionMemory.userId))).all())
    assert owners == {"alice"}


async def test_a_validation_error_names_the_field_and_never_echoes_the_value(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    turn = _turn(content=["secret-conversation-text"])
    response = await client.post("/v1/capture", headers=AUTH, json={"turns": [turn]})
    assert response.status_code == 422
    assert "secret-conversation-text" not in response.text
    (problem,) = response.json()["detail"]
    assert problem["loc"] == ["body", "turns", 0, "content"] and set(problem) == {
        "type",
        "loc",
        "msg",
    }
    key_body = {
        "user_id": "u",
        "task": "digest",
        "candidate_id": "c",
        "provider": "openai",
        "api_key": ["sk-leak"],
    }
    leaked = await client.post("/v1/admin/meta/store-endpoint", headers=AUTH, json=key_body)
    assert leaked.status_code == 422 and "sk-leak" not in leaked.text
