"""Direct capture and a duplicate sweep use different consent checks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError

from memtrunk_memory.clients.embedder_client import current_embedder_model, embed_documents_off_loop
from memtrunk_memory.ingestion import direct_ingest, enrichment, job_send_scope
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.repositories import memory_injection_query, principals
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.dedup_label_batch import DedupLabelBatch
from memtrunk_memory.shared.memory_service_wire import IngestServiceRequest
from memtrunk_memory.shared.models import MemoryCaptureTurn, MemoryInjectionQuery
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import OrgSnapshot, PrincipalSnapshot, ProjectStateSnapshot
from tests import send_gate_support, test_send_gate_dedup_sweep as sweep
from tests.dedup_sweep_support import MARIA, PRIYA
from tests.erase_race_support import PROJECT, USER
from tests.settings_support import reset_settings_caches
from tests.test_enrichment_memory_off import (
    _DEEP_FORBID,
    _OFF_STATES,
    _closed_orgs,
    _memories,
    _text,
    _turns,
)
from tests.test_principal_delete_memory_off import (
    _ON,
    _PROJECT,
    _delete,
    _hold,
    _prune,
    _push,
    _rows,
)

sm = sweep.sm


def _sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()


@pytest.mark.parametrize("state", _OFF_STATES)
@pytest.mark.parametrize("project", [PROJECT, None])
async def test_capture_needs_memory_even_with_consent(db_engine, monkeypatch, state, project):
    _sign_in(monkeypatch)
    await _closed_orgs()
    consent = {"sessionContentOptIn": True, "captureUnattributedEnabled": True}
    await _push(USER, **consent, **_OFF_STATES[state])
    request = IngestServiceRequest(
        user_id=USER,
        project=project,
        session_content_opt_in=True,
        check_capture_consent=project is not None,
        turns=[{"role": "user", "content": "A synthetic turn"}],
    )
    with pytest.raises(direct_ingest.DirectIngestConsentError, match="Memory is turned off"):
        await direct_ingest.execute_service_ingest(request)
    async with get_memory_sessionmaker()() as session:
        assert await session.scalar(select(MemoryCaptureTurn.id)) is None

    await _push(USER, **consent, **_DEEP_FORBID)
    assert (await direct_ingest.execute_service_ingest(request)).ingested_turns == 1
    async with get_memory_sessionmaker()() as session:
        assert await session.scalar(select(MemoryCaptureTurn.content)) == "A synthetic turn"


@pytest.mark.parametrize("how", ["delete", "prune"])
@pytest.mark.parametrize("scope", ["user", "org"])
async def test_a_deep_forbid_survives_removal_until_a_new_grant(sm, monkeypatch, how, scope):
    await sweep._store_pairs()
    _sign_in(monkeypatch)
    if scope == "org":
        async with sm() as session, session.begin():
            org = OrgSnapshot(
                "team", memoryEnabled=True, active=True, memoryDefaults=_DEEP_FORBID["memoryGrants"]
            )
            await principals.upsert_org(session, org)
        await _push(USER, orgId="team")
    else:
        await _push(USER, **_DEEP_FORBID)

    server = sweep.Server(adjudicator=[sweep.DUPLICATES])
    sweep._serve(monkeypatch, server)
    monkeypatch.setattr(send_gate_support, "MODEL", current_embedder_model())
    embedders = send_gate_support.Embedders(monkeypatch)

    async def label(_session: Any, batch: DedupLabelBatch) -> None:
        texts = [claim.text for claim in batch.claims]
        await embed_documents_off_loop(embedders.router, texts, log_prefix="label")

    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [extensions.MemoryExtension(dedup_labels=label)])
    assert (await sweep._sweep(sm))["reason"] == sweep.OFF
    if how == "delete":
        await _delete(USER)
    else:
        assert await _prune() == (2 if scope == "org" else 1, {USER})
    report = await sweep._sweep(sm)
    assert (server.bodies, embedders.requests, report["reason"]) == ([], [], sweep.OFF)
    assert await sweep._untouched()
    kept = await _rows()
    assert kept[USER]["memoryGrants"] == {}
    assert kept[USER]["orgId"] is None
    await _delete(USER)
    assert await _prune() == (int(scope == "org" and how == "delete"), set())
    assert await _rows() == kept

    await _push(USER, **_DEEP_FORBID)
    assert (await sweep._sweep(sm))["reason"] == sweep.OFF
    assert (server.calls, embedders.requests) == ([], [])
    await _push(USER)
    assert (await sweep._sweep(sm))["merged"] == 2
    assert server.calls == ["adjudicator"]
    assert MARIA in server.bodies[0] and PRIYA in server.bodies[0]
    assert any(text in (MARIA, PRIYA) for _, texts in embedders.requests for text in texts)


@pytest.mark.parametrize("how", ["delete", "prune"])
@pytest.mark.parametrize("restored", [True, False], ids=["restored", "omitted"])
async def test_enrichment_retry_reads_the_new_project_switch(db_engine, monkeypatch, how, restored):
    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", "0")
    _sign_in(monkeypatch)
    embedders = send_gate_support.Embedders(monkeypatch)
    monkeypatch.setattr(enrichment, "get_embedder", lambda: embedders.router)
    await _push(USER)
    await _hold(USER)
    blocked = ProjectStateSnapshot(_PROJECT, False, True, True, False, False)

    async def replace_before_retry(_texts: list[str]) -> int:
        if len(embedders.requests) > 1:
            return 200
        await _push(USER, projects=(blocked,))
        if how == "delete":
            await _delete(USER)
        else:
            await _prune()
        await _push(USER, projects=(blocked,) if restored else ())
        return 503

    embedders.on_request = replace_before_retry
    maker = get_memory_sessionmaker()
    count = await enrichment.enrich_batch(maker)
    turn = [f"turn of {USER}"]
    assert [texts for _, texts in embedders.requests] == ([turn] if restored else [turn, turn])
    assert count == int(not restored)
    if restored:
        await _push(USER)
        assert await enrichment.enrich_batch(maker) == 1
        assert embedders.requests[-1][1] == turn


async def test_chunk_backfill_keeps_its_owner_only_check(db_engine, monkeypatch):
    monkeypatch.setenv("MEMORY_CHUNK_MIN_CONTENT_CHARS", "5")
    _sign_in(monkeypatch)
    embedders = send_gate_support.Embedders(monkeypatch)
    blocked = ProjectStateSnapshot(_PROJECT, False, True, True, False, False)
    await _push(USER, projects=(blocked,))
    await _push("other")
    await _memories(USER, "other", embedded=True)
    count = await enrichment._backfill_chunks(
        get_memory_sessionmaker(), embedder=embedders.router, model=send_gate_support.MODEL
    )
    assert [texts for _, texts in embedders.requests] == [[_text(USER, 0)], [_text("other", 1)]]
    assert count == 2


async def test_later_owner_blocks_a_mixed_retry(db_engine, monkeypatch):
    monkeypatch.setenv("MEMORY_MIN_CONTENT_CHARS", "0")
    _sign_in(monkeypatch)
    embedders = send_gate_support.Embedders(monkeypatch)
    monkeypatch.setattr(enrichment, "get_embedder", lambda: embedders.router)
    await _push("first")
    await _push("last")
    await _turns("first", "last")

    async def restrict_last(_texts: list[str]) -> int:
        if len(embedders.requests) > 1:
            return 200
        blocked = ProjectStateSnapshot(_PROJECT, False, True, True, False, False)
        await _push("last", projects=(blocked,))
        return 503

    embedders.on_request = restrict_last
    maker = get_memory_sessionmaker()
    count = await enrichment.enrich_batch(maker)
    assert [texts for _, texts in embedders.requests] == [[_text("first", 0), _text("last", 1)]]
    assert count == 0
    assert await enrichment.enrich_batch(maker) == 1
    assert embedders.requests[-1][1] == [_text("first", 0)]


async def test_direct_capture_takes_consent_locks_before_the_session_twin_lock(db_file, monkeypatch):
    _sign_in(monkeypatch)
    await _push(USER, sessionContentOptIn=True)
    request = IngestServiceRequest(
        user_id=USER,
        project=PROJECT,
        session_id="synthetic-session",
        session_content_opt_in=True,
        turns=[{"role": "user", "content": "A synthetic turn"}],
    )
    session = get_memory_sessionmaker()()
    pg = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
    monkeypatch.setattr(session, "get_bind", lambda: pg)
    monkeypatch.setattr(session, "bind", pg)
    monkeypatch.setattr(direct_ingest, "get_memory_sessionmaker", lambda: lambda: session)
    calls = []
    execute = session.execute

    async def record_lock(writer, statement, params):
        calls.append((writer.sync_session.get_transaction(), str(statement), params))

    async def record_sql(statement, params=None, **kwargs):
        if str(statement).startswith("SELECT pg_advisory"):
            await record_lock(session, statement, params)
            return None
        if statement.is_insert:
            calls.append((session.sync_session.get_transaction(), "insert", {}))
        return await execute(statement, params, **kwargs)

    monkeypatch.setattr("memtrunk_memory.repositories.lock_wait.wait_for_lock", record_lock)
    monkeypatch.setattr(session, "execute", record_sql)
    assert (await direct_ingest.execute_service_ingest(request)).ingested_turns == 1
    transaction = calls[0][0]
    assert transaction is not None
    assert calls == [
        (transaction, "SELECT pg_advisory_xact_lock_shared(1, 0)", {}),
        (transaction, "SELECT pg_advisory_xact_lock(2, hashtext(:owner))", {"owner": USER}),
        (
            transaction,
            "SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))",
            {"key": f"{USER}:synthetic-session"},
        ),
        (transaction, "insert", {}),
    ]


@pytest.mark.parametrize("stage", ["read", "insert"])
async def test_capture_holds_one_snapshot_through_insert(db_file, monkeypatch, stage):
    _sign_in(monkeypatch)
    await _push(USER, sessionContentOptIn=True, memorySelfEnabled=stage == "insert")
    request = IngestServiceRequest(
        user_id=USER,
        project=PROJECT,
        session_content_opt_in=True,
        turns=[{"role": "user", "content": "A waiting turn"}],
    )
    blocked = []
    target, name = (direct_ingest, "get_principal_dict") if stage == "read" else (
        direct_ingest.capture_inbox, "insert_turns"
    )
    original = getattr(target, name)

    async def race(*args, **kwargs):
        if stage == "read":
            previous = await original(*args, **kwargs)
        try:
            async with get_memory_sessionmaker()() as other, other.begin():
                await other.execute(text("PRAGMA busy_timeout = 0"))
                await principals.upsert_principal(other, PrincipalSnapshot(userId=USER, **_ON))
        except OperationalError as error:
            assert "locked" in str(error)
            blocked.append(True)
        return previous if stage == "read" else await original(*args, **kwargs)

    monkeypatch.setattr(target, name, race)
    if stage == "read":
        with pytest.raises(direct_ingest.DirectIngestConsentError, match="Memory is turned off"):
            await direct_ingest.execute_service_ingest(request)
    else:
        assert (await direct_ingest.execute_service_ingest(request)).ingested_turns == 1
    assert blocked == [True]
    assert await _push(USER)
    async with get_memory_sessionmaker()() as session:
        assert bool(await session.scalar(select(MemoryCaptureTurn.id))) == (stage == "insert")


async def test_a_send_reads_the_off_state_and_the_project_switches_at_once(db_file, monkeypatch):
    _sign_in(monkeypatch)
    await _push(USER, projects=(ProjectStateSnapshot(_PROJECT, False, True, True, False, False),))
    original = job_send_scope.load_inject_scopes
    attempted = []

    async def delete_first(*args, **kwargs):
        attempted.append(True)
        try:
            async with get_memory_sessionmaker()() as other, other.begin():
                await other.execute(text("PRAGMA busy_timeout = 0"))
                await principals.delete_principal(other, USER)
        except OperationalError as error:
            assert "locked" in str(error)
        return await original(*args, **kwargs)

    monkeypatch.setattr(job_send_scope, "load_inject_scopes", delete_first)
    with pytest.raises(job_send_scope.MemoryGateDiscard) as refused:
        await job_send_scope.require_owners_memory(
            get_memory_sessionmaker(), {USER}, [(USER, _PROJECT)]
        )
    assert (attempted, refused.value.error) == ([True], None)


@pytest.mark.parametrize("how", ["delete", "prune"])
async def test_pending_query_cannot_commit_after_removal(db_file, monkeypatch, how):
    _sign_in(monkeypatch)
    await _push(USER, sessionContentOptIn=True)
    original = memory_injection_query.record
    blocked = []

    async def remove():
        async with get_memory_sessionmaker()() as other, other.begin():
            await other.execute(text("PRAGMA busy_timeout = 0"))
            if how == "delete":
                await principals.delete_principal(other, USER)
            else:
                await principals.prune_orphans(other, user_ids=[], org_ids=[])

    async def race(*args, **kwargs):
        try:
            await remove()
        except OperationalError as error:
            assert "locked" in str(error)
            blocked.append(True)
        await original(*args, **kwargs)

    monkeypatch.setattr(memory_injection_query, "record", race)
    async with get_memory_sessionmaker()() as session:
        await recall_injection._persist_recall_query(
            session, 1, user_id=USER, session_id="s", project=PROJECT, query_text="A test query",
            raw_query="A test query", question_type=None, now="2026-08-18T00:00:00.000Z",
        )
        assert await session.scalar(select(MemoryInjectionQuery.text)) == "A test query"
    assert blocked == [True]
    await remove()
    await _push(USER, sessionContentOptIn=True)
    async with get_memory_sessionmaker()() as session:
        assert await session.scalar(select(MemoryInjectionQuery.id)) is None


@pytest.mark.parametrize("how", ["delete", "prune"])
@pytest.mark.parametrize("first", ["push", "remove"])
async def test_absent_owner_serializes_inserts_and_removal(db_file, monkeypatch, how, first):
    _sign_in(monkeypatch)
    blocked = ProjectStateSnapshot(PROJECT, False, True, True, False, False)
    snapshot = PrincipalSnapshot(userId=USER, **_ON, projects=(blocked,))
    maker = get_memory_sessionmaker()

    async def change(session, operation):
        if operation == "push":
            await principals.upsert_principal(session, snapshot)
        elif how == "delete":
            await principals.delete_principal(session, USER)
        else:
            await principals.prune_orphans(session, user_ids=[], org_ids=[])

    second = "remove" if first == "push" else "push"
    attempted = []
    async with maker() as writer, writer.begin():
        method = "execute" if first == "remove" and how == "delete" else "scalars"
        original = getattr(writer, method)

        async def compete(*args, **kwargs):
            if not attempted:
                attempted.append(second)
                with pytest.raises(OperationalError, match="locked"):
                    async with maker() as other, other.begin():
                        await other.execute(text("PRAGMA busy_timeout = 0"))
                        await change(other, second)
            return await original(*args, **kwargs)

        monkeypatch.setattr(writer, method, compete)
        await change(writer, first)
    assert attempted == [second]
    async with maker() as other, other.begin():
        await change(other, second)
    async with maker() as reader:
        live = await principals.get_principal(reader, USER)
        projects = await principals.get_disabled_projects(reader, USER)
        assert (live is not None) == (second == "push")
        assert projects == ({PROJECT} if second == "push" else set())
        assert await principals.hard_off_user_ids(reader, [USER]) == (
            {USER} if second == "remove" else set()
        )


@pytest.mark.parametrize("operation", ["push", "delete", "prune", "org", "drop_org", "capture"])
async def test_mirror_locks_precede_the_first_table_access(db_file, monkeypatch, operation):
    _sign_in(monkeypatch)
    calls = []

    async def record_lock(session, statement, params):
        calls.append((str(statement), params))

    monkeypatch.setattr("memtrunk_memory.repositories.lock_wait.wait_for_lock", record_lock)
    async with get_memory_sessionmaker()() as session, session.begin():
        pg = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
        monkeypatch.setattr(session, "get_bind", lambda: pg)
        execute = session.sync_session.execute

        def record_sql(*args, **kwargs):
            calls.append(("table", {}))
            return execute(*args, **kwargs)

        monkeypatch.setattr(session.sync_session, "execute", record_sql)
        if operation == "push":
            blocked = ProjectStateSnapshot(PROJECT, False, True, True, False, False)
            snapshot = PrincipalSnapshot(userId=USER, **_ON, projects=(blocked,))
            await principals.upsert_principal(session, snapshot)
        elif operation == "delete":
            await principals.delete_principal(session, USER)
        elif operation == "prune":
            await principals.prune_orphans(session, user_ids=[], org_ids=[])
        elif operation == "org":
            org = OrgSnapshot("team", memoryEnabled=False, active=True)
            await principals.upsert_org(session, org)
        elif operation == "drop_org":
            await principals.delete_org(session, "team")
        else:
            assert await principals.get_principal_dict(session, USER) is None
    assert ("table", {}) in calls
    if operation in ("org", "drop_org", "prune"):
        assert calls[0] == ("SELECT pg_advisory_xact_lock(1, 0)", {})
    else:
        assert calls[0] == ("SELECT pg_advisory_xact_lock_shared(1, 0)", {})
        assert calls[1] == ("SELECT pg_advisory_xact_lock(2, hashtext(:owner))", {"owner": USER})


@pytest.mark.parametrize("upgrade", [False, True], ids=["reverse", "upgrade"])
async def test_composed_consent_locks_never_wait_on_a_second_owner(db_file, monkeypatch, upgrade):
    maker = get_memory_sessionmaker()
    calls = []
    held = {}
    shared = "SELECT pg_advisory_xact_lock_shared(1, 0)"
    owner = "SELECT pg_advisory_xact_lock(2, hashtext(:owner))"
    try_shared = "SELECT pg_try_advisory_xact_lock_shared(1, 0)"
    try_owner = "SELECT pg_try_advisory_xact_lock(2, hashtext(:owner))"
    try_inventory = "SELECT pg_try_advisory_xact_lock(1, 0)"

    async def wait(session, statement, params):
        calls.append((str(statement), params))
        if "owner" in params:
            held[params["owner"]] = session

    def install(session):
        async def attempt(statement, params):
            calls.append((str(statement), params))
            if str(statement) == try_inventory:
                return all(holder is session for holder in held.values())
            return held.get(params.get("owner"), session) is session

        pg = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
        monkeypatch.setattr(session, "get_bind", lambda: pg)
        monkeypatch.setattr(session, "scalar", attempt)

    monkeypatch.setattr("memtrunk_memory.repositories.lock_wait.wait_for_lock", wait)
    async with maker() as left, maker() as right, left.begin():
        install(left)
        install(right)
        await principals.lock_consent(left, "a")
        async with right.begin():
            await principals.lock_consent(right, "b")
            for session, other in ((left, "b"), (right, "a")):
                with pytest.raises(RuntimeError, match="consent"):
                    await principals.lock_consent(session, None if upgrade else other)
        del held["b"]
        await principals.lock_consent(left, None if upgrade else "b")
    async with left.begin():
        await principals.lock_consent(left, "c")
    expected = [(shared, {}), (owner, {"owner": "a"}), (shared, {}), (owner, {"owner": "b"})]
    for key in ("b", "a", "b"):
        if upgrade:
            expected.append((try_inventory, {}))
        else:
            expected.extend([(try_shared, {}), (try_owner, {"owner": key})])
    assert calls == [*expected, (shared, {}), (owner, {"owner": "c"})]
