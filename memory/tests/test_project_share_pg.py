"""Live PostgreSQL proof that a manual leave wins against an automatic join.

Runs only when MEMTRUNK_TEST_PG_DIRECT_URL is set. The module creates its own scratch database
with the pool and principal tables only. SQLite cannot show these facts, because it has one writer:

* an automatic join and a leave of one user take turns, whichever starts first;
* the reserved prefix of a leave mark filters in SQL the way it does on SQLite.

Two processes run on one migrated database. Each has its own engine, saved blocks and settings
cache. A change that one commits is seen by the other at its next use of a saved block.

The last tests run the recall switch of linked keys and the view of the waiting turns on such a
database.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateIndex, CreateTable

from memtrunk_memory import api
from memtrunk_memory.admin import projects
from memtrunk_memory.injection import ledger_erase, recall_injection
from memtrunk_memory.repositories import memory_project_share as pool
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import (
    MemoryPrincipal,
    MemoryPrincipalProject,
    MemoryProjectShare,
)
from memtrunk_memory.shared.platform import engine as db_engine
from memtrunk_memory.shared.settings import get_memory_settings
from tests import awaiting_consolidation_scenarios as awaiting
from tests import linked_recall_scenarios as linked
from tests.project_pool_support import (
    ANN,
    BOB,
    OTHER_ORG,
    ask,
    hop,
    mine,
    saved,
    sent,
    setup,
    theirs,
)
from tests.settings_support import reset_settings_caches
from tests.test_ledger_erase_forms import _principal
from tests.test_migration_revisions_pg import _execute, _migrate, _url
from tests.test_recall_loop_scope import PROJECT, providers  # noqa: F401

pytestmark = pytest.mark.skipif(
    not os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL"),
    reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)",
)

OLD, NEW = "/work/old", "/work/new"


@pytest.fixture(scope="module")
def pool_url() -> Iterator[str]:
    name = f"mtshare_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        dialect = postgresql.dialect()
        for model in (MemoryProjectShare, MemoryPrincipal, MemoryPrincipalProject):
            table = model.__table__
            _execute(_url(name), str(CreateTable(table).compile(dialect=dialect)))
            for index in table.indexes:
                _execute(_url(name), str(CreateIndex(index).compile(dialect=dialect)))
        yield _url(name)
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest_asyncio.fixture
async def sessions(monkeypatch: pytest.MonkeyPatch, pool_url: str):
    monkeypatch.setenv("MEMORY_DATABASE_URL", pool_url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", pool_url)
    monkeypatch.setattr(projects, "bool_setting", lambda _key: True)
    get_memory_settings.cache_clear()
    db_engine.reset_memory_engine_for_testing()
    yield db_engine.get_memory_sessionmaker()
    await db_engine.dispose_memory_engine()
    db_engine.reset_memory_engine_for_testing()
    get_memory_settings.cache_clear()


@pytest_asyncio.fixture
async def person(sessions) -> api.MemoryActor:
    actor = api.MemoryActor(
        user_id=f"u-{uuid.uuid4().hex}",
        role="member",
        org_id="org-1",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )
    async with sessions() as session, session.begin():
        await pool.join(session, OLD, actor.user_id)
    return actor


async def _fan_out(actor: api.MemoryActor) -> bool:
    body = {"oldProject": OLD, "newProject": NEW}
    return (await api.memory_admin_call("projects.share_fan_out", actor, body=body)).body["joined"]


async def _leave(actor: api.MemoryActor) -> None:
    await api.memory_admin_call("projects.share", actor, body={"project": NEW, "state": "off"})


async def test_an_automatic_join_waits_for_an_open_leave(sessions, person) -> None:
    async with sessions() as holder, holder.begin():
        await pool.leave(holder, NEW, person.user_id)
        joining = asyncio.create_task(_fan_out(person))
        await asyncio.sleep(0.5)
        assert not joining.done()
    assert await asyncio.wait_for(joining, 30) is False


async def test_a_leave_waits_for_an_open_automatic_join_and_removes_its_row(
    sessions, person
) -> None:
    async with sessions() as holder, holder.begin():
        await pool.lock_membership(holder, person.user_id)
        await pool.join(holder, NEW, person.user_id)
        leaving = asyncio.create_task(_leave(person))
        await asyncio.sleep(0.5)
        assert not leaving.done()
    await asyncio.wait_for(leaving, 30)
    async with sessions() as session:
        assert person.user_id not in await pool.list_members(session, NEW)
    assert await _fan_out(person) is False


async def test_two_leaves_at_the_same_time_store_one_mark(sessions, person) -> None:
    await asyncio.gather(*(_leave(person) for _ in range(6)))
    async with sessions() as session:
        assert await pool.has_left(session, NEW, person.user_id) is True
        assert await pool.list_shared_projects_for_user(session, person.user_id) == [OLD]


@pytest.fixture(scope="module")
def schema_template() -> Iterator[str]:
    name = f"mtpool_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}"')
    try:
        _migrate(_url(name), "upgrade", "head")
        yield name
    finally:
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@dataclass
class _Process:
    """What one process holds for itself: its engine, saved blocks and settings cache."""

    engine: AsyncEngine
    ledgers: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    knobs: tuple[Any, Any] = (None, None)


class _Processes:
    """Two processes on one database. Only one runs at a time."""

    def __init__(self, url: str) -> None:
        self.serving = _Process(create_async_engine(url))
        self.other = _Process(create_async_engine(url))
        self._current: _Process | None = None

    async def run_as(self, process: _Process) -> None:
        if self._current is not None:
            self._current.ledgers = OrderedDict(ledger_erase.STORE)
            self._current.knobs = (knob_store._cache, knob_store._normalized_cache)
        ledger_erase.STORE.clear()
        ledger_erase.STORE.update(process.ledgers)
        knob_store._cache, knob_store._normalized_cache = process.knobs
        db_engine.use_memory_engine(
            process.engine, async_sessionmaker(process.engine, expire_on_commit=False)
        )
        self._current = process
        await knob_store.ensure_loaded()


@pytest_asyncio.fixture
async def processes(schema_template: str, providers):  # noqa: F811
    name = f"mtpool_{uuid.uuid4().hex[:10]}"
    _execute(_url("postgres"), f'CREATE DATABASE "{name}" TEMPLATE "{schema_template}"')
    pair = _Processes(_url(name))
    try:
        await pair.run_as(pair.serving)
        async with db_engine.get_memory_sessionmaker()() as session:
            await setup(session)
        yield pair
        await recall_injection.drain_pending_writes()
    finally:
        db_engine.reset_memory_engine_for_testing()
        await pair.serving.engine.dispose()
        await pair.other.engine.dispose()
        _execute(_url("postgres"), f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


async def _push(user_id: str, **over: Any) -> None:
    async with db_engine.get_memory_sessionmaker()() as session, session.begin():
        await api.upsert_principal(session, replace(_principal(user_id), **over))


async def _member_leaves() -> None:
    actor = api.MemoryActor(
        user_id=ANN,
        role="member",
        org_id="org-1",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )
    await api.memory_admin_call("projects.share", actor, body={"project": PROJECT, "state": "off"})


_CHANGES = {
    "member_leaves": _member_leaves,
    "member_disabled": lambda: _push(ANN, enabled=False),
    "member_changes_org": lambda: _push(ANN, orgId=OTHER_ORG),
    "reader_loses_org": lambda: _push(BOB, orgId=None),
    "sharing_off": lambda: knob_store.set_knobs({"memoryProjectSharingEnabled": False}),
}


@pytest.mark.parametrize("change", _CHANGES)
async def test_a_change_from_another_process_reaches_each_saved_use(processes, change) -> None:
    loop_reply = await ask(pin="loop")
    await ask()
    assert theirs(sent(await ask(later=True)))

    await processes.run_as(processes.other)
    await _CHANGES[change]()
    await processes.run_as(processes.serving)

    assert not theirs(sent(await ask(later=True, is_side_request=True)))
    result = await hop(loop_reply, pin=None)
    assert not theirs(result.rendered or "") and mine(result.rendered or "")
    reply = await ask(later=True)
    assert not theirs(sent(reply) + saved().replace(sent(loop_reply), ""))
    assert mine(sent(reply))


async def test_two_processes_keep_the_shared_block_without_a_change(processes) -> None:
    await ask()

    await processes.run_as(processes.other)
    await processes.run_as(processes.serving)

    assert theirs(sent(await ask(later=True)))
    assert theirs(sent(await ask(later=True, is_side_request=True)))


@pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
@pytest.mark.parametrize(
    "scenario",
    [
        lambda: linked.git_key_off_stops_each_recall(PROJECT),
        lambda: linked.git_key_off_stops_each_recall(linked.SUB),
        linked.linked_rows_stay_out_of_a_search_of_all_projects,
        linked.a_member_with_the_git_key_off_is_not_pooled,
        linked.a_member_shares_only_the_linked_directory_with_its_own_setting,
        linked.a_reader_with_the_git_key_off_shares_nothing_of_the_directory,
        linked.a_link_added_or_removed_counts_from_the_next_request,
        awaiting.the_view_splits_the_waiting_turns_as_the_worker_does,
    ],
    ids=[
        "directory",
        "subfolder",
        "row_filter",
        "member",
        "member_nearer",
        "reader",
        "link_change",
        "waiting",
    ],
)
async def test_the_recall_switch_and_the_waiting_view_hold_for_linked_keys(
    processes, monkeypatch: pytest.MonkeyPatch, auth: str, scenario
) -> None:
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()

    await scenario()
