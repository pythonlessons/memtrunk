"""A recall switch of one member closes each of the doors of that member, and no door of another.

BOB and ANN keep the same repository in two directories. Both directories are linked to one git key.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.ingestion.direct_ingest import (
    DirectIngestConsentError,
    execute_service_ingest,
)
from memtrunk_memory.shared.memory_service_wire import IngestServiceRequest
from tests.linked_recall_scenarios import SUB, _add_rows, _tool, shown, switches
from tests.project_pool_support import (
    ANN,
    BOB,
    GIT,
    ask,
    link_keys,
    sent,
    setup,
    tool_recall,
    tool_text,
)
from tests.recall_entity_scenarios import note
from tests.saved_switch_scenarios import APART, OFF_KEYS, THEIR_PATH
from tests.settings_support import reset_settings_caches
from tests.test_recall_loop_scope import PROJECT, _row, providers  # noqa: F401

AUTH = pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
OFF = pytest.mark.parametrize("off", OFF_KEYS)
_BOB_LINKS, _ANN_LINKS = {PROJECT: GIT}, {THEIR_PATH: GIT}


@pytest.fixture
async def pool(db_session, monkeypatch: pytest.MonkeyPatch, auth: str):
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await setup(db_session, rows=False)
    await link_keys(db_session, _BOB_LINKS, BOB)
    await link_keys(db_session, _ANN_LINKS, ANN)


async def _bob_turns_off(off: str) -> None:
    await switches(BOB, off=(OFF_KEYS[off],), links=_BOB_LINKS)


@AUTH
@OFF
async def test_a_recall_of_the_one_who_turned_off_gives_nothing(pool, off: str) -> None:
    await _add_rows(
        _row("mine", user_id=BOB, session_id="s-bob"),
        _row("git", user_id=BOB, session_id="s-git", project=GIT),
        _row("theirs", user_id=ANN, session_id="s-ann", project=THEIR_PATH),
    )
    assert shown(sent(await ask(pin="bob", project=GIT))) == {"mine", "git", "theirs"}
    assert shown(tool_text(await tool_recall(project=GIT))) == {"mine", "git", "theirs"}
    assert "theirs" in shown(sent(await ask(ANN, pin="ann", project=GIT)))

    await _bob_turns_off(off)

    assert shown(sent(await ask(pin="bob", later=True, project=GIT))) == set()
    for number, project in enumerate((GIT, PROJECT, SUB, APART, None)):
        assert shown(sent(await ask(pin=f"bob-{number}", project=project))) == set(), project
        assert shown(tool_text(await tool_recall(project=project))) == set(), project
    assert shown(sent(await ask(ANN, pin="ann", later=True, project=GIT))) == {"theirs"}
    for number, project in enumerate((GIT, THEIR_PATH)):
        assert shown(sent(await ask(ANN, pin=f"ann-{number}", project=project))) == {"theirs"}
        assert shown(tool_text(await tool_recall(ANN, project=project))) == {"theirs"}


async def _listed(user_id: str, project: str | None) -> set[str] | None:
    """The entities of ``memory_entities``, or None when the call is blocked."""
    result = await _tool(
        "entities", user_id=user_id, project=project, entity_type=None, query=None, limit=50
    )
    return None if result.get("scopeBlocked") else {row["name"] for row in result["entities"]}


async def _around(user_id: str, project: str | None) -> set[str] | None:
    """The nodes of ``memory_graph`` around the hub, or None when the call is blocked."""
    result = await _tool(
        "graph", user_id=user_id, project=project, entity="hub", center=None, limit=60
    )
    return None if result.get("scopeBlocked") else {node["name"] for node in result["nodes"]}


@AUTH
@OFF
async def test_the_entity_tools_of_the_one_who_turned_off_give_nothing(pool, off: str) -> None:
    own = ((PROJECT, "path"), (SUB, "below"), (GIT, "keyed"))
    for project, name in own:
        await note(project, "hub", name, relations=[("hub", name)])
    await note(APART, "apart")
    await note(THEIR_PATH, "hub", "theirs", relations=[("hub", "theirs")], user_id=ANN)
    hidden = {"hub", "path", "below", "keyed"}
    assert await _listed(BOB, None) == hidden | {"apart"}
    assert await _around(BOB, None) == hidden
    # A call that names a project reads the notes of that exact key.
    for project, name in own:
        assert await _listed(BOB, project) == await _around(BOB, project) == {"hub", name}

    await _bob_turns_off(off)

    assert await _listed(BOB, None) == await _listed(BOB, APART) == {"apart"}
    assert await _around(BOB, None) == set()
    for project, _ in own:
        assert await _listed(BOB, project) is None and await _around(BOB, project) is None
    theirs = {"hub", "theirs"}
    for project, names in ((None, theirs), (THEIR_PATH, theirs), (GIT, set())):
        assert await _listed(ANN, project) == names, project
        assert await _around(ANN, project) == names, project


async def _write(user_id: str, project: str) -> Any:
    return await execute_service_ingest(
        IngestServiceRequest(
            user_id=user_id,
            project=project,
            session_id="s-write",
            turns=[{"role": "user", "content": "a durable note"}],
            remember=True,
        )
    )


@AUTH
@OFF
async def test_a_direct_write_of_the_one_who_turned_off_is_refused(pool, off: str) -> None:
    for project in (GIT, PROJECT, SUB):
        assert (await _write(BOB, project)).remembered_ids

    await _bob_turns_off(off)

    for project in (GIT, PROJECT, SUB):
        with pytest.raises(DirectIngestConsentError):
            await _write(BOB, project)
    for project in (GIT, THEIR_PATH):
        assert (await _write(ANN, project)).remembered_ids
