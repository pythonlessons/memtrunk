"""A saved block goes out only when the recall switches and ``own_rows_only`` both allow it.

BOB reads and ANN is the other member of the pool of PROJECT (project_pool_support.py).
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.injection.ledger_erase import RowSources, erase_number
from memtrunk_memory.repositories import project_memory_sources
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.linked_recall_scenarios import _add_rows, switches
from tests.project_pool_support import ANN, BOB, FIRST, ask, hop, ids_of, sent, setup
from tests.saved_switch_scenarios import APART, UNUSED
from tests.settings_support import reset_settings_caches
from tests.test_recall_loop_scope import (  # noqa: F401
    PROJECT,
    QUESTION,
    _found,
    _row,
    providers,
)

AUTH = pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
KIND = pytest.mark.parametrize("own", [False, True], ids=["plain", "own_rows"])
WAY = pytest.mark.parametrize("way", ["main", "side", "child", "child_side"])
_MARKERS = {"mine", "theirs", "late"}


@pytest.fixture
async def pool(db_session, monkeypatch: pytest.MonkeyPatch, auth: str):
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await setup(db_session)
    await knob_store.set_knobs({"memorySubagentRecallMode": "seed"})
    await switches(BOB, links={})


async def _later(way: str, *, own: bool, project: str, pin: str = "child") -> str:
    """The text that one later request of the session sends."""
    request: dict[str, Any] = {"own_rows_only": own, "project": project}
    if way.startswith("child"):
        request |= {"pin": pin, "parent_pin_key": "pin", "agent_id": "agent-x"}
    else:
        request |= {"later": True}
    if way.endswith("side"):
        request["is_side_request"] = True
    return sent(await ask(**request))


async def _late_row(project: str) -> None:
    """A row that only a new recall can show."""
    await _add_rows(_row("late", user_id=BOB, session_id="s-late", project=project))


@AUTH
@WAY
@KIND
@pytest.mark.parametrize("project", [PROJECT, APART], ids=["same", "other"])
async def test_a_switch_off_drops_a_block_of_an_own_rows_recall(
    pool, project: str, own: bool, way: str
) -> None:
    assert _found(sent(await ask(own_rows_only=True)), _MARKERS) == {"mine"}
    before = await _later(way, own=True, project=project, pin="before")
    assert _found(before, _MARKERS) == {"mine"}
    await _late_row(APART)

    await switches(BOB, off=(PROJECT,), links={})

    # Only a request of another project that runs a recall gets a row, and it is the new one.
    wanted = {"late"} if project == APART and way in ("main", "child") else set()
    assert _found(await _later(way, own=own, project=project), _MARKERS) == wanted


@AUTH
@WAY
async def test_a_switch_off_drops_a_pooled_block_for_an_own_rows_request(pool, way: str) -> None:
    assert _found(sent(await ask()), _MARKERS) == {"mine", "theirs"}

    await switches(BOB, off=(PROJECT,), links={})

    assert _found(await _later(way, own=True, project=APART), _MARKERS) == set()


@AUTH
@WAY
@KIND
async def test_two_requests_of_one_kind_get_the_same_bytes_with_nothing_off(
    pool, own: bool, way: str
) -> None:
    first = sent(await ask(own_rows_only=own))
    assert first
    await _late_row(PROJECT)

    assert await _later(way, own=own, project=PROJECT) == first


@AUTH
@pytest.mark.parametrize("writer", [True, False], ids=["own_rows", "plain_without_a_pool"])
async def test_a_directive_only_entry_stays_for_an_own_rows_request(pool, writer: bool) -> None:
    await knob_store.set_knobs(
        {"memoryMechanismNoteInSystem": False, "memoryProjectSharingEnabled": writer}
    )
    await switches(BOB, off=(UNUSED,), links={})
    assert sent(await ask(query_text="", own_rows_only=writer)) == ""
    held = ledger_module._ledgers[(BOB, "pin")]
    assert held.entries[0].directive

    await ask(query_text="", later=True, own_rows_only=True)

    assert ledger_module._ledgers[(BOB, "pin")] is held


@AUTH
async def test_a_hop_records_its_projects_and_stays_open_to_own_rows(pool) -> None:
    """A hop over one user closes its block to no request."""
    first = await ask(own_rows_only=True)
    ledger_module.reset_for_testing()

    await hop(first, seen_ids=[])

    held = ledger_module._ledgers[(BOB, "pin")]
    assert (held.projects, held.closed_to) == ({PROJECT}, set())


@AUTH
@pytest.mark.parametrize(
    ("closed", "sent_out"), [((True,), False), ((), True)], ids=["pool", "own"]
)
async def test_an_own_rows_request_with_no_recall_checks_a_block_saved_meanwhile(
    pool, monkeypatch: pytest.MonkeyPatch, closed: tuple[bool, ...], sent_out: bool
) -> None:
    await knob_store.set_knobs({"memoryMechanismNoteInSystem": False})
    resolve = recall_injection._recall_scope

    async def saved_meanwhile(*args: Any) -> Any:
        scope = await resolve(*args)
        assert ledger_module.append_hop_entry(
            user_id=BOB,
            pin_key="pin",
            turn_index=0,
            messages=[FIRST],
            text="zq-meanwhile",
            sources=RowSources({BOB}, erase_number(), projects=(), closed_to=closed),
        )
        return scope

    monkeypatch.setattr(recall_injection, "_recall_scope", saved_meanwhile)

    reply = await ask(query_text="", own_rows_only=True)

    assert ("zq-meanwhile" in sent(reply)) is sent_out


async def _a_row_of_the_other_project_that_the_block_shows() -> None:
    """The block of BOB shows one row of APART, a memory source of PROJECT."""
    await knob_store.set_knobs({"memoryInjectionMaxRows": 1, "memoryLedgerMaxEntries": 1})
    best = _row("mine", user_id=BOB, session_id="s-bob", project=APART, age_seconds=-60)
    best["content"] = f"{QUESTION} {QUESTION} {QUESTION} note zq-mine"
    await _add_rows(best)
    async with get_memory_sessionmaker()() as session, session.begin():
        await project_memory_sources.add_manual_source(session, BOB, PROJECT, APART)
        await project_memory_sources.set_recall_enabled(session, BOB, PROJECT, APART, enabled=True)


def _older_row(marker: str, user_id: str) -> dict[str, Any]:
    """A row of PROJECT that ranks below the row of APART."""
    return _row(
        marker, user_id=user_id, session_id=f"s-{marker}", project=PROJECT, age_seconds=-86400
    )


async def _their_row() -> None:
    await _add_rows(_older_row("theirs", ANN))


async def _ids_after(off: str) -> tuple[bool, bool]:
    """Whether a later request elsewhere sends the same block, and an id of ANN."""
    before = ledger_module._ledgers[(BOB, "pin")].entries[0].text
    await switches(BOB, off=(off,), links={})
    reply = await ask(later=True, project=APART)
    ids = await ids_of(ANN)
    seen = set(reply.loop["seen_ids"]) if reply.loop else set()
    return before in sent(reply), bool(ids & seen)


OFF = pytest.mark.parametrize("off", [PROJECT, UNUSED], ids=["pool_off", "unrelated_off"])


@pytest.mark.parametrize("auth", ["true"], ids=["auth_on"])
@OFF
async def test_a_cut_row_of_another_member_leaves_with_its_pool(pool, off: str) -> None:
    await _a_row_of_the_other_project_that_the_block_shows()
    await _their_row()
    first = await ask()
    assert _found(sent(first), _MARKERS) == {"mine"}
    assert await ids_of(ANN) <= set(first.loop["seen_ids"])

    kept = off == UNUSED
    assert await _ids_after(off) == (kept, kept)


@pytest.mark.parametrize("auth", ["true"], ids=["auth_on"])
async def test_a_cut_row_without_a_pool_keeps_the_block(pool) -> None:
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    await _a_row_of_the_other_project_that_the_block_shows()
    await _add_rows(_older_row("late", BOB))
    assert _found(sent(await ask()), _MARKERS) == {"mine"}

    assert await _ids_after(PROJECT) == (True, False)


@pytest.mark.parametrize("auth", ["true"], ids=["auth_on"])
@OFF
async def test_a_row_of_a_refused_hop_leaves_with_its_pool(pool, off: str) -> None:
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    await _a_row_of_the_other_project_that_the_block_shows()
    await ask()
    await knob_store.set_knobs({"memoryProjectSharingEnabled": True})
    pooled = await ask(pin="other")
    await _their_row()

    await hop(pooled, seen_ids=sorted(await ids_of(BOB)))

    held = ledger_module._ledgers[(BOB, "pin")]
    assert len(held.entries) == 1 and await ids_of(ANN) <= held.seen_ids
    kept = off == UNUSED
    assert await _ids_after(off) == (kept, kept)


@pytest.mark.parametrize("auth", ["true"], ids=["auth_on"])
async def test_a_hop_over_a_pool_records_the_project_of_the_pool(pool) -> None:
    await _a_row_of_the_other_project_that_the_block_shows()
    first = await ask()
    ledger_module.reset_for_testing()

    await hop(first, seen_ids=[])

    assert ledger_module._ledgers[(BOB, "pin")].projects == {PROJECT, APART}
