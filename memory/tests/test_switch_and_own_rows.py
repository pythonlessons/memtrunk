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
from memtrunk_memory.shared import knob_store
from tests.linked_recall_scenarios import _add_rows, switches
from tests.project_pool_support import BOB, FIRST, ask, hop, sent, setup
from tests.saved_switch_scenarios import APART, UNUSED
from tests.settings_support import reset_settings_caches
from tests.test_recall_loop_scope import PROJECT, _found, _row, providers  # noqa: F401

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
