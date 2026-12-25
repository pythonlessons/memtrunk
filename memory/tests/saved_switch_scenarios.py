"""Scenarios of a saved block after a recall switch goes off. The SQLite and PostgreSQL tests share
them.

BOB reads and ANN is the other member of the pool of PROJECT (project_pool_support.py). Start each
scenario after ``setup``.
"""

from __future__ import annotations

from typing import Any

from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.shared import knob_store
from tests.linked_recall_scenarios import _add_rows, shown, switches
from tests.project_pool_support import ANN, BOB, GIT, ask, saved, sent
from tests.test_recall_loop_scope import PROJECT, _row

# Outside /work, so that a switch of that folder does not reach it.
APART = "/apps/apart"
OPEN = "/work/open"
UNUSED = "/apps/unused"

# The stored links of BOB, the keys that are off, the keys that are on, and the next project.
CASES = {
    "plain_key-other": ({}, (PROJECT,), (), APART),
    "plain_key-none": ({}, (PROJECT,), (), None),
    "parent-other": ({}, ("/work",), (), APART),
    "parent-none": ({}, ("/work",), (), None),
    "linked_key-other": ({PROJECT: GIT}, (GIT,), (), APART),
    "linked_key-none": ({PROJECT: GIT}, (GIT,), (), None),
    "linked_key-directory_on": ({PROJECT: GIT, OPEN: GIT}, (GIT,), (OPEN,), OPEN),
}
_WAYS = ("main", "side", "child", "child_side")
# A directory of ANN. No link of BOB names it, and no folder setting of BOB covers it.
THEIR_PATH = "/copies/alpha"
THEIR_LINKS = {PROJECT: GIT, THEIR_PATH: GIT}
# The key that BOB turns off.
OFF_KEYS = {"git_key": GIT, "path": PROJECT, "parent": "/work"}


def ledger_state(pin: str = "pin") -> tuple[Any, ...] | None:
    """What the saved block of BOB holds, or None without one."""
    if (held := ledger_module._ledgers.get((BOB, pin))) is None:
        return None
    return (tuple(held.entries), set(held.seen_ids), set(held.projects), held.updated_at)


async def _late_row(project: str | None) -> None:
    """A row of *project* that only a recall after this call can show."""
    await _add_rows(_row("late", user_id=BOB, session_id="s-late", project=project))


def _found(text: str) -> set[str]:
    return shown(text) | ({"late"} if "zq-late" in text else set())


async def _request(way: str, project: str | None, pin: str) -> set[str]:
    """The markers that one later request of the session sends."""
    if way == "main":
        return _found(sent(await ask(later=True, project=project)))
    if way == "side":
        return _found(sent(await ask(later=True, is_side_request=True, project=project)))
    child = {"parent_pin_key": "pin", "agent_id": "agent-x", "project": project}
    return _found(sent(await ask(pin=pin, is_side_request=way == "child_side", **child)))


async def a_switch_off_drops_a_saved_block(case: str, way: str) -> None:
    """A main request, a side request, the copy to a subagent and a side request of a subagent."""
    links, off, on, project = CASES[case]
    await knob_store.set_knobs({"memorySubagentRecallMode": "seed"})
    await switches(BOB, links=links)
    assert _found(sent(await ask())) == {"mine", "theirs"}
    assert await _request(way, project, "child-before") == {"mine", "theirs"}
    await _late_row(project)

    await switches(BOB, off=off, on=on, links=links)
    before = ledger_state()
    found = await _request(way, project, "child")

    # A side request runs no recall. A request with its own recall shows the new row only.
    assert found == ({"late"} if way in ("main", "child") else set())
    if way == "main":
        assert _found(saved()) == {"late"}
    else:
        # A copy to a subagent counts as a use of the parent ledger, so its time can change.
        compared = 3 if way == "child" else 4
        assert ledger_state()[:compared] == before[:compared]
    if way == "child_side":
        assert ledger_state("child") is None


async def a_switch_without_a_row_keeps_the_saved_block(way: str) -> None:
    await knob_store.set_knobs({"memorySubagentRecallMode": "seed"})
    await switches(BOB, links={})
    first = sent(await ask())
    await _late_row(APART)

    await switches(BOB, off=(UNUSED,), links={})

    if way == "main":
        assert sent(await ask(later=True, project=APART)) == first
    elif way == "side":
        assert sent(await ask(later=True, is_side_request=True, project=APART)) == first
    else:
        child = {"parent_pin_key": "pin", "agent_id": "agent-x", "project": APART}
        found = sent(await ask(pin="child", is_side_request=way == "child_side", **child))
        assert _found(found) == {"mine", "theirs"}


async def a_row_without_a_project_keeps_the_saved_block() -> None:
    await _add_rows(_row("loose", user_id=BOB, session_id="s-loose", project=None))
    await switches(BOB, links={})
    first = sent(await ask(project=None))
    assert "zq-loose" in first
    await _late_row(None)

    await switches(BOB, off=(UNUSED,), links={})

    assert sent(await ask(later=True, project=None)) == first
    assert sent(await ask(later=True, is_side_request=True, project=None)) == first


async def a_linked_key_that_is_off_drops_a_saved_block() -> None:
    await a_switch_off_drops_a_saved_block("linked_key-other", "main")


async def _their_saved_block(way: str, project: str | None) -> None:
    """A block that holds one row of ANN, under a directory of her own."""
    await knob_store.set_knobs({"memorySubagentRecallMode": "seed"})
    await _add_rows(_row("theirs", user_id=ANN, session_id="s-ann", project=THEIR_PATH))
    await switches(ANN, links=THEIR_LINKS)
    await switches(BOB)
    assert _found(sent(await ask())) == {"theirs"}
    assert ledger_module._ledgers[(BOB, "pin")].projects == {PROJECT, THEIR_PATH}
    assert await _request(way, project, "child-before") == {"theirs"}


async def a_switch_off_drops_a_row_of_another_member(
    off: str, project: str | None, way: str
) -> None:
    await _their_saved_block(way, project)

    await switches(BOB, off=(OFF_KEYS[off],))

    assert await _request(way, project, "child") == set()


async def a_row_of_another_member_stays_with_the_switch_on(way: str) -> None:
    await _their_saved_block(way, APART)

    await switches(BOB, off=(UNUSED,))

    assert await _request(way, APART, "child") == {"theirs"}
