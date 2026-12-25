"""A recall switch that goes off holds for the saved blocks of a running session."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy import event

from memtrunk_memory.injection import hop_render, loop_reading, recall_injection, share_check
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection.ledger_erase import RowSources, erase_number
from memtrunk_memory.shared import knob_store, linked_sets
from memtrunk_memory.shared.platform.clock import now_iso
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from memtrunk_memory.shared.project_scope import ProjectInjectScope
from tests import saved_switch_scenarios as scenarios
from tests.linked_recall_scenarios import _add_rows, shown, switches
from tests.project_pool_support import ANN, BOB, FIRST, GIT, ask, hop, saved, sent, setup
from tests.saved_switch_scenarios import APART, OPEN, UNUSED
from tests.settings_support import reset_settings_caches
from tests.test_recall_loop_scope import PROJECT, QUESTION, _row, providers  # noqa: F401

AUTH = pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
WAYS = pytest.mark.parametrize("way", scenarios._WAYS)


@pytest.fixture
async def pool(db_session, monkeypatch: pytest.MonkeyPatch, auth: str):
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await setup(db_session)


@pytest.fixture
async def empty_pool(db_session, monkeypatch: pytest.MonkeyPatch, auth: str):
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await setup(db_session, rows=False)


@AUTH
@WAYS
@pytest.mark.parametrize("case", scenarios.CASES)
async def test_a_switch_off_drops_a_saved_block(pool, case: str, way: str) -> None:
    await scenarios.a_switch_off_drops_a_saved_block(case, way)


@AUTH
@WAYS
async def test_a_switch_of_a_project_without_a_row_keeps_the_saved_block(pool, way: str) -> None:
    await scenarios.a_switch_without_a_row_keeps_the_saved_block(way)


@AUTH
async def test_a_row_without_a_project_keeps_the_saved_block(pool) -> None:
    await scenarios.a_row_without_a_project_keeps_the_saved_block()


@AUTH
@pytest.mark.parametrize("project", [APART, None], ids=["other", "none"])
@pytest.mark.parametrize("off", scenarios.OFF_KEYS)
@pytest.mark.parametrize("way", ["main", "side"])
async def test_a_switch_off_drops_a_row_of_another_member(
    empty_pool, off: str, project: str | None, way: str
) -> None:
    await scenarios.a_switch_off_drops_a_row_of_another_member(off, project, way)


@AUTH
@pytest.mark.parametrize("way", ["child", "child_side"])
async def test_a_switch_off_drops_a_copied_row_of_another_member(empty_pool, way: str) -> None:
    await scenarios.a_switch_off_drops_a_row_of_another_member("git_key", APART, way)


@AUTH
@WAYS
async def test_a_row_of_another_member_stays_with_the_switch_on(empty_pool, way: str) -> None:
    await scenarios.a_row_of_another_member_stays_with_the_switch_on(way)


@AUTH
@pytest.mark.parametrize("side", [False, True], ids=["main", "side"])
async def test_a_row_of_another_member_that_a_hop_saved_is_dropped(empty_pool, side: bool) -> None:
    await switches(ANN, links=scenarios.THEIR_LINKS)
    await switches(BOB)
    first = await ask()
    await _add_rows(_row("theirs", user_id=ANN, session_id="s-ann", project=scenarios.THEIR_PATH))
    await hop(first)
    assert shown(saved()) == {"theirs"}

    await switches(BOB, off=(GIT,))
    reply = await ask(later=True, is_side_request=side, project=APART)

    assert shown(sent(reply)) == set()


async def test_the_bucket_of_no_project_is_never_off(db_engine) -> None:
    entry = ledger_module.LedgerEntry(turn_index=0, role="user", turn_hash="h", text="note")
    held = ledger_module.SessionLedger(entries=[entry], projects={"(none)"})
    scope = ProjectInjectScope(frozenset(), frozenset({"/"}))

    assert await share_check.checked_entries(BOB, held, own_rows_only=False, scope=scope) == (
        entry,
    )


async def _service_hop(reply: Any) -> None:
    await hop(reply)


async def _in_process_hop(reply: Any) -> None:
    sources = RowSources()
    rendered = await loop_reading.run_hop(
        get_memory_sessionmaker(),
        user_id=BOB,
        query=QUESTION,
        project=PROJECT,
        now=now_iso(),
        seen_ids=set(),
        cross_project=False,
        sources=sources,
    )
    assert ledger_module.append_hop_entry(
        user_id=BOB,
        pin_key="pin",
        turn_index=0,
        messages=[FIRST],
        text=hop_render.wrap_hop_block(rendered or ""),
        sources=sources,
    )


@AUTH
@pytest.mark.parametrize("save", [_service_hop, _in_process_hop], ids=["service", "in_process"])
@pytest.mark.parametrize("side", [False, True], ids=["main", "side"])
@pytest.mark.parametrize("case", scenarios.CASES)
async def test_a_block_that_a_hop_saved_is_dropped(empty_pool, save, side: bool, case: str) -> None:
    links, off, on, project = scenarios.CASES[case]
    await switches(BOB, links=links)
    first = await ask()
    assert shown(saved()) == set()
    await _add_rows(_row("mine", user_id=BOB, session_id="s-bob"))
    await save(first)
    assert shown(saved()) == {"mine"}

    await switches(BOB, off=off, on=on, links=links)
    reply = await ask(later=True, is_side_request=side, project=project)

    assert shown(sent(reply)) == set()


def _append_without_sources(text: str) -> None:
    assert ledger_module.append_hop_entry(
        user_id=BOB, pin_key="pin", turn_index=0, messages=[FIRST], text=text
    )


@pytest.mark.parametrize("auth", ["false"], ids=["auth_off"])
async def test_a_block_with_unknown_projects_drops_while_any_project_is_off(pool) -> None:
    """With auth on, such a block is not sent in any case, because its owners are unknown."""
    await knob_store.set_knobs({"memorySubagentRecallMode": "seed"})
    await switches(BOB, links={})
    await ask()
    _append_without_sources("zq-unrecorded")
    child = {"parent_pin_key": "pin", "agent_id": "agent-x", "project": APART}
    assert "zq-unrecorded" in sent(await ask(later=True, project=APART))
    assert "zq-unrecorded" in sent(await ask(pin="child-before", **child))

    await switches(BOB, off=(UNUSED,), links={})

    assert "zq-unrecorded" not in sent(await ask(later=True, is_side_request=True, project=APART))
    assert "zq-unrecorded" not in sent(await ask(pin="child", **child))
    assert "zq-unrecorded" not in sent(await ask(later=True, project=APART))


@AUTH
async def test_an_entry_without_rows_keeps_the_saved_block(pool) -> None:
    await knob_store.set_knobs({"memoryMechanismNoteInSystem": False})
    await switches(BOB, off=(UNUSED,), links={})
    assert sent(await ask(query_text="")) == ""
    held = ledger_module._ledgers[(BOB, "pin")]
    assert held.entries[0].directive

    await ask(query_text="", later=True)

    assert ledger_module._ledgers[(BOB, "pin")] is held


@AUTH
async def test_the_rows_of_another_member_are_recorded(empty_pool) -> None:
    await _add_rows(_row("theirs", user_id=ANN, session_id="s-ann"))
    await switches(ANN, links={})
    await switches(BOB, links={})
    assert shown(sent(await ask())) == {"theirs"}

    await switches(BOB, off=(PROJECT,), links={})

    assert shown(sent(await ask(later=True, is_side_request=True, project=APART))) == set()
    assert shown(sent(await ask(later=True, project=APART))) == set()


@AUTH
async def test_a_block_of_a_search_of_all_projects_records_each_project(pool) -> None:
    await knob_store.set_knobs({"memoryCrossProject": True})
    await _add_rows(
        _row("beta", user_id=BOB, session_id="s-beta", project=APART),
        _row("open", user_id=BOB, session_id="s-open", project=OPEN),
    )
    await switches(BOB, links={})
    first = sent(await ask(project=UNUSED))
    assert shown(first) >= {"mine", "beta", "open"}
    held = ledger_module._ledgers[(BOB, "pin")]
    assert held.projects == {PROJECT, APART, OPEN}

    await switches(BOB, off=("/apps/none",), links={})
    assert sent(await ask(later=True, project=UNUSED)) == first
    await switches(BOB, off=(APART,), links={})
    reply = await ask(later=True, project=UNUSED)

    assert shown(sent(reply)) == shown(first) - {"beta"}


@pytest.mark.parametrize("auth", ["true"], ids=["auth_on"])
async def test_only_a_row_that_the_block_shows_is_recorded(pool, monkeypatch) -> None:
    await knob_store.set_knobs({"memoryCrossProject": True})
    await _add_rows(_row("beta", user_id=BOB, session_id="s-beta", project=APART))
    render = recall_injection.build_recalled_memory_block_with_ids

    def without_apart(rows: list[dict[str, Any]], **options: Any) -> Any:
        return render([row for row in rows if row["project"] != APART], **options)

    monkeypatch.setattr(recall_injection, "build_recalled_memory_block_with_ids", without_apart)

    assert "beta" not in shown(sent(await ask()))

    assert ledger_module._ledgers[(BOB, "pin")].projects == {PROJECT}


@pytest.mark.parametrize("auth", ["true"], ids=["auth_on"])
async def test_only_a_row_that_a_hop_shows_is_recorded(empty_pool, monkeypatch) -> None:
    await knob_store.set_knobs({"memoryCrossProject": True})
    first = await ask()
    await _add_rows(
        _row("mine", user_id=BOB, session_id="s-bob"),
        _row("beta", user_id=BOB, session_id="s-beta", project=APART),
    )
    # One line fits.
    short = functools.partial(hop_render.render_hop_rows, cap=90)
    monkeypatch.setattr(loop_reading, "render_hop_rows", short)

    await hop(first)

    rendered = shown(saved())
    assert len(rendered) == 1
    wanted = {"mine": PROJECT, "beta": APART}[rendered.pop()]
    assert ledger_module._ledgers[(BOB, "pin")].projects == {wanted}


@AUTH
async def test_a_save_of_another_request_meanwhile_is_checked(pool, monkeypatch) -> None:
    await switches(BOB, links={})
    first = sent(await ask())
    await switches(BOB, off=(UNUSED,), links={})
    resolve = recall_injection._recall_scope

    async def saved_meanwhile(*args: Any) -> Any:
        scope = await resolve(*args)
        assert ledger_module.append_hop_entry(
            user_id=BOB,
            pin_key="pin",
            turn_index=0,
            messages=[FIRST],
            text="zq-meanwhile",
            sources=RowSources({BOB}, erase_number(), projects={UNUSED}),
        )
        return scope

    monkeypatch.setattr(recall_injection, "_recall_scope", saved_meanwhile)

    reply = await ask(later=True, project=APART)

    assert first and sent(reply) == ""


@contextlib.contextmanager
def _statements() -> Iterator[list[str]]:
    seen: list[str] = []

    def record(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        seen.append(statement)

    engine = get_memory_engine().sync_engine
    event.listen(engine, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(engine, "before_cursor_execute", record)


@AUTH
@pytest.mark.parametrize("project", [APART, None], ids=["other", "none"])
@pytest.mark.parametrize("side", [False, True], ids=["main", "side"])
async def test_the_check_runs_no_statement(pool, project: str | None, side: bool) -> None:
    # Without sharing, the only switches that a request reads are those of the caller.
    await knob_store.set_knobs({"memoryProjectSharingEnabled": False})
    await switches(BOB, links={})
    await ask()
    request = {"later": True, "is_side_request": side, "project": project}
    with _statements() as unchanged:
        first = sent(await ask(**request))
    await switches(BOB, off=(UNUSED,), links={})

    with _statements() as checked:
        assert sent(await ask(**request)) == first

    assert checked == unchanged
    assert sum("memory_principal_project" in statement for statement in checked) == 1


@pytest.mark.parametrize(("off", "steps"), [(200, 250), (0, 0)], ids=["off", "nothing_off"])
async def test_the_check_grows_linearly(db_engine, monkeypatch, off: int, steps: int) -> None:
    """Each setting and each recorded project of a saved block is read one time."""
    held = ledger_module.SessionLedger(projects={f"/apps/p{number}" for number in range(50)})
    scope = ProjectInjectScope(
        frozenset(), frozenset(f"/elsewhere/{number}" for number in range(off))
    )
    read: list[str] = []
    split = linked_sets.path_segments

    def counted(path: str) -> list[str]:
        read.append(path)
        return split(path)

    monkeypatch.setattr(linked_sets, "path_segments", counted)

    await share_check.checked_entries(BOB, held, own_rows_only=False, scope=scope)

    assert len(read) == steps
