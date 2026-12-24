"""A writer stores nothing when a row that it folds into or retires is gone at its check.

The check runs after the last model call and before the commit. The tests run each writer on
SQLite, and test_dedup_sweep_reads_pg.py runs cases on PostgreSQL.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations


import pytest
from sqlalchemy import update

from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.repositories import restatement, session_memory
from memtrunk_memory.shared.models import SessionMemory
from tests.erase_race_support import PROJECT, TS, USER, allow_deep, during, erase, install, leaks
from tests.restated_support import (
    CHANGED,
    DISCARDED,
    LATEST,
    MARKS,
    ONE,
    S1,
    S2,
    S3,
    THREE,
    TWO,
    WRITERS,
    Claims,
    adjudicate_with,
    clear_consolidated,
    derived,
    digest,
    fact,
    legacy_writer,
    nothing,
    nothing_is_stored,
    restated,
    row,
    say,
    shapes,
    turns_writer,
)
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)


@pytest.mark.parametrize("writer", WRITERS)
async def test_a_writer_restates_a_fact_of_another_session(sm, monkeypatch, writer: str) -> None:
    await say(sm, monkeypatch, S1)
    adjudicate_with(monkeypatch, nothing)

    assert await WRITERS[writer](sm, monkeypatch) == "written"

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}


@pytest.mark.parametrize("writer", WRITERS)
async def test_a_writer_stores_nothing_after_an_erase_inside_the_adjudicator_call(
    sm, monkeypatch, writer: str
) -> None:
    await say(sm, monkeypatch, S1)
    ran = adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1))

    assert await WRITERS[writer](sm, monkeypatch) == DISCARDED[writer]

    assert ran == ["hook"]
    await nothing_is_stored(sm)


@pytest.mark.parametrize("writer", WRITERS)
async def test_a_writer_stores_nothing_after_an_erase_after_the_target_read(
    sm, monkeypatch, writer: str
) -> None:
    """The erase commits after the fold read the target and before the restatement is written, so
    only the check before the commit can see it."""

    await say(sm, monkeypatch, S1)
    adjudicate_with(monkeypatch, nothing)
    during(
        monkeypatch,
        restatement,
        "insert_memories",
        lambda: erase(sm, "session", session_id=S1),
        before=True,
    )

    assert await WRITERS[writer](sm, monkeypatch) == DISCARDED[writer]

    await nothing_is_stored(sm)


FIRST_REGION = "The staging cluster region for billing services is Frankfurt zebrafirst"
SECOND_REGION = "The staging cluster region for billing services is Dublin yaksecond"


@pytest.mark.parametrize("writer", WRITERS)
async def test_a_writer_stores_nothing_after_an_erase_of_two_targets(
    sm, monkeypatch, writer: str
) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S1, FIRST_REGION, verdict="DISTINCT")
    ran = adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1))

    status = await WRITERS[writer](sm, monkeypatch, TWO, SECOND_REGION)

    assert (status, ran) == (DISCARDED[writer], ["hook"])
    await nothing_is_stored(sm)


@pytest.mark.parametrize("writer", WRITERS)
async def test_a_writer_stores_no_correction_of_an_erased_fact(
    sm, monkeypatch, writer: str
) -> None:
    await say(sm, monkeypatch, S1)
    ran = adjudicate_with(
        monkeypatch, lambda: erase(sm, "session", session_id=S1), decision="CORRECTION"
    )

    assert await WRITERS[writer](sm, monkeypatch, CHANGED) == DISCARDED[writer]

    assert ran == ["hook"]
    await nothing_is_stored(sm)


async def test_a_correction_without_a_shared_transaction_is_not_stored_either(
    sm, monkeypatch
) -> None:
    await say(sm, monkeypatch, S1)
    source = await digest(sm, S2, CHANGED)
    adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1), decision="CORRECTION")

    await consolidation.ingest_facts(
        sm,
        user_id=USER,
        facts=[{"text": CHANGED, "type": "fact"}],
        source_ids=[source],
        event_ts=TS,
        project=PROJECT,
    )

    await nothing_is_stored(sm)


@pytest.mark.parametrize("writer", WRITERS)
async def test_a_correction_that_commits_before_the_erase_stays_the_only_fact(
    sm, monkeypatch, writer: str
) -> None:
    await say(sm, monkeypatch, S1)

    async def correct_then_erase() -> None:
        await say(sm, monkeypatch, S3, CHANGED, verdict="CORRECTION")
        await erase(sm, "session", session_id=S1)

    adjudicate_with(monkeypatch, correct_then_erase)

    assert await WRITERS[writer](sm, monkeypatch) == DISCARDED[writer]

    assert await shapes(sm) == {CHANGED: LATEST}
    assert await leaks(sm, MARKS[S1]) == []


@pytest.mark.parametrize("writer", WRITERS)
async def test_a_target_that_a_correction_closed_meanwhile_is_not_gone(
    sm, monkeypatch, writer: str
) -> None:
    await say(sm, monkeypatch, S1)
    adjudicate_with(monkeypatch, lambda: say(sm, monkeypatch, S3, CHANGED, verdict="CORRECTION"))

    assert await WRITERS[writer](sm, monkeypatch) == "written"

    closed = ("semantic", False, CHANGED)
    assert await shapes(sm) == {ONE: closed, TWO: restated(ONE), CHANGED: LATEST}


async def test_a_target_that_a_retirement_hid_is_not_gone(sm, monkeypatch) -> None:

    first = await say(sm, monkeypatch, S1)

    async def retire() -> None:
        async with sm() as session, session.begin():
            await session.execute(
                update(SessionMemory)
                .where(SessionMemory.content == ONE)
                .values(isLatest=False, originClass="agent", sessionKind="subagent")
            )

    during(monkeypatch, restatement, "stored_rows", retire, before=True)

    second = await say(sm, monkeypatch, S1, TWO)

    assert (await row(sm, ONE)).sourceIds == first + second


async def test_the_legacy_stage_mines_a_discarded_digest_again(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    await digest(sm, S2, TWO)
    await clear_consolidated(sm, S2)
    await allow_deep(sm, USER, PROJECT)
    install(monkeypatch, Claims(), "facts", "procedures")
    adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1))

    await consolidation._consolidate_and_mine(sm)

    await nothing_is_stored(sm)
    assert len(await session_memory.get_unconsumed_digests(sm)) == 1

    await consolidation._consolidate_and_mine(sm)

    assert await session_memory.get_unconsumed_digests(sm) == []
    stored = await shapes(sm)
    assert stored.pop(TWO) == LATEST
    assert list(stored.values()) == [("procedural", True, None)]


async def test_a_discarded_fold_leaves_the_moved_restatement_as_it_was(sm, monkeypatch) -> None:
    """The writer folds into the restatement of its session, and the erase commits after that
    read. The oldest restatement takes the place of the fact, and the other one follows it."""

    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S3)
    second = await say(sm, monkeypatch, S2)
    # The third session states the older restatement, so it takes over.
    async with sm() as session, session.begin():
        await session.execute(
            update(SessionMemory).where(SessionMemory.content == THREE).values(ts=TS)
        )
    adjudicate_with(monkeypatch, nothing)
    during(
        monkeypatch,
        restatement,
        "reinforce_fact",
        lambda: erase(sm, "session", session_id=S1),
        before=True,
    )

    assert await legacy_writer(sm, monkeypatch) == "discarded"

    assert await shapes(sm) == {THREE: LATEST, TWO: restated(THREE)}
    assert (await row(sm, TWO)).sourceIds == second


@pytest.mark.parametrize("read", ["candidates", "snapshot"])
async def test_a_row_that_took_the_id_of_the_target_stays_untouched(
    sm, monkeypatch, read: str
) -> None:
    """The id is taken again after the target snapshot, with the same words, or before it, with
    other words."""

    # The digest of the claim comes first, so the fact has the highest id and SQLite gives it again.
    await digest(sm, S2, TWO)
    await clear_consolidated(sm, S2)
    await say(sm, monkeypatch, S1)
    target = (await row(sm, ONE)).id
    newcomers: list[int] = []

    async def erase_and_reuse() -> None:
        await erase(sm, "session", session_id=S1)
        while target not in newcomers:
            text = ONE if read == "snapshot" else f"unrelated row {len(newcomers)}"
            newcomers.append(await fact(sm, text, sessionId=S3, project=PROJECT))

    if read == "snapshot":
        adjudicate_with(monkeypatch, erase_and_reuse)
    else:
        adjudicate_with(monkeypatch, nothing)
        during(monkeypatch, restatement, "stored_rows", erase_and_reuse, before=True)
    await allow_deep(sm, USER, PROJECT)
    install(monkeypatch, Claims(), "facts")
    digests = await session_memory.get_unconsumed_digests(sm)

    assert await consolidation.consolidate_episodic_to_semantic(sm, digests) == 0

    assert target in newcomers
    for unrelated in await derived(sm):
        assert (unrelated.reinforcements, unrelated.sourceIds) == (0, None)
        assert unrelated.tier == "semantic"


async def test_a_hidden_arm_stores_no_restatement(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    before = (await row(sm, ONE)).reinforcements
    adjudicate_with(monkeypatch, nothing)

    assert await turns_writer(sm, monkeypatch, mode="shadow") == "written"

    assert await shapes(sm) == {ONE: LATEST}
    assert (await row(sm, ONE)).reinforcements == before
