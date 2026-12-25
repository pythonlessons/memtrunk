"""A SQLite file of an older release gives the id of an erased row to the next new row. A writer
plans before it writes, so a row that it inserts itself can take the id of a target that an erase
removed during a call.

The target is the newest fact of another session, so the digest row takes the id of its source and
the new fact takes the id of the target. Known facts and the roll-up never read that session.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import pytest
from sqlalchemy import delete

from memtrunk_memory.shared.models import SessionMemory
from tests.erase_race_support import PROJECT, TS, Sessionmaker, add_row, drop_fact, stored
from tests.held_call_scenarios import nothing_written
from tests.held_call_support import BASE, CANDIDATE, CLAIM, MARK, Calls, job_states, writer
from tests.restated_support import derived, fact
from tests.sqlite_old_file_support import keep_reusing_ids
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)

OTHER_SESSION = "s-first"
UNRELATED = f"Quarterly invoices are archived in the cold storage bucket {MARK}"
CLOSE_TO_THE_CLAIM = f"{BASE} otterthird"


@pytest.fixture(autouse=True)
def _old_large_file(monkeypatch: pytest.MonkeyPatch) -> None:
    keep_reusing_ids(monkeypatch)


async def _newest_target(sm: Sessionmaker) -> int:
    source = await add_row(
        sm, sessionId=OTHER_SESSION, content="Digest. Older notes.", consolidatedAt=TS
    )
    return await fact(sm, CANDIDATE, sessionId=OTHER_SESSION, project=PROJECT, sourceIds=[source])


async def _assert_the_write_was_discarded(sm: Sessionmaker) -> None:
    await nothing_written(sm)
    assert await derived(sm) == []
    assert await job_states(sm) == [("pending", None)]


@pytest.mark.parametrize("verdict", ["CORRECTION", "DUPLICATE"])
async def test_a_new_fact_with_the_id_of_the_target_of_a_procedure_discards_the_write(
    sm, monkeypatch, verdict: str
) -> None:
    calls = Calls()
    job = await writer(
        sm,
        monkeypatch,
        "digest",
        calls,
        facts=[UNRELATED],
        procedures=[CLAIM],
        candidate=False,
        verdict=verdict,
    )
    target = await _newest_target(sm)
    calls.on["adjudicator"] = lambda: drop_fact(sm, target)

    assert await job.run() == 0

    assert calls.on == {} and len(calls.prompts) == 1
    await _assert_the_write_was_discarded(sm)


async def test_the_second_plan_does_not_replace_the_note_of_an_erased_target(
    sm, monkeypatch
) -> None:
    """The fact plan corrects the target, and its own successor takes the id of the target. The
    procedure plan was made after the erase, so it knows the successor only."""
    calls = Calls()
    job = await writer(
        sm,
        monkeypatch,
        "digest",
        calls,
        procedures=[CLOSE_TO_THE_CLAIM],
        candidate=False,
        verdict="CORRECTION",
    )
    target = await _newest_target(sm)
    calls.on["adjudicator"] = lambda: drop_fact(sm, target)

    assert await job.run() == 0

    assert calls.on == {} and len(calls.prompts) == 2
    await _assert_the_write_was_discarded(sm)


@pytest.mark.parametrize(
    "facts", [[CANDIDATE, CLAIM], [CLOSE_TO_THE_CLAIM, CANDIDATE]], ids=["old first", "new first"]
)
async def test_two_reads_that_disagree_about_the_text_of_a_target_discard_the_write(
    sm, monkeypatch, facts: list[str]
) -> None:
    """One claim repeats the target, as read before the embedding call. Another claim finds the
    row that took its id as a candidate. No claim may fold into that row, in either order."""
    calls = Calls()
    job = await writer(
        sm,
        monkeypatch,
        "digest",
        calls,
        facts=facts,
        procedures=[],
        candidate=False,
    )
    target = await _newest_target(sm)
    newcomers: list[int] = []

    async def replace_the_target() -> None:
        async with sm() as session, session.begin():
            await session.execute(delete(SessionMemory).where(SessionMemory.id == target))
        newcomers.append(
            await fact(sm, CLOSE_TO_THE_CLAIM, sessionId=OTHER_SESSION, project=PROJECT)
        )

    calls.on["claim_embedding"] = replace_the_target

    assert await job.run() == 0

    assert newcomers == [target]
    await nothing_written(sm)
    assert [r.content for r in await derived(sm)] == [CLOSE_TO_THE_CLAIM]
    unrelated = await stored(sm, target)
    assert (unrelated["reinforcements"], unrelated["sourceIds"]) == (0, None)
    assert await job_states(sm) == [("pending", None)]
