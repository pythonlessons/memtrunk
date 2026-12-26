"""Tier-2 live-PostgreSQL proof of the dedup sweep read forms and of restated facts.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py). The module migrates its own scratch database to head,
so the four partial indexes of revision 0012_dedup_sweep_read_indexes exist. The SQLite tests in
test_memory_dedup_sweep_read_forms.py cannot show these facts of the read forms:

* the literal tier list, the keyset count and the keyset census page compile and run on asyncpg;
* the paged count, the seed read and the census page return what a Python reference returns;
* a whole sweep call, with the cursor, runs end to end on PostgreSQL.

Restated facts (repositories/restatement.py): the second part runs cases of
test_restated_facts.py, test_restated_writers.py and
test_restated_sweep.py on PostgreSQL, with one parameter value where
the others differ in no statement or lock. It also holds the cases that only a real server can
show:

* a digest whose transaction is open while an erase or a correction commits;
* an erase that waits for a writer, and a writer that finds an erase;
* a fold and a sweep of one fact, which take their row locks in one order.

A test of the read forms seeds its own rows under a fresh random ``userId`` and deletes them
afterwards. A test of restated facts empties every table afterwards.
"""

# ruff: noqa: F811 -- the imported autouse fixture is requested by name

from __future__ import annotations

import asyncio
import inspect
import os
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, update

from memtrunk_memory.clients.embedder_client import current_embedder_model
from memtrunk_memory.ingestion import consolidation, dedup_sweep
from memtrunk_memory.repositories import erase_guard, restatement, session_memory
from memtrunk_memory.shared.models import MemoryBase, SessionMemory
from tests import test_restated_facts as facts_cases
from tests import test_restated_sweep as sweep_cases
from tests import test_restated_writers as writer_cases
from tests.dedup_sweep_support import (  # noqa: F401 (the fixture is autouse)
    DEPLOY_DEVELOP,
    DEPLOY_MAIN,
    LATER_TS,
    MARIA,
    PRIYA,
    fake_providers,
    script,
    seed,
    settings,
    sweep,
    verdict_per_pair,
)
from tests.erase_race_support import (
    TS,
    USER,
    Sessionmaker,
    configure,
    during,
    erase,
    leaks,
    waits_for_a_lock,
)
from tests.restated_support import (
    BASE,
    CHANGED,
    LATEST,
    MARKS,
    ONE,
    S1,
    S2,
    S3,
    TWO,
    adjudicate_with,
    nothing,
    nothing_is_stored,
    ready_digest,
    restated,
    row,
    say,
    shapes,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
)

_DIRECT_URL = os.environ.get("MEMTRUNK_TEST_PG_DIRECT_URL")

pytestmark = pytest.mark.skipif(
    not _DIRECT_URL, reason="requires MEMTRUNK_TEST_PG_DIRECT_URL (live PG bed)"
)

_PROJECT = "pA"


@pytest_asyncio.fixture
async def owner(pg_sessionmaker):
    name = f"test-dedup-reads-{uuid.uuid4().hex}"
    yield name
    async with pg_sessionmaker() as session:
        await session.execute(delete(SessionMemory).where(SessionMemory.userId == name))
        await session.commit()


async def _owner_rows(sm, owner: str) -> list[SessionMemory]:
    async with sm() as session:
        stmt = select(SessionMemory).where(SessionMemory.userId == owner).order_by(SessionMemory.id)
        return list((await session.scalars(stmt)).all())


async def _seed_mixed(sm, owner: str) -> None:
    """Rows of two projects. Two rows are stamped and one is retired, so every filter matters."""
    await seed([MARIA, DEPLOY_MAIN], user_id=owner)
    await seed([PRIYA, DEPLOY_DEVELOP], user_id=owner, project=_PROJECT, event_ts=LATER_TS)
    async with sm() as session:
        stmt = (
            select(SessionMemory.id).where(SessionMemory.userId == owner).order_by(SessionMemory.id)
        )
        ids = list((await session.scalars(stmt)).all())
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id == ids[1])
            .values(dedupCheckedAt="2026-01-01T00:00:00Z")
        )
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == ids[2]).values(isLatest=False)
        )
        await session.commit()


@pytest.mark.parametrize("project", [None, _PROJECT], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("page_rows", [1, 2, 1000])
async def test_the_paged_count_and_the_seed_read_match_the_stored_rows(
    pg_sessionmaker, owner, monkeypatch, page_rows, project
):
    monkeypatch.setattr(session_memory, "_UNSWEPT_COUNT_PAGE_ROWS", page_rows)
    await _seed_mixed(pg_sessionmaker, owner)
    model = current_embedder_model()
    assert model is not None
    stored = await _owner_rows(pg_sessionmaker, owner)
    expected = [
        row.id
        for row in stored
        if row.isLatest
        and row.dedupCheckedAt is None
        and row.embedding is not None
        and row.embeddingModel == model
        and row.tier in ("semantic", "procedural")
        and (project is None or row.project == project)
    ]
    assert expected

    seeds = await session_memory.unswept_derived_rows(
        pg_sessionmaker, user_id=owner, embedding_model=model, project=project
    )
    total = await session_memory.count_unswept_derived(
        pg_sessionmaker, user_id=owner, embedding_model=model, project=project
    )
    capped = await session_memory.count_unswept_derived(
        pg_sessionmaker, user_id=owner, embedding_model=model, project=project, up_to_id=expected[0]
    )
    after = await session_memory.unswept_derived_rows(
        pg_sessionmaker, user_id=owner, embedding_model=model, project=project, after_id=expected[0]
    )

    assert [row["id"] for row in seeds] == expected
    assert total == len(expected)
    assert capped == 1
    assert [row["id"] for row in after] == expected[1:]


@pytest.mark.parametrize("project", [None, _PROJECT], ids=["unscoped", "scoped"])
async def test_the_census_page_walks_the_latest_derived_rows_in_id_order(
    pg_sessionmaker, owner, project
):
    await _seed_mixed(pg_sessionmaker, owner)
    stored = await _owner_rows(pg_sessionmaker, owner)
    expected = [
        (row.id, row.content)
        for row in stored
        if row.isLatest
        and row.tier in ("semantic", "procedural")
        and (project is None or row.project == project)
    ]

    first = await session_memory.latest_derived_text_page(
        pg_sessionmaker, user_id=owner, project=project, after_id=0, limit=1
    )
    rest = await session_memory.latest_derived_text_page(
        pg_sessionmaker, user_id=owner, project=project, after_id=first[-1][0], limit=100
    )

    assert first + rest == expected


async def test_a_whole_sweep_call_with_a_cursor_runs_on_postgres(
    pg_sessionmaker, owner, monkeypatch
):
    settings(monkeypatch, memoryDedupSweepMaxClustersPerCall=1)
    await seed([MARIA, DEPLOY_MAIN], user_id=owner)
    await seed([PRIYA, DEPLOY_DEVELOP], user_id=owner, event_ts=LATER_TS)
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    first = await sweep(user_id=owner, dry_run=True)
    second = await sweep(user_id=owner, dry_run=True, after_id=first["nextAfterId"])

    maria = first["nextAfterId"]
    assert first["debris"] == {"total": 0, "byReason": {}}
    assert first["unsweptBeforeCursor"] == 0 and first["remaining"] == 4
    assert [view["seedId"] for view in first["clusters"]] == [maria]
    assert second["debris"] is None
    assert [view["seedId"] for view in second["clusters"]] == [maria + 1]
    assert second["nextAfterId"] == maria + 1
    assert second["unsweptBeforeCursor"] == 1 and second["remaining"] == 4


@pytest_asyncio.fixture
async def sm(pg_sessionmaker, monkeypatch) -> AsyncIterator[Sessionmaker]:
    """The scratch database, emptied after each test, with the fake models."""
    monkeypatch.setenv("MEMORY_DB_STATEMENT_TIMEOUT_MS", "60000")
    configure(monkeypatch)
    yield pg_sessionmaker
    async with pg_sessionmaker() as session, session.begin():
        for table in reversed(MemoryBase.metadata.sorted_tables):
            await session.execute(table.delete())


def _shared(test: Callable[..., Any], **arguments: Any) -> Any:
    return pytest.param(test, arguments, id=test.__name__.removeprefix("test_"))


_SHARED = [
    _shared(facts_cases.test_a_restatement_keeps_its_own_wording_and_source),
    _shared(facts_cases.test_an_erase_keeps_what_the_other_session_states, first=S1),
    _shared(
        facts_cases.test_a_handover_keeps_a_corrected_fact_closed,
        calls=[[S1]],
        left={TWO: ("semantic", False, CHANGED), CHANGED: LATEST},
    ),
    _shared(
        facts_cases.test_a_handover_keeps_a_corrected_fact_closed,
        calls=[[S1, S3]],
        left={TWO: ("semantic", False, "gone")},
    ),
    _shared(facts_cases.test_three_sessions_hand_the_fact_over, order=(S1, S2, S3)),
    _shared(facts_cases.test_a_global_fact_is_handed_over_in_each_project),
    _shared(facts_cases.test_the_oldest_restatement_of_each_project_takes_over),
    _shared(facts_cases.test_a_handover_never_reaches_another_user, shared=True),
    _shared(facts_cases.test_a_project_delete_hands_over_to_another_project, kind="project"),
    _shared(facts_cases.test_a_project_delete_hands_over_to_another_project, kind="null project"),
    _shared(facts_cases.test_a_purge_that_stops_part_way_leaves_nothing_on_the_next_run, stop=5),
    _shared(
        facts_cases.test_an_erase_follows_a_chain_of_restatements,
        erased=[S1, S2, "s-lower"],
        left={"tail": LATEST},
    ),
    _shared(facts_cases.test_a_promoted_fact_counts_the_sessions_that_still_state_it),
    _shared(facts_cases.test_a_fact_with_more_sources_than_one_statement_reads_is_one_session),
    _shared(facts_cases.test_a_handover_of_more_facts_than_one_statement_reads),
    _shared(facts_cases.test_a_handover_sends_no_statement_for_each_fact),
    _shared(facts_cases.test_no_search_finds_a_restatement, tiers=None),
    _shared(facts_cases.test_each_search_finds_the_promoted_row),
    _shared(facts_cases.test_lists_and_counts_leave_restatements_out),
    _shared(facts_cases.test_a_restatement_that_commits_between_the_counts_is_left_out),
    _shared(facts_cases.test_the_session_inventory_counts_no_restatement),
    _shared(writer_cases.test_a_writer_restates_a_fact_of_another_session, writer="report"),
    _shared(
        writer_cases.test_a_writer_stores_nothing_after_an_erase_inside_the_adjudicator_call,
        writer="report",
    ),
    _shared(
        writer_cases.test_a_writer_stores_nothing_after_an_erase_inside_the_adjudicator_call,
        writer="turns",
    ),
    _shared(writer_cases.test_a_hidden_arm_stores_no_restatement),
    _shared(writer_cases.test_the_legacy_stage_mines_a_discarded_digest_again),
    _shared(sweep_cases.test_a_sweep_restates_the_loser_of_another_session),
    _shared(sweep_cases.test_an_erase_after_a_sweep_succeeds, erased=S1),
    _shared(sweep_cases.test_a_sweep_moves_the_restatements_of_a_loser, loser_session=S2),
]


@pytest.mark.parametrize("case, arguments", _SHARED)
async def test_restated_facts_on_postgresql(sm, monkeypatch, case, arguments) -> None:
    fixtures = {"sm": sm, "monkeypatch": monkeypatch}
    wanted = inspect.signature(case).parameters
    await case(**{name: found for name, found in fixtures.items() if name in wanted}, **arguments)


async def _ready_digest(sm: Sessionmaker, monkeypatch, *texts: str) -> None:
    """A fact of the first session, and working turns of the second one that restate it."""
    await say(sm, monkeypatch, S1)
    await ready_digest(sm, monkeypatch, *texts)


async def _discards_and_then_stores(sm: Sessionmaker) -> None:
    """The first digest run stores nothing. The job stays, and the next run stores its claims."""
    assert await consolidation.consolidate_working_to_episodic(sm) == 0
    await nothing_is_stored(sm)
    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    assert await leaks(sm, MARKS[S1]) == []


async def test_a_digest_restates_a_fact_of_another_session(sm, monkeypatch) -> None:
    await _ready_digest(sm, monkeypatch)
    adjudicate_with(monkeypatch, nothing)

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}


async def test_a_digest_stores_on_its_next_run_after_an_erase_inside_the_adjudicator_call(
    sm, monkeypatch
) -> None:
    await _ready_digest(sm, monkeypatch)
    ran = adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1))

    await _discards_and_then_stores(sm)

    assert ran == ["hook"]
    assert await shapes(sm) == {TWO: LATEST}


async def _digest_that_an_erase_meets(
    sm: Sessionmaker, monkeypatch, owner: Any, name: str, *, before: bool = False
) -> None:
    """A digest of the second session restates the fact of the first one. An erase of the first
    session starts inside its write, at ``owner.name``. The digest holds the erase lock from before
    its first insert, so the erase waits, and it runs after the commit."""
    await _ready_digest(sm, monkeypatch)
    adjudicate_with(monkeypatch, nothing)
    erasing: list[asyncio.Task[None]] = []
    waited: list[bool] = []

    async def start_the_erase() -> None:
        erasing.append(asyncio.ensure_future(erase(sm, "session", session_id=S1)))
        waited.append(await waits_for_a_lock(sm, erasing[0]))

    during(monkeypatch, owner, name, start_the_erase, before=before)

    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    await erasing[0]

    assert waited == [True]
    # The claim of the second session takes the place of the erased fact.
    assert await leaks(sm, MARKS[S1]) == []
    assert await shapes(sm) == {TWO: LATEST}
    async with sm() as session:
        statement = select(SessionMemory.id).where(SessionMemory.sessionId == S1)
        assert list(await session.scalars(statement)) == []
    assert await consolidation.consolidate_working_to_episodic(sm) == 0


async def test_an_erase_after_the_target_read_waits_for_the_digest_and_keeps_its_claim(
    sm, monkeypatch
) -> None:
    # The digest has read the fact and has not stored its claim.
    await _digest_that_an_erase_meets(sm, monkeypatch, restatement, "insert_memories", before=True)


async def test_a_digest_stores_on_its_next_run_after_an_erase_of_two_targets(
    sm, monkeypatch
) -> None:
    await say(sm, monkeypatch, S1, writer_cases.FIRST_REGION, verdict="DISTINCT")
    await _ready_digest(sm, monkeypatch, TWO, writer_cases.SECOND_REGION)
    adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1))

    await _discards_and_then_stores(sm)

    assert await shapes(sm) == {TWO: LATEST, writer_cases.SECOND_REGION: LATEST}


async def test_a_digest_stores_no_correction_of_an_erased_fact(sm, monkeypatch) -> None:
    await _ready_digest(sm, monkeypatch, CHANGED)
    adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1), decision="CORRECTION")

    await _discards_and_then_stores(sm)

    assert await shapes(sm) == {CHANGED: LATEST}


async def test_a_digest_stores_nothing_after_a_correction_and_an_erase(sm, monkeypatch) -> None:
    await _ready_digest(sm, monkeypatch)

    async def correct_then_erase() -> None:
        await say(sm, monkeypatch, S3, CHANGED, verdict="CORRECTION")
        await erase(sm, "session", session_id=S1)

    adjudicate_with(monkeypatch, correct_then_erase)

    assert await consolidation.consolidate_working_to_episodic(sm) == 0

    assert await shapes(sm) == {CHANGED: LATEST}
    assert await leaks(sm, MARKS[S1]) == []


async def test_a_fold_and_a_sweep_of_one_fact_do_not_deadlock(sm, monkeypatch) -> None:
    """The fold holds the restatement of its session and then writes the fact. The sweep merges
    that fact into a longer one and moves its restatements."""
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2)
    longer = f"{BASE} and the release branch of the billing service is stable otterthird"
    await say(sm, monkeypatch, S3, longer, verdict="DISTINCT")
    survivor, loser = await row(sm, longer), await row(sm, ONE)
    sweeping: list[asyncio.Task[None]] = []
    waited: list[bool] = []

    async def no_labels(_session: Any) -> None:
        return None

    async def start_the_sweep() -> None:
        if sweeping:
            return
        members = [
            {"id": r.id, "sourceIds": r.sourceIds, "importance": r.importance, "reinforcements": 0}
            for r in (survivor, loser)
        ]
        merge = dedup_sweep._apply_merge(
            sm,
            user_id=USER,
            survivor=members[0],
            losers=members[1:],
            stamp_ids=[loser.id],
            checked_iso=TS,
            write_labels=no_labels,
        )
        sweeping.append(asyncio.ensure_future(merge))
        waited.append(await waits_for_a_lock(sm, sweeping[0]))

    # The sweep starts after the first write of the fold, so the test sees the order of the two.
    for module in (restatement, session_memory):
        during(monkeypatch, module, "reinforce_fact", start_the_sweep)

    claim = await say(sm, monkeypatch, S2, ONE.upper())
    await asyncio.wait_for(sweeping[0], timeout=30)

    assert waited == [True]
    folded = await row(sm, TWO)
    assert claim[0] in folded.sourceIds
    assert folded.supersededBy == survivor.id
    assert (await row(sm, ONE)).tier == "restated"


async def test_an_erase_that_meets_a_fold_waits_for_the_digest_and_keeps_its_claim(
    sm, monkeypatch
) -> None:
    # The fold holds the row lock of the fact now. The erase waits at the erase lock, before it
    # takes a row lock.
    await _digest_that_an_erase_meets(sm, monkeypatch, session_memory, "reinforce_fact")


async def test_a_fold_of_its_own_stores_nothing_while_an_erase_runs(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    async with sm() as holder, holder.begin():
        await erase_guard.lock_for_erase(holder, USER)
        await say(sm, monkeypatch, S2)

    assert await shapes(sm) == {ONE: LATEST}


async def test_an_erase_waits_for_a_checked_restatement_and_hands_it_over(sm, monkeypatch) -> None:
    await _ready_digest(sm, monkeypatch)
    adjudicate_with(monkeypatch, nothing)
    erasing: list[asyncio.Task[None]] = []
    waited: list[bool] = []

    async def start_the_erase() -> None:
        erasing.append(asyncio.ensure_future(erase(sm, "session", session_id=S1)))
        waited.append(await waits_for_a_lock(sm, erasing[0]))

    during(monkeypatch, consolidation, "require_targets", start_the_erase)

    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    await erasing[0]

    assert waited == [True]
    assert await leaks(sm, MARKS[S1]) == []
    assert await shapes(sm) == {TWO: LATEST}
