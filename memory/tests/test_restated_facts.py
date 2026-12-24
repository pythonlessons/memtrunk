"""A stored fact never takes a source of another session, and an erase hands a fact over.

A claim of another session that restates a fact becomes a closed row of the tier ``restated``. A
delete of the fact puts the oldest restatement in its place. Each session states the fact in its
own words, so a marker word shows which text stays after an erase. The tests run on SQLite. The
sweep cases are in test_restated_sweep.py and the PostgreSQL cases in test_restated_facts_pg.py.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import itertools
from typing import Any

import pytest
from sqlalchemy import select, update

from memtrunk_memory import hooks_cli
from memtrunk_memory.admin import projects as admin_projects
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor, MemoryAdminError
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.repositories import export, purge, session_erasure, session_memory, stats
from memtrunk_memory.shared.models import MemoryConcept, MemoryProjectShare, SessionMemory
from tests.dedup_sweep_support import script, verdict_per_pair
from tests.erase_race_support import (
    OTHER_PROJECT,
    PROJECT,
    TS,
    USER,
    Sessionmaker,
    count,
    during,
    erase,
    install,
    leaks,
)
from tests.restated_support import (
    BASE,
    CHANGED,
    LATEST,
    MARKS,
    ONE,
    OTHER_USER,
    S1,
    S2,
    S3,
    STAMPS,
    TEXTS,
    THREE,
    TWO,
    WRITERS,
    Claims,
    Shape,
    adjudicate_with,
    claim_is_latest_and_alone,
    clear_consolidated,
    derived,
    digest,
    fact,
    forget,
    nothing,
    restated,
    row,
    say,
    search,
    shapes,
    turns_writer,
)
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)


async def test_a_restatement_keeps_its_own_wording_and_source(sm, monkeypatch) -> None:
    first = await say(sm, monkeypatch, S1)
    second = await say(sm, monkeypatch, S2)

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}
    stored_fact, restatement = await row(sm, ONE), await row(sm, TWO)
    assert (stored_fact.sourceIds, restatement.sourceIds) == (first, second)
    assert stored_fact.reinforcements == 1
    assert stored_fact.confidence == pytest.approx(0.64)
    assert stored_fact.lastReinforcedAt is not None
    assert (restatement.confidence, restatement.reinforcements) == (pytest.approx(0.6), 0)
    assert (restatement.ts, restatement.tvalidEnd) == (STAMPS[S2], STAMPS[S2])
    assert (restatement.role, restatement.project) == ("fact", PROJECT)
    assert restatement.concepts and restatement.embedding is not None
    assert await count(sm, MemoryConcept, MemoryConcept.memoryId == restatement.id) == 0


@pytest.mark.parametrize("first", [S1, S2])
async def test_an_erase_keeps_what_the_other_session_states(sm, monkeypatch, first: str) -> None:
    other = S2 if first == S1 else S1
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2)

    await erase(sm, "session", session_id=first)

    assert await shapes(sm) == {TEXTS[other]: LATEST}
    assert await leaks(sm, MARKS[first]) == []
    assert await leaks(sm, MARKS[other]) != []

    await erase(sm, "session", session_id=other)

    assert await derived(sm) == []
    assert await leaks(sm, MARKS[first]) == await leaks(sm, MARKS[other]) == []


async def test_a_fact_of_one_session_goes_with_it(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)

    await erase(sm, "session", session_id=S2)

    assert await shapes(sm) == {ONE: LATEST}

    await erase(sm, "session", session_id=S1)

    assert await derived(sm) == []
    assert await leaks(sm, MARKS[S1]) == []


@pytest.mark.parametrize(
    "erased, left",
    [(S1, {CHANGED: LATEST}), (S2, {ONE: ("semantic", False, "gone")})],
)
async def test_an_erase_around_a_correction_of_another_session(
    sm, monkeypatch, erased: str, left: dict[str, Shape]
) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2, CHANGED, verdict="CORRECTION")
    assert await shapes(sm) == {ONE: ("semantic", False, CHANGED), CHANGED: LATEST}

    await erase(sm, "session", session_id=erased)

    assert await shapes(sm) == left
    assert await leaks(sm, MARKS[S1] if erased == S1 else "develop") == []


async def _restate_then_correct(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2)
    await say(sm, monkeypatch, S3, CHANGED, verdict="CORRECTION")


@pytest.mark.parametrize(
    "calls, left",
    [
        ([[S1]], {TWO: ("semantic", False, CHANGED), CHANGED: LATEST}),
        ([[S1, S3]], {TWO: ("semantic", False, "gone")}),
        ([[S3], [S1]], {TWO: ("semantic", False, "gone")}),
        ([[S1], [S3]], {TWO: ("semantic", False, "gone")}),
        ([[S2]], {ONE: ("semantic", False, CHANGED), CHANGED: LATEST}),
    ],
)
async def test_a_handover_keeps_a_corrected_fact_closed(
    sm, monkeypatch, calls: list[list[str]], left: dict[str, Shape]
) -> None:
    await _restate_then_correct(sm, monkeypatch)
    correction = (await row(sm, CHANGED)).id
    closed_at = (await row(sm, ONE)).tvalidEnd

    for sessions in calls:
        await forget(sm, *sessions)

    assert await shapes(sm) == left
    for session_id in itertools.chain(*calls):
        if session_id != S3:
            assert await leaks(sm, MARKS[session_id]) == []
    for found in await derived(sm):
        if found.content != CHANGED:
            assert found.supersededBy == correction
        if found.content == TWO and S1 in itertools.chain(*calls):
            assert found.tvalidEnd == closed_at


@pytest.mark.parametrize("erased", [S1, S2])
async def test_a_fact_with_two_sessions_from_before_still_refuses(sm, erased: str) -> None:
    sources = [await digest(sm, session_id, BASE) for session_id in (S1, S2)]
    await fact(sm, BASE, sourceIds=sources)

    with pytest.raises(MemoryAdminError) as refusal:
        await erase(sm, "session", session_id=erased)

    assert refusal.value.status_code == 409


@pytest.mark.parametrize("order", list(itertools.permutations((S1, S2, S3))))
async def test_three_sessions_hand_the_fact_over(sm, monkeypatch, order) -> None:
    for session_id in (S1, S2, S3):
        await say(sm, monkeypatch, session_id)
    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE), THREE: restated(ONE)}
    remaining = [S1, S2, S3]

    for erased in order:
        await erase(sm, "session", session_id=erased)
        remaining.remove(erased)

        oldest = TEXTS[remaining[0]] if remaining else None
        assert await shapes(sm) == {
            TEXTS[s]: LATEST if TEXTS[s] == oldest else restated(oldest) for s in remaining
        }
        assert await leaks(sm, MARKS[erased]) == []


async def test_an_erase_of_two_sessions_hands_the_fact_to_the_third(sm, monkeypatch) -> None:
    for session_id in (S1, S2, S3):
        await say(sm, monkeypatch, session_id)

    await forget(sm, S1, S2)

    assert await shapes(sm) == {THREE: LATEST}
    assert await leaks(sm, MARKS[S1]) == await leaks(sm, MARKS[S2]) == []


async def test_a_session_that_states_a_fact_again_folds_into_it(sm, monkeypatch) -> None:
    first = await say(sm, monkeypatch, S1)
    second = await say(sm, monkeypatch, S1, TWO)

    assert await shapes(sm) == {ONE: LATEST}
    assert (await row(sm, ONE)).sourceIds == first + second


async def test_a_session_has_one_restatement_of_a_fact(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    second = await say(sm, monkeypatch, S2)
    again = await say(sm, monkeypatch, S2, THREE)

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}
    restatement = await row(sm, TWO)
    assert restatement.sourceIds == second + again
    assert restatement.reinforcements == 1
    assert restatement.confidence == pytest.approx(0.64)
    assert restatement.lastReinforcedAt is not None
    assert (await row(sm, ONE)).reinforcements == 2


async def test_two_claims_of_one_batch_give_one_restatement(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    source = await digest(sm, S2, TWO)
    script(monkeypatch, verdict_per_pair("DUPLICATE"))

    await consolidation.ingest_facts(
        sm,
        user_id=USER,
        facts=[{"text": TWO, "type": "fact"}, {"text": THREE, "type": "fact"}],
        source_ids=[source],
        event_ts=TS,
        project=PROJECT,
    )

    found = await shapes(sm)
    assert found[ONE] == LATEST
    assert [shape for shape in found.values() if shape != LATEST] == [restated(ONE)]
    assert (await row(sm, ONE)).reinforcements == 2


async def test_a_verbatim_claim_of_another_session_is_restated(sm, monkeypatch) -> None:
    first = await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2, ONE, verdict="DISTINCT")

    stored_fact, restatement = await derived(sm)
    assert (stored_fact.tier, restatement.tier) == ("semantic", "restated")
    assert stored_fact.sourceIds == first
    assert restatement.supersededBy == stored_fact.id


async def test_the_same_session_id_of_another_project_is_another_session(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1, project=None)
    await say(sm, monkeypatch, S1, TWO)

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}


@pytest.mark.parametrize("unknown", ["fact", "claim", "both", "claim without a session"])
async def test_an_unknown_source_counts_as_another_session(sm, monkeypatch, unknown: str) -> None:
    await say(sm, monkeypatch, S1, source_ids=[999_999] if unknown in ("fact", "both") else None)
    if unknown in ("claim", "both"):
        await say(sm, monkeypatch, S1, TWO, source_ids=[999_998])
    elif unknown == "claim without a session":
        source = await digest(sm, None, TWO)
        await say(sm, monkeypatch, S1, TWO, source_ids=[source])
    else:
        await say(sm, monkeypatch, S1, TWO)

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}


async def test_two_claims_of_unknown_sessions_share_no_restatement(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2, TWO, source_ids=[999_998])
    await say(sm, monkeypatch, S3, THREE, source_ids=[999_999])

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE), THREE: restated(ONE)}


async def test_a_partly_unknown_lineage_counts_as_another_session(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    stored_fact = await row(sm, ONE)
    async with sm() as session, session.begin():
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id == stored_fact.id)
            .values(sourceIds=[*stored_fact.sourceIds, 999_999])
        )

    await say(sm, monkeypatch, S1, TWO)

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}


async def test_a_remembered_fact_without_a_session_takes_no_source(sm, monkeypatch) -> None:
    await fact(sm, ONE)

    await say(sm, monkeypatch, S2)

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}
    assert (await row(sm, ONE)).sourceIds is None
    await erase(sm, "session", session_id=S2)
    assert await shapes(sm) == {ONE: LATEST}


@pytest.mark.parametrize("claiming, merged", [(S1, True), (S2, False)])
async def test_a_remembered_fact_belongs_to_its_own_session(
    sm, monkeypatch, claiming: str, merged: bool
) -> None:
    await fact(sm, ONE, sessionId=S1)

    source = await say(sm, monkeypatch, claiming, TWO)

    expected = {ONE: LATEST} if merged else {ONE: LATEST, TWO: restated(ONE)}
    assert await shapes(sm) == expected
    assert (await row(sm, ONE)).sourceIds == (source if merged else None)


async def test_a_global_fact_is_handed_over_in_each_project(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1, project=None)
    await say(sm, monkeypatch, S2)
    await say(sm, monkeypatch, S3, project=OTHER_PROJECT)
    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE), THREE: restated(ONE)}

    await forget(sm, S1, project=None)

    assert await shapes(sm) == {TWO: LATEST, THREE: LATEST}
    assert [(r.content, r.project) for r in await derived(sm)] == [
        (TWO, PROJECT),
        (THREE, OTHER_PROJECT),
    ]
    assert await leaks(sm, MARKS[S1]) == []


async def test_the_oldest_restatement_of_each_project_takes_over(sm, monkeypatch) -> None:
    older, newer = "2019-05-01T00:00:00.000Z", "2019-06-01T00:00:00.000Z"
    await say(sm, monkeypatch, S1, project=None)
    head = (await row(sm, ONE)).id
    source = await digest(sm, S2, "x")
    closed = {"tier": "restated", "isLatest": False, "supersededBy": head, "sourceIds": [source]}
    for content, ts, project in (
        ("newer here", newer, PROJECT),
        ("older here", older, PROJECT),
        ("older there", older, OTHER_PROJECT),
        ("older there too", older, OTHER_PROJECT),
    ):
        await fact(sm, content, ts=ts, project=project, **closed)

    await forget(sm, S1, project=None)

    assert await shapes(sm) == {
        "older here": LATEST,
        "newer here": restated("older here"),
        "older there": LATEST,
        "older there too": restated("older there"),
    }


@pytest.mark.parametrize("shared", [False, True])
async def test_a_handover_never_reaches_another_user(sm, monkeypatch, shared: bool) -> None:
    if shared:
        async with sm() as session, session.begin():
            session.add_all(
                MemoryProjectShare(id=user, project=PROJECT, userId=user, joinedAt=TS)
                for user in (USER, OTHER_USER)
            )
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2, user=OTHER_USER)
    head = (await row(sm, ONE)).id
    # An id that SQLite gave again can name a row of one user in a row of another.
    stray = {"userId": OTHER_USER, "tier": "restated", "isLatest": False, "supersededBy": head}
    await fact(sm, "a stray private text", **stray)
    before = await shapes(sm, OTHER_USER)

    await erase(sm, "session", session_id=S1)

    assert await shapes(sm, OTHER_USER) == before
    assert await derived(sm) == []
    assert (await row(sm, TWO, OTHER_USER)).isLatest


@pytest.mark.parametrize("kind", ["project", "null project"])
async def test_a_project_delete_hands_over_to_another_project(sm, monkeypatch, kind: str) -> None:
    deleted, kept = (PROJECT, None) if kind == "project" else (None, PROJECT)
    await say(sm, monkeypatch, S1, project=deleted)
    await say(sm, monkeypatch, S2, project=kept)
    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}

    actor = MemoryActor(
        user_id=USER,
        role="user",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )
    body = {"project": deleted or admin_projects.NO_PROJECT}
    await admin_projects.delete_project(actor, AdminCall(body=body))

    assert await shapes(sm) == {TWO: LATEST}
    assert (await row(sm, TWO)).project == kept
    assert await leaks(sm, MARKS[S1]) == []


# Six rows: a digest of each session, the fact and two restatements. A purge takes one row in each
# batch, in no set order, so the test counts the rows and never names them.
@pytest.mark.parametrize("stop", [3, 5, 7])
async def test_a_purge_that_stops_part_way_leaves_nothing_on_the_next_run(
    sm, monkeypatch, stop: int
) -> None:
    for session_id in (S1, S2, S3):
        await say(sm, monkeypatch, session_id)
    real, calls = purge.lock_for_erase, []

    async def lock(session: Any, user_id: str) -> None:
        calls.append(user_id)
        if len(calls) == stop:
            raise RuntimeError("the database went away")
        await real(session, user_id)

    monkeypatch.setattr(purge, "lock_for_erase", lock)
    with pytest.raises(purge.MemoryPurgeError) as stopped:
        await purge.delete_by_user(sm, USER, batch=1)
    assert stopped.value.table == "session_memory"
    assert await count(sm, SessionMemory, SessionMemory.userId == USER) == 8 - stop

    monkeypatch.setattr(purge, "lock_for_erase", real)
    await erase(sm, "purge")

    assert await count(sm, SessionMemory, SessionMemory.userId == USER) == 0
    for mark in MARKS.values():
        assert await leaks(sm, mark) == []


async def test_an_erase_that_refused_for_a_global_fact_succeeds(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1, project=None)
    await say(sm, monkeypatch, S2)

    await erase(sm, "session", session_id=S2)

    assert await shapes(sm) == {ONE: LATEST}


async def test_a_procedure_takes_over_as_a_procedure(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2, procedure=True)

    await erase(sm, "session", session_id=S1)

    assert await shapes(sm) == {TWO: ("procedural", True, None)}


async def test_a_handed_over_fact_starts_its_decay_at_the_erase(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2)
    restatement = await row(sm, TWO)
    async with sm() as session, session.begin():
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id == restatement.id)
            .values(enrichedAt=TS, dedupCheckedAt=TS)
        )

    await erase(sm, "session", session_id=S1)

    promoted = await row(sm, TWO)
    assert promoted.lastDecayedAt > "2025"
    assert promoted.dedupCheckedAt is None
    decayable = await session_memory.get_decayable_derived(
        sm, anchor_cutoff_iso="2025-01-01T00:00:00.000Z"
    )
    assert [r["id"] for r in decayable] == []


@pytest.mark.parametrize("tiers", [None, ["restated"]])
async def test_no_search_finds_a_restatement(sm, monkeypatch, tiers) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2)

    found = await search(sm, (await row(sm, TWO)).id, tiers)

    assert found == dict.fromkeys(("lexical", "dense", "concept", "chunk"), False)


async def test_each_search_finds_the_promoted_row(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2)
    target = (await row(sm, TWO)).id

    await erase(sm, "session", session_id=S1)

    found = await search(sm, target, None)
    assert found == dict.fromkeys(("lexical", "dense", "concept", "chunk"), True)
    concepts = select(MemoryConcept.concept).where(MemoryConcept.memoryId == target)
    async with sm() as session:
        assert sorted(await session.scalars(concepts)) == sorted((await row(sm, TWO)).concepts)


async def test_restatements_do_not_change_what_a_lexical_search_returns(sm) -> None:
    head = await fact(sm, "the kiwi harvest starts early", project=PROJECT)
    for n in range(20):
        await fact(sm, f"filler number {n} about invoices", project=PROJECT)
    query = "kiwi alpha beta gamma delta epsilon"
    before = await session_memory.lexical_search(sm, user_id=USER, query=query, project=PROJECT)
    assert [memory_id for memory_id, _ in before] == [head]

    closed = {"tier": "restated", "isLatest": False, "supersededBy": head, "project": PROJECT}
    for n in range(200):
        await fact(sm, f"the kiwi harvest starts early {n}", **closed)

    after = await session_memory.lexical_search(sm, user_id=USER, query=query, project=PROJECT)
    assert [memory_id for memory_id, _ in after] == [head]


async def test_lists_and_counts_leave_restatements_out(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S2)

    assert (await stats.tier_counts(sm, user_id=USER)).keys() == {"episodic", "semantic"}
    assert await stats.knowledge_type_counts(sm, user_id=USER) == {"fact": 1}
    assert await stats.project_counts(sm, user_id=USER) == {PROJECT: 3}
    embeddings = await stats.embedding_counts(sm, user_id=USER)
    assert embeddings == {"embedded": 1, "unembedded": 2}
    listed = await stats.browse_memories(sm, user_id=USER)
    assert (listed["total"], {r["tier"] for r in listed["rows"]}) == (3, {"episodic", "semantic"})
    asked = await stats.browse_memories(sm, user_id=USER, tier="restated")
    assert [r["content"] for r in asked["rows"]] == [TWO]
    stored = await hooks_cli.store_rows(USER)
    assert stored["byTier"] == {"episodic": 2, "semantic": 1}
    assert stored["byRole"] == {"fact": 1, "summary": 2}
    async with sm() as session:
        inventory = await session_erasure.inventory(session, user_id=USER, project=PROJECT)
        high_water = (await export.owned_extent(session, USER))[1]
        page, _ = await export.owned_page(
            session, USER, after=0, high_water=high_water, remaining=1_000_000
        )
    assert inventory["nullSessionRows"] == 1
    assert TWO in [r["content"] for r in page]


# The erase during the adjudicator call.


@pytest.mark.parametrize("writer", WRITERS)
async def test_a_writer_restates_a_fact_of_another_session(sm, monkeypatch, writer: str) -> None:
    await say(sm, monkeypatch, S1)
    adjudicate_with(monkeypatch, nothing)

    await WRITERS[writer](sm, monkeypatch)

    assert await shapes(sm) == {ONE: LATEST, TWO: restated(ONE)}


def no_known_facts(monkeypatch) -> None:
    """A prompt that shows the erased fact makes the writer discard its result, which the tests
    of the shown facts cover. These tests are about the fold."""
    monkeypatch.setattr(consolidation, "known_facts_enabled", lambda: False)


@pytest.mark.parametrize("writer", WRITERS)
async def test_an_erase_inside_the_adjudicator_call_keeps_the_claim(
    sm, monkeypatch, writer: str
) -> None:
    no_known_facts(monkeypatch)
    await say(sm, monkeypatch, S1)
    ran = adjudicate_with(monkeypatch, lambda: erase(sm, "session", session_id=S1))

    await WRITERS[writer](sm, monkeypatch)

    assert ran == ["hook"]
    await claim_is_latest_and_alone(sm)


@pytest.mark.parametrize("writer", WRITERS)
async def test_an_erase_after_the_target_read_keeps_the_claim(sm, monkeypatch, writer: str) -> None:
    """The erase commits after the fold read the target and before the restatement is written, so
    only the check before the commit can see it."""
    from memtrunk_memory.repositories import restatement

    no_known_facts(monkeypatch)
    await say(sm, monkeypatch, S1)
    adjudicate_with(monkeypatch, nothing)
    during(
        monkeypatch,
        restatement,
        "insert_memories",
        lambda: erase(sm, "session", session_id=S1),
        before=True,
    )

    await WRITERS[writer](sm, monkeypatch)

    await claim_is_latest_and_alone(sm)


async def test_a_restatement_that_an_erase_moved_stays_a_restatement(sm, monkeypatch) -> None:
    """The writer folds into the restatement of its session, and the erase commits after that
    read. The oldest restatement takes the place of the fact, and the folded one follows it."""
    from memtrunk_memory.repositories import restatement

    await say(sm, monkeypatch, S1)
    await say(sm, monkeypatch, S3)
    await say(sm, monkeypatch, S2)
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
    await digest(sm, S2, TWO)
    await clear_consolidated(sm, S2)
    install(monkeypatch, Claims(), "facts")
    digests = [d for d in await session_memory.get_unconsumed_digests(sm) if d["content"] != "x"]

    await consolidation.consolidate_episodic_to_semantic(sm, digests)

    assert await shapes(sm) == {THREE: LATEST, TWO: restated(THREE)}


async def test_a_row_that_took_the_id_of_the_target_stays_untouched(sm, monkeypatch) -> None:
    await digest(sm, S2, TWO)
    await clear_consolidated(sm, S2)
    await say(sm, monkeypatch, S1)
    target = (await row(sm, ONE)).id
    newcomers: list[int] = []

    async def erase_and_reuse() -> None:
        await erase(sm, "session", session_id=S1)
        while target not in newcomers:
            # The same words, so only the identity of the earlier read tells the rows apart.
            newcomers.append(await fact(sm, ONE, sessionId=S3, project=PROJECT))

    adjudicate_with(monkeypatch, erase_and_reuse)
    install(monkeypatch, Claims(), "facts")
    digests = await session_memory.get_unconsumed_digests(sm)

    await consolidation.consolidate_episodic_to_semantic(sm, digests)

    for unrelated in await derived(sm):
        if unrelated.content != TWO:
            assert (unrelated.reinforcements, unrelated.sourceIds) == (0, None)
    assert (await shapes(sm))[TWO] == LATEST


async def test_a_row_that_took_the_id_after_the_candidate_read_is_not_a_target(
    sm, monkeypatch
) -> None:
    from memtrunk_memory.repositories import restatement

    await digest(sm, S2, TWO)
    await clear_consolidated(sm, S2)
    await say(sm, monkeypatch, S1)
    target = (await row(sm, ONE)).id
    newcomers: list[int] = []

    async def erase_and_reuse() -> None:
        await erase(sm, "session", session_id=S1)
        while target not in newcomers:
            text = f"unrelated row {len(newcomers)}"
            newcomers.append(await fact(sm, text, sessionId=S3, project=PROJECT))

    adjudicate_with(monkeypatch, nothing)
    during(monkeypatch, restatement, "stored_rows", erase_and_reuse, before=True)
    install(monkeypatch, Claims(), "facts")
    digests = await session_memory.get_unconsumed_digests(sm)

    await consolidation.consolidate_episodic_to_semantic(sm, digests)

    for unrelated in await derived(sm):
        if unrelated.content != TWO:
            assert (unrelated.reinforcements, unrelated.sourceIds) == (0, None)
    assert (await shapes(sm))[TWO] == LATEST


async def test_a_claim_of_a_gone_fact_joins_no_restatement_of_that_id(sm, monkeypatch) -> None:
    await digest(sm, S2, TWO)
    await clear_consolidated(sm, S2)
    await say(sm, monkeypatch, S1)
    target = (await row(sm, ONE)).id
    newcomers: list[int] = []

    async def erase_and_reuse() -> None:
        await erase(sm, "session", session_id=S1)
        while target not in newcomers:
            text = f"unrelated row {len(newcomers)}"
            newcomers.append(await fact(sm, text, sessionId=S3, project=PROJECT))
        # The new row has a restatement of the second session, the session of the claim.
        await _link(sm, "a restatement of the new row", S2, target)

    adjudicate_with(monkeypatch, erase_and_reuse)
    install(monkeypatch, Claims(), "facts")
    digests = await session_memory.get_unconsumed_digests(sm)

    await consolidation.consolidate_episodic_to_semantic(sm, digests)

    found = await shapes(sm)
    assert found[TWO] == LATEST
    assert found["a restatement of the new row"][:2] == ("restated", False)
    assert (await row(sm, "a restatement of the new row")).reinforcements == 0


async def test_a_hidden_arm_stores_no_restatement(sm, monkeypatch) -> None:
    await say(sm, monkeypatch, S1)
    before = (await row(sm, ONE)).reinforcements
    adjudicate_with(monkeypatch, nothing)

    await turns_writer(sm, monkeypatch, mode="shadow")

    assert await shapes(sm) == {ONE: LATEST}
    assert (await row(sm, ONE)).reinforcements == before


# A restatement of a restatement, which a fold and a sweep that overlap can leave behind.


async def _link(sm: Sessionmaker, content: str, session_id: str, target: int) -> int:
    source = await digest(sm, session_id, content)
    closed = {"tier": "restated", "isLatest": False, "supersededBy": target}
    return await fact(sm, content, sourceIds=[source], **closed)


async def _chain(sm: Sessionmaker) -> None:
    source = await digest(sm, S1, "head")
    head = await fact(sm, "head", sourceIds=[source])
    middle = await _link(sm, "middle", S2, head)
    lower = await _link(sm, "lower", "s-lower", middle)
    await _link(sm, "tail", S3, lower)


@pytest.mark.parametrize(
    "erased, left",
    [
        (
            [S2],
            {
                "head": LATEST,
                "lower": restated("head"),
                "tail": restated("lower"),
            },
        ),
        ([S2, "s-lower"], {"head": LATEST, "tail": restated("head")}),
        ([S1, S2, "s-lower"], {"tail": LATEST}),
        (["s-lower", S1], {"middle": LATEST, "tail": restated("middle")}),
    ],
)
async def test_an_erase_follows_a_chain_of_restatements(
    sm, erased: list[str], left: dict[str, Shape]
) -> None:
    await _chain(sm)

    await forget(sm, *erased)

    assert await shapes(sm) == left


async def test_an_erase_ends_at_a_cycle_of_restatements(sm) -> None:
    source = await digest(sm, S2, "x")
    closed = {"tier": "restated", "isLatest": False, "sourceIds": [source]}
    first = await fact(sm, "first of the cycle", supersededBy=999_999, **closed)
    second = await fact(sm, "second of the cycle", supersededBy=first, **closed)
    async with sm() as session, session.begin():
        await session.execute(
            update(SessionMemory).where(SessionMemory.id == first).values(supersededBy=second)
        )
    await _link(sm, "tail", S3, first)

    await asyncio.wait_for(forget(sm, S2), timeout=30)

    assert [r.content for r in await derived(sm)] == ["tail"]
