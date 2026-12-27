"""An erase of a project takes the waiting turns with no project that belong to it."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import pytest
from sqlalchemy import select

from memtrunk_memory import api
from memtrunk_memory._facade import erasure
from memtrunk_memory.injection.ledger_erase import clear_on_commit
from memtrunk_memory.repositories import capture_inbox, erased_turns, session_memory, stats
from memtrunk_memory.shared.platform.logs import logger
from memtrunk_memory.shared.models import SessionMemory, SessionMemoryChunk
from tests import erase_loose_turns_support as loose
from tests import test_digest_chunk_coverage as coverage
from tests.erase_loose_turns_support import A, B, LINKED, SECOND, SESSION
from tests.erase_race_support import USER, add_row

sm = coverage.sm

PUBLIC_DELETES = (api.session_memory_delete_by_project, api.capture_inbox_delete_by_project)


async def test_no_digest_reads_a_turn_of_the_erased_project(sm, monkeypatch) -> None:
    kept = await loose.add(sm, 1, A)
    erased = await loose.add(sm, 2, B)
    follower = await loose.add(sm, 3, None)

    result = await loose.erase_project()

    read = await loose.digest_of(sm, monkeypatch)
    assert kept in read
    assert follower not in read
    assert await loose.stored_texts(sm) >= {kept}
    assert not {erased, follower} & await loose.stored_texts(sm)
    assert not {erased, follower} & await loose.captured_texts(sm)
    assert result["deletedMemories"] == 2


async def test_a_captured_turn_that_waits_for_enrichment_is_erased_too(sm, monkeypatch) -> None:
    kept = await loose.add(sm, 1, A)
    await loose.add(sm, 2, B)
    follower = await loose.add(sm, 3, None, stored=False)

    await loose.erase_project()
    await loose.enrich(sm)

    assert follower not in await loose.captured_texts(sm)
    assert follower not in await loose.stored_texts(sm)
    assert follower not in await loose.digest_of(sm, monkeypatch)
    assert kept in await loose.stored_texts(sm)


async def test_an_erased_project_that_waits_for_enrichment_places_a_stored_turn(sm) -> None:
    await loose.add(sm, 1, A)
    await loose.add(sm, 2, B, stored=False)
    follower = await loose.add(sm, 3, None)

    await loose.erase_project()

    assert follower not in await loose.stored_texts(sm)
    assert follower not in await loose.captured_texts(sm)


async def test_a_turn_that_the_stored_rows_put_in_the_project_is_erased(sm) -> None:
    """The stored rows and the captured turns agree on the project of the erase."""
    await loose.add(sm, 1, A)
    await loose.add(sm, 2, B)
    await loose.add(sm, 3, B, stored=False)
    follower = await loose.add(sm, 4, None)

    await loose.erase_project()

    assert follower not in await loose.stored_texts(sm)
    assert follower not in await loose.captured_texts(sm)


async def test_a_captured_turn_that_waits_places_after_a_stored_turn_of_its_time(sm) -> None:
    await loose.add(sm, 1, B)
    follower = await loose.add(sm, 1, None, stored=False)

    await loose.erase_project()

    assert follower not in await loose.captured_texts(sm)


async def test_an_erase_takes_only_the_turns_that_follow_its_project(sm) -> None:
    ids = [await loose.add(sm, n, project) for n, project in enumerate((A, None, B, None, A, None))]

    await loose.erase_project()

    kept = {ids[0], ids[1], ids[4], ids[5]}
    assert await loose.stored_texts(sm) == kept
    assert await loose.captured_texts(sm) == kept
    assert await loose.projects_of(sm, ids[1]) == (None, None)
    assert await loose.projects_of(sm, ids[5]) == (None, None)


async def test_each_session_places_its_own_turns(sm) -> None:
    await loose.add(sm, 1, A)
    await loose.add(sm, 2, B)
    erased = await loose.add(sm, 3, None)
    await loose.add(sm, 1, B, session_id=SECOND)
    await loose.add(sm, 2, A, session_id=SECOND)
    stays = await loose.add(sm, 3, None, session_id=SECOND)

    await loose.erase_project()

    assert erased not in await loose.stored_texts(sm)
    assert stays in await loose.stored_texts(sm)


async def test_another_user_of_the_same_project_and_session_keeps_each_turn(sm) -> None:
    await loose.add(sm, 1, B)
    theirs = [await loose.add(sm, n, p, user="other-user") for n, p in ((2, B), (3, None))]
    stored_only = await loose.add(sm, 4, None, user="other-user", stored=False)

    await loose.erase_project()

    assert await loose.stored_texts(sm) == set(theirs)
    assert await loose.captured_texts(sm) == {*theirs, stored_only}
    assert await loose.projects_of(sm, theirs[1]) == (None, None)


async def test_an_erase_of_one_key_keeps_a_linked_key_and_the_turns_it_places(sm) -> None:
    await loose.add(sm, 1, B)
    erased = await loose.add(sm, 2, None)
    linked = [await loose.add(sm, n, p) for n, p in ((3, LINKED), (4, None))]

    await loose.erase_project()

    assert erased not in await loose.stored_texts(sm)
    assert await loose.stored_texts(sm) == set(linked)
    assert await loose.projects_of(sm, linked[1]) == (None, None)


async def test_a_subagent_turn_follows_the_project_before_it(sm) -> None:
    await loose.add(sm, 1, B)
    erased = await loose.add(sm, 2, None, kind="subagent")

    await loose.erase_project()

    assert erased not in await loose.stored_texts(sm)


async def test_a_subagent_turn_places_no_other_turn(sm) -> None:
    await loose.add(sm, 1, A)
    erased = await loose.add(sm, 2, B, kind="subagent")
    stays = await loose.add(sm, 3, None)
    waits = await loose.add(sm, 4, None, stored=False)

    await loose.erase_project()

    assert erased not in await loose.stored_texts(sm)
    assert stays in await loose.stored_texts(sm)
    assert waits in await loose.captured_texts(sm)


async def test_a_turn_that_a_digest_read_stays_with_no_project(sm) -> None:
    await loose.add(sm, 1, B)
    read = await loose.add(sm, 2, None, consolidatedAt=loose.ts(9), tier="episodic")
    await loose.add(sm, 3, None)

    await loose.erase_project()

    assert await loose.stored_texts(sm) == {read}
    assert await loose.captured_texts(sm) == {read}
    assert await loose.projects_of(sm, read) == (None, None)


async def test_a_session_erase_takes_the_turns_that_follow_its_project(sm, monkeypatch) -> None:
    kept = await loose.add(sm, 1, A)
    await loose.add(sm, 2, B)
    follower = await loose.add(sm, 3, None)

    result = await loose.erase_sessions()

    assert result["deleted"]["session_memory"] == 2
    assert result["deleted"]["memory_capture_turn"] == 2
    assert await loose.stored_texts(sm) == {kept}
    assert follower not in await loose.digest_of(sm, monkeypatch)


async def test_a_session_erase_keeps_the_turns_of_another_session(sm) -> None:
    await loose.add(sm, 1, B)
    await loose.add(sm, 1, B, session_id=SECOND)
    stays = await loose.add(sm, 2, None, session_id=SECOND)

    await loose.erase_sessions(SESSION)

    assert stays in await loose.stored_texts(sm)
    assert await loose.projects_of(sm, stays) == (None, None)


async def test_a_session_erase_deletes_the_chunks_of_a_turn_that_it_takes(sm) -> None:
    await loose.add(sm, 1, B)
    follower = await loose.add(sm, 2, None)
    async with sm() as session, session.begin():
        memory_id = await session.scalar(
            select(SessionMemory.id).where(SessionMemory.content == follower)
        )
        session.add(
            SessionMemoryChunk(memoryId=memory_id, chunkIndex=0, text=follower, userId="erase-user")
        )

    await loose.erase_sessions()

    async with sm() as session:
        assert not (await session.scalars(select(SessionMemoryChunk.id))).all()


async def test_a_refused_session_erase_changes_no_turn(sm) -> None:
    await loose.add(sm, 1, B)
    follower = await loose.add(sm, 2, None)
    async with sm() as session:
        source = await session.scalar(select(SessionMemory.id).where(SessionMemory.project == B))
    await add_row(sm, userId="erase-user", sessionId=SESSION, project=A, sourceIds=[source])

    try:
        await loose.erase_sessions()
    except Exception as exc:  # noqa: BLE001 - the admin error of a mixed lineage
        assert type(exc).__name__ == "MemoryAdminError"
    else:
        raise AssertionError("the erase must be refused")

    assert await loose.projects_of(sm, follower) == (None, None)


async def test_the_session_counts_hold_the_turns_that_an_erase_takes(sm) -> None:
    await loose.add(sm, 2, A)
    await loose.add(sm, 3, B)
    await loose.add(sm, 4, None, kind="interactive", originClass="owner")
    await loose.add(sm, 5, None)
    await loose.add(sm, 6, A)
    await loose.add(sm, 7, None)

    (session,) = (await loose.inventory())["sessions"]

    assert session["rowCount"] == 3
    assert (session["firstTs"], session["lastTs"]) == (loose.ts(3), loose.ts(5))
    assert session["tierCounts"] == {"working": 3}
    assert session["originClassCounts"] == {"unknown": 2, "owner": 1}
    assert session["sessionKindCounts"] == {"unknown": 2, "interactive": 1}
    assert (await loose.erase_sessions())["deleted"]["session_memory"] == 3


async def test_the_project_counts_hold_the_turns_that_an_erase_takes(sm) -> None:
    await loose.add(sm, 1, B)
    await loose.add(sm, 2, None)
    await loose.add(sm, 3, A)

    counts = await stats.project_counts(sm, user_id="erase-user")

    assert counts == {A: 1, B: 2, "(none)": 1}
    assert (await loose.erase_project())["deletedMemories"] == 2


async def test_an_archived_turn_places_a_later_turn(sm) -> None:
    await loose.add(sm, 1, A)
    placing = await loose.add(sm, 2, B)
    follower = await loose.add(sm, 3, None)
    await loose.archive(sm, placing)

    await loose.erase_project()

    assert follower not in await loose.stored_texts(sm)
    assert follower not in await loose.captured_texts(sm)


async def test_captured_turns_of_one_time_keep_their_order(sm) -> None:
    await loose.add(sm, 1, B, stored=False)
    follower = await loose.add(sm, 1, None, stored=False)

    await loose.erase_project()

    assert follower not in await loose.captured_texts(sm)


async def test_the_turns_of_another_user_place_nothing(sm) -> None:
    await loose.add(sm, 1, A)
    await loose.add(sm, 2, B, user="other-user")
    await loose.add(sm, 2, B, user="other-user", stored=False)
    mine = await loose.add(sm, 3, None)
    waits = await loose.add(sm, 4, None, stored=False)
    await loose.add(sm, 9, B)

    await loose.erase_project()

    assert mine in await loose.stored_texts(sm)
    assert waits in await loose.captured_texts(sm)


async def test_a_turn_that_belongs_to_none_is_in_no_project_count(sm) -> None:
    await loose.add(sm, 1, None)
    await loose.add(sm, 2, B)

    assert await stats.project_counts(sm, user_id="erase-user") == {B: 1, "(none)": 1}


async def test_the_group_with_no_project_counts_each_turn_once(sm) -> None:
    await loose.add(sm, 1, B)
    await loose.add(sm, 2, None)

    (session,) = (await loose.inventory("(none)"))["sessions"]

    assert session["rowCount"] == 1


async def test_the_session_counts_skip_a_session_that_the_list_does_not_hold(sm, passes) -> None:
    await loose.add(sm, 1, A)
    await loose.add(sm, 2, B, stored=False)
    await loose.add(sm, 3, None)

    assert (await loose.inventory())["sessions"] == []
    assert passes == []


async def test_the_session_list_stays_in_the_order_of_its_newest_turn(sm) -> None:
    await loose.add(sm, 3, B)
    await loose.add(sm, 1, B, session_id=SECOND)
    await loose.add(sm, 5, None, session_id=SECOND)

    listed = (await loose.inventory())["sessions"]

    assert [entry["sessionId"] for entry in listed] == [SECOND, SESSION]


@pytest.fixture
def passes(monkeypatch) -> list[str]:
    """The sessions that a placing pass of the erase reads."""
    read: list[str] = []
    real = erased_turns.placed_turns

    def record(user_id, session_ids, **kwargs):
        read.extend(session_ids)
        return real(user_id, session_ids, **kwargs)

    monkeypatch.setattr(erased_turns, "placed_turns", record)
    return read


async def test_an_erase_reads_only_the_sessions_that_it_can_change(sm, passes) -> None:
    await loose.add(sm, 1, B)
    await loose.add(sm, 2, None)
    await loose.add(sm, 1, B, session_id="s-no-loose")
    await loose.add(sm, 1, A, session_id="s-no-beta")
    await loose.add(sm, 2, None, session_id="s-no-beta")
    await loose.add(sm, 1, B, session_id="s-read")
    read = {"consolidatedAt": loose.ts(9), "tier": "episodic"}
    await loose.add(sm, 2, None, session_id="s-read", **read)

    await loose.erase_project()

    assert passes == [SESSION]


@pytest.mark.parametrize("fails", ["pass", "time"])
async def test_a_failed_or_slow_read_of_waiting_turns_keeps_the_project_counts(
    sm, monkeypatch, fails: str
) -> None:
    await loose.add(sm, 1, B)
    await loose.add(sm, 2, None)
    lines: list[str] = []
    monkeypatch.setattr(logger, "warn", lambda message, *_a, **_k: lines.append(message))
    if fails == "time":
        monkeypatch.setattr(erased_turns, "_COUNT_SECONDS", 0.0)
    else:

        def broken(*_args, **_kwargs):
            raise RuntimeError("quasarmarker")

        monkeypatch.setattr(erased_turns, "placed_turns", broken)

    assert await stats.project_counts(sm, user_id="erase-user") == {B: 1, "(none)": 1}

    kind = "TimeoutError" if fails == "time" else "RuntimeError"
    assert [line for line in lines if kind in line]
    assert not any("quasarmarker" in line for line in lines)


async def test_the_counts_of_a_user_with_no_waiting_turn_run_no_pass(sm, passes) -> None:
    await loose.add(sm, 1, B)
    await loose.add(sm, 2, None, consolidatedAt=loose.ts(9), tier="episodic")

    assert await stats.project_counts(sm, user_id="erase-user") == {B: 1, "(none)": 1}

    assert passes == []


async def test_an_erase_of_the_group_with_no_project_places_nothing(sm, passes) -> None:
    await loose.add(sm, 1, B)
    await loose.add(sm, 2, None)

    await loose.erase_project("(none)")

    assert passes == []


@pytest.mark.parametrize("captured_first", [False, True], ids=["memory_first", "captured_first"])
@pytest.mark.parametrize("anchor", ["stored", "captured", "no_capture"])
async def test_the_public_project_deletes_take_the_waiting_turns(
    sm, monkeypatch, anchor: str, captured_first: bool
) -> None:
    kept = await loose.add(sm, 1, A)
    placing = await loose.add(sm, 2, B, stored=anchor != "captured")
    if anchor == "no_capture":
        await loose.drop_captured(sm, placing)
    follower = await loose.add(sm, 3, None)

    async with sm() as session, session.begin():
        for delete in reversed(PUBLIC_DELETES) if captured_first else PUBLIC_DELETES:
            await delete(session, user_id=USER, project=B)

    assert follower not in await loose.stored_texts(sm)
    assert follower not in await loose.captured_texts(sm)
    read = await loose.digest_of(sm, monkeypatch)
    assert kept in read
    assert follower not in read


@pytest.mark.parametrize(
    ("delete", "repository"),
    [(PUBLIC_DELETES[0], session_memory), (PUBLIC_DELETES[1], capture_inbox)],
    ids=["memory", "captured"],
)
async def test_a_failed_public_project_delete_writes_no_project(
    sm, monkeypatch, delete, repository
) -> None:
    await loose.add(sm, 1, B)
    follower = await loose.add(sm, 2, None)

    async def broken(*_args, **_kwargs):
        raise RuntimeError("delete failed")

    monkeypatch.setattr(repository, "delete_by_project", broken)

    async with sm() as session, session.begin():
        with pytest.raises(RuntimeError):
            await delete(session, user_id=USER, project=B)

    assert await loose.projects_of(sm, follower) == (None, None)


@pytest.mark.parametrize("delete", PUBLIC_DELETES, ids=["memory", "captured"])
async def test_a_public_project_delete_locks_before_the_claim_and_marks_the_user(
    sm, monkeypatch, delete
) -> None:
    calls: list[str] = []
    for name in ("lock_for_erase", "claim_loose_turns"):
        real = getattr(erasure, name)

        async def spy(*args, _name=name, _real=real, **kwargs):
            calls.append(_name)
            await _real(*args, **kwargs)

        monkeypatch.setattr(erasure, name, spy)

    async with sm() as session, session.begin():
        await delete(session, user_id=USER, project=B)
        # The commit clears the saved recall blocks of these users.
        assert clear_on_commit(session) == {USER}

    assert calls == ["lock_for_erase", "claim_loose_turns"]
