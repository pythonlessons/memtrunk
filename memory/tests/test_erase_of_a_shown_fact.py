"""An erase of a fact that a prompt showed, during the model call, leaves no erased text.

The digest, the report facts and the turn facts show stored facts of their own session in their
prompts. A delete can take such a fact and leave every source of the writer, so the check of the
own sources does not see it. The model is fake, but the prompt and the reply parser are real. The
PostgreSQL case is in test_memory_retention_pg.py.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import delete, select, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import agent_report_facts as facts_stage
from memtrunk_memory.ingestion import consolidation, early_digest
from memtrunk_memory.ingestion import subagent_turn_facts as turns_stage
from memtrunk_memory.ingestion.consolidation_throttle import RateLimiter
from memtrunk_memory.repositories import erase_guard, session_memory
from memtrunk_memory.shared.models import ConsolidationJob, DigestSpendDaily, SessionMemory
from tests.erase_race_support import (
    AGENT,
    CONSENT,
    ERASED,
    ERASED_TEXT,
    FACT,
    KEPT,
    KEPT_TEXT,
    OTHER_PROJECT,
    PROJECT,
    REPEATED_FACT,
    REPEATED_SUMMARY,
    TS,
    USER,
    Model,
    PromptModel,
    Sessionmaker,
    add_row,
    allow_deep,
    count,
    drop_fact,
    during,
    erase,
    install,
    leaks,
    seed_fact,
    seed_turns,
    stored,
)
from tests.restated_support import fact
from tests.sqlite_old_file_support import keep_reusing_ids
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)

WRITERS = ("digest", "report", "turns")
UNSHOWN = "s-unshown"
KEPT_REPORT = "The subagent checked the staging cluster of the billing service in Frankfurt."
FACT_DIGEST = "A digest of one session."  # the source that seed_fact stores
DERIVED_ROLES = ("summary", "fact", "procedure")


async def _always() -> bool:
    return True


class Writer:
    """One of the three writers over the sources of the kept session. ``run`` returns True when
    the writer stored its derived rows."""

    def __init__(
        self, sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch, name: str, *, mode: str = "on"
    ) -> None:
        self.mode = mode
        self.sm = sm
        self.monkeypatch = monkeypatch
        self.name = name
        self.job: Any = None

    async def seed(self) -> Writer:
        if self.name == "digest":
            await seed_turns(self.sm, session_id=KEPT, text=KEPT_TEXT)
            await allow_deep(self.sm)
            return self
        turn_ids = (
            await seed_turns(self.sm, session_id=KEPT, text=KEPT_TEXT, role="assistant")
            if self.name == "turns"
            else []
        )
        report_id = await add_row(
            self.sm,
            sessionId=KEPT,
            role="agent_reported",
            tier="agent_reported",
            content=KEPT_REPORT,
            originClass="agent",
            sessionKind="subagent",
            consolidatedAt=TS,
        )
        common = {
            "user_id": USER,
            "project": PROJECT,
            "session_id": KEPT,
            "report_id": report_id,
            "ts": TS,
            "consent": CONSENT,
            "pricing": {"input": 3.0, "output": 15.0},
            "cap": 100.0,
            "source_origins": frozenset({"agent"}),
        }
        if self.name == "report":
            self._enroll(facts_stage)
            self.monkeypatch.setattr(facts_stage, "agent_report_facts_enabled", lambda: True)
            self.job = facts_stage.ReportFactsJob(
                **common, content=KEPT_REPORT, subject_key="subject"
            )
            return self
        self._enroll(turns_stage)
        for name, value in (
            ("subagent_turn_facts_mode", self.mode),
            ("subagent_turn_facts_user_ids", [USER]),
            ("subagent_turn_facts_on_share_pct", 100),
            ("subagent_turn_facts_spend_share_pct", 20),
        ):
            self.monkeypatch.setattr(turns_stage, name, lambda value=value: value)
        self.job = turns_stage.TurnFactsJob(
            **common, agent_id=AGENT, turn_ids=turn_ids, model="claude-haiku-4-5"
        )
        return self

    def _enroll(self, stage: Any) -> None:
        self.monkeypatch.setattr(
            stage.report_repository, "enrollment", AsyncMock(return_value=CONSENT)
        )

    async def run(self, model: Any) -> bool:
        if self.name == "digest":
            install(self.monkeypatch, model, "digest")
            return await consolidation.consolidate_working_to_episodic(self.sm) == 1
        stage: Callable[..., Awaitable[str]] = (
            facts_stage.extract_report_facts
            if self.name == "report"
            else turns_stage.run_subagent_turn_facts
        )
        status = await stage(
            self.sm, self.job, summarizer=model, eligible=_always, limiter=RateLimiter()
        )
        return status == "written"


async def _derived(sm: Sessionmaker) -> list[tuple[str, str]]:
    """Every digest, fact and procedure row, apart from the digests that only give a source."""
    statement = select(SessionMemory.role, SessionMemory.content).where(
        SessionMemory.role.in_(DERIVED_ROLES), SessionMemory.sessionId.is_distinct_from(ERASED)
    )
    async with sm() as session:
        rows = await session.execute(statement.where(SessionMemory.content.not_in((FACT, FACT_DIGEST, SHORT_FACT, LONG_FACT))))
        return sorted((role, content) for role, content in rows)


def _stored_from_the_repeating_reply(writer: str) -> list[tuple[str, str]]:
    fact = ("fact", REPEATED_FACT)
    return (
        sorted([fact, ("summary", f"Staging: {REPEATED_SUMMARY}")])
        if writer == "digest"
        else [fact]
    )


async def _seed_shown_fact(sm: Sessionmaker, content: str = FACT) -> int:
    """A fact of the session of the writer, so its prompt shows it."""
    # Its source digest is one of the session of the writer. A synthesis would roll it up.
    await api.set_memory_settings({"memorySynthesisEnabled": False})
    return await seed_fact(sm, content, session_id=KEPT)


# "fact" takes the shown fact alone. The other kinds take the sources of the writer too.
ERASE_KINDS = ("fact", "session", "project", "purge")


async def _erase(sm: Sessionmaker, kind: str, fact_id: int) -> None:
    if kind == "fact":
        await drop_fact(sm, fact_id)
    else:
        await erase(sm, kind, session_id=KEPT)


@pytest.mark.parametrize("kind", ERASE_KINDS)
@pytest.mark.parametrize("name", WRITERS)
async def test_an_erase_of_a_shown_fact_leaves_no_erased_text(
    sm, monkeypatch, name: str, kind: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await _seed_shown_fact(sm)
    model = PromptModel(lambda: _erase(sm, kind, fact_id))

    assert not await writer.run(model)

    assert FACT in model.prompts[0]
    assert await leaks(sm) == []
    assert await _derived(sm) == []


@pytest.mark.parametrize("name", WRITERS)
async def test_without_an_erase_the_writer_stores_its_rows(sm, monkeypatch, name: str) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    await _seed_shown_fact(sm)
    # A row of another user with the same text must not join the check, or each run discards.
    other = await add_row(sm, userId="other-user", role="fact", tier="semantic", content=FACT)
    model = PromptModel()

    assert await writer.run(model)

    assert FACT in model.prompts[0]
    async with sm() as session, session.begin():
        await session.execute(delete(SessionMemory).where(SessionMemory.id == other))
    assert await _derived(sm) == _stored_from_the_repeating_reply(name)


@pytest.mark.parametrize("name", WRITERS)
async def test_an_erase_of_a_fact_that_was_not_shown_keeps_the_rows(
    sm, monkeypatch, name: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    await _seed_shown_fact(sm)
    unshown = "The ferry terminal of the harbour office closes at nine."
    await seed_fact(sm, unshown, session_id=UNSHOWN, project=OTHER_PROJECT)
    model = PromptModel(lambda: erase(sm, "session", session_id=UNSHOWN, project=OTHER_PROJECT))

    assert await writer.run(model)

    assert unshown not in model.prompts[0]
    assert await count(sm, SessionMemory, SessionMemory.content == unshown) == 0
    assert await _derived(sm) == _stored_from_the_repeating_reply(name)


async def _fold(session: Any, fact_id: int) -> None:
    await session_memory.reinforce_fact(
        session,
        fact_id=fact_id,
        importance=0.9,
        source_ids=[1, 2],
        touch_iso="2026-01-01T00:00:00.000Z",
        confidence=0.9,
    )


async def _supersede(session: Any, fact_id: int) -> None:
    await session_memory.supersede_memory(
        session, memory_id=fact_id, user_id=USER, new_id=fact_id + 100, tvalid_end=TS
    )


async def _decay(session: Any, fact_id: int) -> None:
    await session_memory.apply_decay(
        session,
        memory_id=fact_id,
        confidence=0.1,
        stamp_iso="2026-01-01T00:00:00.000Z",
        retire=True,
    )


@pytest.mark.parametrize("change", [_fold, _supersede, _decay])
@pytest.mark.parametrize("name", WRITERS)
async def test_a_change_of_a_shown_fact_does_not_discard(
    sm, monkeypatch, name: str, change: Callable[[Any, int], Awaitable[None]]
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await _seed_shown_fact(sm)

    async def apply() -> None:
        async with sm() as session, session.begin():
            await change(session, fact_id)

    assert await writer.run(PromptModel(apply))

    assert await _derived(sm) == _stored_from_the_repeating_reply(name)


@pytest.mark.parametrize("name", WRITERS)
async def test_a_fact_erased_before_the_second_read_is_not_shown(
    sm, monkeypatch, name: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await _seed_shown_fact(sm)
    during(monkeypatch, session_memory, "top_known_facts", lambda: drop_fact(sm, fact_id))
    model = PromptModel()

    assert await writer.run(model)

    assert FACT not in model.prompts[0]
    assert await leaks(sm) == []


@pytest.mark.parametrize("name", WRITERS)
async def test_a_failed_second_read_shows_no_fact(sm, monkeypatch, name: str) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    await _seed_shown_fact(sm)
    broken = AsyncMock(side_effect=RuntimeError("database is gone"))
    monkeypatch.setattr(early_digest, "shown_fact_rows", broken)
    model = PromptModel()

    assert await writer.run(model)

    broken.assert_awaited_once()
    assert FACT not in model.prompts[0]
    assert await _derived(sm)


@pytest.mark.parametrize(
    "setting", [{"memoryKnownFactsMaxChars": 0}, {"memoryKnownFactsEnabled": False}]
)
@pytest.mark.parametrize("name", WRITERS)
async def test_an_empty_block_never_discards(
    sm, monkeypatch, name: str, setting: dict[str, Any]
) -> None:
    await api.set_memory_settings(setting)
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await _seed_shown_fact(sm)
    model = PromptModel(lambda: drop_fact(sm, fact_id))

    assert await writer.run(model)

    assert "known_fact" not in model.prompts[0]
    assert await leaks(sm) == []


@pytest.mark.parametrize("name", WRITERS)
async def test_a_shown_fact_is_found_by_its_stored_text(sm, monkeypatch, name: str) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await _seed_shown_fact(sm)
    async with sm() as session, session.begin():
        statement = update(SessionMemory).where(SessionMemory.id == fact_id)
        await session.execute(statement.values(content=f"  {FACT}\n"))
    model = PromptModel(lambda: drop_fact(sm, fact_id))

    assert not await writer.run(model)

    assert FACT in model.prompts[0]
    assert await leaks(sm) == []


async def test_an_erase_of_a_shown_fact_discards_a_shadow_run(sm, monkeypatch) -> None:
    writer = await Writer(sm, monkeypatch, "turns", mode="shadow").seed()
    fact_id = await _seed_shown_fact(sm)

    assert not await writer.run(PromptModel(lambda: drop_fact(sm, fact_id)))

    assert await leaks(sm) == []
    assert await _derived(sm) == []


async def _seed_subagent_fact(sm: Sessionmaker) -> int:
    fact_id = await _seed_shown_fact(sm)
    async with sm() as session, session.begin():
        statement = update(SessionMemory).where(SessionMemory.id == fact_id)
        await session.execute(statement.values(originClass="agent", sessionKind="subagent"))
    return fact_id


async def _retire(sm: Sessionmaker, fact_id: int) -> None:
    """Retire the fact as the decay does. A subagent fact then has the hidden marker."""
    async with sm() as session, session.begin():
        await _decay(session, fact_id)
    shown = erase_guard.not_subagent_hidden(USER)
    assert await count(sm, SessionMemory, SessionMemory.id == fact_id, shown) == 0


@pytest.mark.parametrize("name", WRITERS)
async def test_a_decayed_subagent_fact_does_not_discard(sm, monkeypatch, name: str) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await _seed_subagent_fact(sm)
    model = PromptModel(lambda: _retire(sm, fact_id))

    assert await writer.run(model)

    assert FACT in model.prompts[0]
    assert await _derived(sm) == _stored_from_the_repeating_reply(name)


@pytest.mark.parametrize("name", WRITERS)
async def test_an_erase_of_a_decayed_subagent_fact_still_discards(
    sm, monkeypatch, name: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await _seed_subagent_fact(sm)

    async def retire_and_erase() -> None:
        await _retire(sm, fact_id)
        async with sm() as session, session.begin():
            await session_memory.delete_subagent_hidden_rows(session, user_id=USER, ids=[fact_id])

    assert not await writer.run(PromptModel(retire_and_erase))

    assert await leaks(sm) == []
    assert await _derived(sm) == []


SHORT_FACT = "The ferry terminal of the harbour office closes at nine."
LONG_FACT = "The night bus of the central station departs from the second platform at eleven."


async def _seed_two_facts_and_room_for_one(sm: Sessionmaker) -> dict[str, int]:
    """Two facts of the session and a budget that renders one of them, whichever is first."""
    fact_ids = {content: await _seed_shown_fact(sm, content) for content in (SHORT_FACT, LONG_FACT)}
    room = len(f"<known_fact>{LONG_FACT}</known_fact>")
    await api.set_memory_settings({"memoryKnownFactsMaxChars": room})
    return fact_ids


@pytest.mark.parametrize("name", WRITERS)
async def test_an_erase_of_a_fact_that_the_budget_cut_keeps_the_rows(
    sm, monkeypatch, name: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_ids = await _seed_two_facts_and_room_for_one(sm)
    model = PromptModel()

    async def erase_the_cut_fact() -> None:
        (cut,) = [content for content in fact_ids if content not in model.prompts[0]]
        await drop_fact(sm, fact_ids[cut])

    model.hook = erase_the_cut_fact

    assert await writer.run(model)

    assert await count(sm, SessionMemory, SessionMemory.content.in_(fact_ids)) == 1


@pytest.mark.parametrize("name", WRITERS)
async def test_a_cut_fact_does_not_take_the_place_of_an_erased_one(
    sm, monkeypatch, name: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    await _seed_two_facts_and_room_for_one(sm)
    real = session_memory.top_known_facts

    async def top(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        rows = await real(*args, **kwargs)
        assert len(rows) == 2
        await drop_fact(sm, rows[0]["id"])
        return rows

    monkeypatch.setattr(session_memory, "top_known_facts", top)
    model = PromptModel()

    assert await writer.run(model)

    assert "known_fact" not in model.prompts[0]


async def test_a_hidden_row_counts_as_a_shown_fact_and_not_as_a_source(sm) -> None:
    row_id = await add_row(
        sm,
        role="fact",
        tier="semantic",
        originClass="agent",
        sessionKind="subagent",
        isLatest=False,
    )
    row = await stored(sm, row_id)
    checked = {name: row[name] for name in ("id", "ts", "role", "content", "project")}

    async with sm() as session, session.begin():
        await erase_guard.require_sources(session, USER, [], shown=[checked])

    async with sm() as session, session.begin():
        with pytest.raises(erase_guard.SourceErasedError):
            await erase_guard.require_sources(session, USER, [checked])


GOOD_AND_STALE = {
    "two-sources": (("good", "stale"), ()),
    "two-shown": ((), ("good", "stale")),
    "stale-source": (("stale",), ("good",)),
    "stale-shown": (("good",), ("stale",)),
}


@pytest.mark.parametrize("case", GOOD_AND_STALE)
async def test_an_id_that_two_rows_name_needs_both_rows(sm, case: str) -> None:
    row_id = await add_row(sm)
    rows = {
        "good": {"id": row_id, "content": ERASED_TEXT},
        "stale": {"id": row_id, "content": "An earlier text of this id."},
    }
    sources, shown = ([rows[name] for name in names] for names in GOOD_AND_STALE[case])

    async with sm() as session, session.begin():
        with pytest.raises(erase_guard.SourceErasedError):
            await erase_guard.require_sources(session, USER, sources, shown=shown)


async def _job(sm: Sessionmaker) -> ConsolidationJob:
    async with sm() as session:
        return (await session.scalars(select(ConsolidationJob))).one()


async def _spend(sm: Sessionmaker) -> float:
    async with sm() as session:
        return sum(await session.scalars(select(DigestSpendDaily.costUsd)))


async def test_a_discarded_digest_runs_one_more_time_without_the_fact(sm, monkeypatch) -> None:
    writer = await Writer(sm, monkeypatch, "digest").seed()
    fact_id = await _seed_shown_fact(sm)
    kept_fact = "The release train of the billing service leaves on Monday."
    await _seed_shown_fact(sm, kept_fact)
    model = PromptModel(lambda: drop_fact(sm, fact_id))

    assert not await writer.run(model)

    job = await _job(sm)
    assert (job.status, job.attempts, job.deferrals, job.claimedBy) == ("pending", 0, 0, None)
    assert (job.lastDeferReason, job.nextAttemptAt) == (None, None)
    first = await _spend(sm)
    assert first > 0

    assert await writer.run(model)

    assert len(model.prompts) == 2
    assert FACT in model.prompts[0] and kept_fact in model.prompts[0]
    assert FACT not in model.prompts[1] and kept_fact in model.prompts[1]
    assert (await _job(sm)).status == "done"
    assert await _spend(sm) == pytest.approx(2 * first)
    assert await leaks(sm) == []

    assert not await writer.run(model)

    assert len(model.prompts) == 2
    assert await _spend(sm) == pytest.approx(2 * first)


@pytest.mark.parametrize("name", ["report", "turns"])
async def test_a_discarded_run_keeps_its_reservation_and_makes_no_second_call(
    sm, monkeypatch, name: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await _seed_shown_fact(sm)
    model = PromptModel(lambda: drop_fact(sm, fact_id))

    assert not await writer.run(model)

    reserved = await _spend(sm)
    assert reserved > 0

    assert not await writer.run(model)

    assert len(model.prompts) == 1
    assert await _spend(sm) == reserved


@pytest.fixture
def old_large_file(monkeypatch: pytest.MonkeyPatch) -> None:
    keep_reusing_ids(monkeypatch)


async def test_a_new_row_with_the_id_and_text_of_a_shown_fact_does_not_pass(
    old_large_file, sm, monkeypatch
) -> None:
    """SQLite gives the freed id to the fact that the same digest inserts. That row then equals
    the erased one in every column that a source turn is compared by."""
    writer = await Writer(sm, monkeypatch, "digest").seed()
    fact_id = await _seed_shown_fact(sm)

    assert not await writer.run(Model(lambda: drop_fact(sm, fact_id)))

    assert await leaks(sm) == []
    assert await _derived(sm) == []


async def test_a_new_row_with_the_id_of_the_erased_report_does_not_pass(sm, monkeypatch) -> None:
    """A shown fact that takes the freed id of the report is a row of the check too. Its row
    must not answer for the report."""
    await seed_fact(sm)  # a row of another session, so the freed id is the one of the report
    writer = await Writer(sm, monkeypatch, "report").seed()
    await fact(sm, "The harbour office has two doors.", sessionId=KEPT)
    later = "The harbour office opens at seven."

    async def replace_the_report() -> None:
        await erase(sm, "session", session_id=KEPT)
        await fact(sm, later, id=writer.job.report_id, sessionId=KEPT)

    during(monkeypatch, session_memory, "top_known_facts", replace_the_report, before=True)
    model = PromptModel()

    assert not await writer.run(model)

    assert later in model.prompts[0]
    async with sm() as session:
        statement = select(SessionMemory.id).where(SessionMemory.content == later)
        assert list(await session.scalars(statement)) == [writer.job.report_id]
    assert await count(sm, SessionMemory, SessionMemory.content == REPEATED_FACT) == 0
