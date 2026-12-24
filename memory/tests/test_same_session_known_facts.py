"""The digest, report-facts and turn-facts prompts show stored facts of their own session only.

A session is the unit (userId, project, sessionId). The model is fake, but the prompt and the
reply parser are real. The PostgreSQL case is in test_nearest_semantic_facts_pg.py.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import re
from typing import Any

import pytest
from sqlalchemy import select, update

from memtrunk_memory import api
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.repositories import restatement, session_memory
from memtrunk_memory.shared.models import SessionMemory
from tests.dedup_sweep_support import script, verdict_per_pair
from tests.erase_race_support import (
    FACT,
    KEPT,
    OTHER_PROJECT,
    PROJECT,
    USER,
    Model,
    PromptModel,
    Sessionmaker,
    during,
    erase,
    install,
    leaks,
    seed_fact,
)
from tests.restated_support import OTHER_USER, digest, fact
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)
from tests.test_erase_of_a_shown_fact import UNSHOWN, WRITERS, Writer

LOOKUP = "consolidation:known_facts"
OWN_DIGESTED = "The billing service keeps its invoices in the north vault."
OWN_STORED = "The billing service signs each invoice with the harbour key."
OWN_PROCEDURE = "Restart the billing worker after you rotate the harbour key."


def _shown(model: PromptModel) -> set[str]:
    return set(re.findall(r"<known_fact>(.*?)</known_fact>", model.prompts[0], re.DOTALL))


async def _seed_facts_of_the_session_and_of_others(sm: Sessionmaker) -> None:
    own = await digest(sm, KEPT, "kept")
    other = await digest(sm, UNSHOWN, "unshown")
    elsewhere = await digest(sm, KEPT, "kept elsewhere", project=OTHER_PROJECT)
    no_session = await digest(sm, None, "no session")
    stranger = await digest(sm, KEPT, "stranger", user=OTHER_USER)
    missing = 999_999

    await fact(sm, OWN_DIGESTED, sourceIds=[own])
    await fact(sm, OWN_STORED, sessionId=KEPT)
    await fact(sm, OWN_PROCEDURE, sourceIds=[own], tier="procedural", role="procedure")

    other_id = await fact(sm, "A fact of another session.", sourceIds=[other])
    rows: dict[str, dict[str, Any]] = {
        "same session id in another project": {"sourceIds": [elsewhere], "project": OTHER_PROJECT},
        "no source, another project": {"sessionId": KEPT, "project": OTHER_PROJECT},
        "source in another project": {"sourceIds": [elsewhere]},
        "stored in another project": {"sourceIds": [own], "project": OTHER_PROJECT},
        "sources of two sessions": {"sourceIds": [own, other]},
        "a missing source": {"sourceIds": [own, missing]},
        "only a missing source": {"sessionId": KEPT, "sourceIds": [missing]},
        "a source with no session": {"sourceIds": [own, no_session]},
        "a source of another session": {"sessionId": KEPT, "sourceIds": [other]},
        "a source of another user": {"sourceIds": [stranger]},
        "another user": {"sessionId": KEPT, "userId": OTHER_USER},
        "a restatement": {
            "sourceIds": [own],
            "tier": "restated",
            "isLatest": False,
            "supersededBy": other_id,
        },
        "a closed fact": {"sourceIds": [own], "isLatest": False},
        "a hidden row": {
            "sourceIds": [own],
            "isLatest": False,
            "originClass": "agent",
            "sessionKind": "subagent",
        },
        "a digest": {"sessionId": KEPT, "tier": "episodic", "role": "summary"},
        "an old vector": {"sessionId": KEPT, "embeddingModel": "an-old-model"},
    }
    for name, fields in rows.items():
        await fact(sm, f"Not for this prompt: {name}.", **fields)


@pytest.mark.parametrize("name", WRITERS)
async def test_the_prompt_shows_the_facts_of_its_session_only(sm, monkeypatch, name: str) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    await _seed_facts_of_the_session_and_of_others(sm)
    model = PromptModel()

    assert await writer.run(model)

    assert _shown(model) == {OWN_DIGESTED, OWN_STORED, OWN_PROCEDURE}


async def test_a_session_holds_its_own_latest_facts_only(sm) -> None:
    """The ranking repeats the owner and latest filters, so only this list shows them here."""
    await _seed_facts_of_the_session_and_of_others(sm)

    async with sm() as session:
        ids = await restatement.facts_of_session(session, USER, PROJECT, KEPT)
        statement = select(SessionMemory.content).where(SessionMemory.id.in_(ids))
        found = set(await session.scalars(statement))

    # The model of the vector does not change the session of a fact.
    old_vector = "Not for this prompt: an old vector."
    assert found == {OWN_DIGESTED, OWN_STORED, OWN_PROCEDURE, old_vector}


MALFORMED = {
    "text-of-the-id": lambda own: [str(own)],
    "null": lambda own: [None],
    "float-of-the-id": lambda own: [float(own)],
    "fraction": lambda own: [own + 0.5],
    "negative": lambda own: [-own],
    "above-32-bits": lambda own: [2**31],
    "above-64-bits": lambda own: [10**30],
    "boolean": lambda own: [True],
    "nested-list": lambda own: [[own]],
    "object-in-the-list": lambda own: [{"id": own}],
    "a-good-and-a-bad-one": lambda own: [own, "x"],
    "no-list": lambda own: own,
    "text": lambda own: "text",
    "object": lambda own: {"id": own},
}


@pytest.mark.parametrize("case", MALFORMED)
async def test_a_malformed_source_is_an_unknown_source(sm, case: str) -> None:
    # The first row of the file has the id 1, which True equals.
    own = await digest(sm, KEPT, "kept")
    good = await fact(sm, OWN_DIGESTED, sourceIds=[own])
    # One fact of the session and one with no session, which the query finds by its sources.
    await fact(sm, OWN_STORED, sessionId=KEPT, sourceIds=MALFORMED[case](own))
    await fact(sm, OWN_PROCEDURE, sourceIds=MALFORMED[case](own))

    async with sm() as session:
        assert await restatement.facts_of_session(session, USER, PROJECT, KEPT) == [good]


@pytest.mark.parametrize("name", WRITERS)
async def test_an_erase_of_the_same_text_in_another_session_keeps_the_rows(
    sm, monkeypatch, name: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    await fact(sm, OWN_STORED, sessionId=KEPT)
    await fact(sm, OWN_STORED, sessionId=UNSHOWN)
    model = PromptModel(lambda: erase(sm, "session", session_id=UNSHOWN))

    assert await writer.run(model)

    assert _shown(model) == {OWN_STORED}


@pytest.mark.parametrize("name", WRITERS)
async def test_a_new_row_with_the_id_of_a_ranked_fact_shows_nothing(
    sm, monkeypatch, name: str
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    fact_id = await fact(sm, OWN_STORED, sessionId=KEPT)

    async def take_the_id() -> None:
        """As SQLite does after a delete: another row of another session has the id now."""
        statement = update(SessionMemory).where(SessionMemory.id == fact_id)
        async with sm() as session, session.begin():
            await session.execute(statement.values(content="A newer row.", sessionId=UNSHOWN))

    during(monkeypatch, session_memory, "top_known_facts", take_the_id)
    model = PromptModel()

    assert await writer.run(model)

    assert "known_fact" not in model.prompts[0]


async def _known(
    sm: Sessionmaker,
    query: str = "billing",
    *,
    session_id: str | None = KEPT,
    project: str | None = PROJECT,
) -> list[str]:
    texts, shown = await consolidation._known_facts_for_digest(
        sm, user_id=USER, turns=[{"content": query}], project=project, session_id=session_id
    )
    assert len(shown) == len(texts)
    return texts


async def test_a_session_with_no_project_shows_its_facts_with_no_project(sm) -> None:
    own = await digest(sm, KEPT, "kept", project=None)
    other = await digest(sm, KEPT, "kept in a project")
    await fact(sm, OWN_DIGESTED, sourceIds=[own], project=None)
    await fact(sm, "A fact of the project.", sourceIds=[other])

    assert await _known(sm, project=None) == [OWN_DIGESTED]


async def test_a_caller_with_no_session_gets_no_block(sm) -> None:
    await fact(sm, OWN_STORED)

    assert await _known(sm, session_id=None) == []


async def test_closer_facts_of_other_sessions_take_no_place(sm) -> None:
    await api.set_memory_settings({"memoryKnownFactsK": 3})
    query = "alpha bravo charlie delta echo"
    other = await digest(sm, UNSHOWN, "unshown")
    for _ in range(12):
        await fact(sm, query, sourceIds=[other])
    own = await digest(sm, KEPT, "kept")
    closest_first = [f"{query} foxtrot", "alpha bravo charlie", "alpha bravo", "alpha", "golf"]
    for content in reversed(closest_first):
        await fact(sm, content, sourceIds=[own])

    assert await _known(sm, query) == closest_first[:3]


async def test_one_digest_ranks_the_newest_facts_of_its_session(sm, monkeypatch) -> None:
    monkeypatch.setattr(restatement, "_SESSION_FACTS", 2)
    for content in ("alpha oldest", "bravo middle", "charlie newest"):
        await fact(sm, content, sessionId=KEPT)

    assert sorted(await _known(sm, "alpha oldest")) == ["bravo middle", "charlie newest"]


@pytest.mark.parametrize("own", [False, True], ids=["first-digest", "with-a-fact"])
@pytest.mark.parametrize("name", WRITERS)
async def test_a_session_with_no_fact_makes_no_lookup_embedding(
    sm, monkeypatch, name: str, own: bool
) -> None:
    writer = await Writer(sm, monkeypatch, name).seed()
    await seed_fact(sm)
    if own:
        await fact(sm, OWN_STORED, sessionId=KEPT)
    real = consolidation.embed_documents_off_loop
    prefixes: list[str] = []

    async def embed(embedder: Any, texts: list[str], *, log_prefix: str) -> Any:
        prefixes.append(log_prefix)
        return await real(embedder, texts, log_prefix=log_prefix)

    monkeypatch.setattr(consolidation, "embed_documents_off_loop", embed)

    assert await writer.run(PromptModel())

    assert prefixes.count(LOOKUP) == int(own)


@pytest.mark.parametrize("name", WRITERS)
async def test_an_erase_of_the_first_session_leaves_no_text_of_it(
    sm, monkeypatch, name: str
) -> None:
    await seed_fact(sm)
    writer = await Writer(sm, monkeypatch, name).seed()
    model = PromptModel()
    assert await writer.run(model)

    await erase(sm, "session")

    assert await leaks(sm) == []
    assert FACT not in model.prompts[0]


PORT_4000 = "The deploy port of the billing service is 4000"
PORT_5000 = "The deploy port of the billing service is now 5000"


class _Corrects(Model):
    """The digest of the second session states the new port. It keeps the known facts."""

    known: list[str] | None = None

    async def digest_session(self, turns: Any, *, known_facts: Any = None, progress: Any = None):
        self.known = known_facts
        return {"title": "t", "summary": "s", "facts": [{"text": PORT_5000, "type": "fact"}]}


@pytest.mark.parametrize(
    ("check", "latest"),
    [(True, [PORT_5000]), (False, [PORT_4000, PORT_5000])],
    ids=["duplicate-check-on", "duplicate-check-off"],
)
async def test_a_correction_across_sessions_depends_on_the_duplicate_check(
    sm, monkeypatch, check: bool, latest: list[str]
) -> None:
    await api.set_memory_settings({"memoryDedupAdjudicatorEnabled": check})
    script(monkeypatch, verdict_per_pair("CORRECTION"))
    await seed_fact(sm, PORT_4000)
    writer = await Writer(sm, monkeypatch, "digest").seed()
    model = _Corrects()
    install(monkeypatch, model, "digest")

    assert await writer.run(model)

    assert model.known == []
    statement = select(SessionMemory.content).where(
        SessionMemory.tier == "semantic", SessionMemory.isLatest.is_(True)
    )
    async with sm() as session:
        assert sorted(await session.scalars(statement)) == latest
