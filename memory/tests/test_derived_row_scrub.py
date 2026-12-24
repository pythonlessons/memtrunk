"""No writer of a derived row stores, embeds or prompts a secret that the storage scrub knows.

Each test runs the real entry point of one writer over a fake transport, so the real prompt builder
and the real reply parser run. Then it reads every column of every memory table, each text that the
embedder got and each prompt that a model got. This module covers consolidation, ingest, the reply
parser and the extractive summarizer. ``test_derived_stage_scrub.py`` covers the report stages and
the duplicate sweep.
"""

# A test names an imported fixture as its argument.
# ruff: noqa: F811

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import delete

from memtrunk_memory import api
from memtrunk_memory.ingestion import agent_report_facts as report_facts
from memtrunk_memory.ingestion import consolidation, direct_ingest, summarizer
from memtrunk_memory.ingestion.concepts import extract_concepts
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.shared.memory_service_wire import IngestServiceRequest
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.text_scrub import REDACTED
from tests.derived_scrub_support import (
    AKIA,
    ALL_FORMS,
    ASIA,
    FULL_DIGEST,
    JWT,
    QUOTED,
    SENTENCES,
    SHORT,
    UNQUOTED,
    ParsedModel,
    ReplyModel,
    _assert_no_column_leaks,
    _by_role,
    _clean_turn,
    _digest,
    _drop,
    _graph,
    _leaked,
    _seed_old_fact,
    _xml,
    adjudicated,  # noqa: F401
    embedded,  # noqa: F401
    sm,  # noqa: F401
)
from tests.erase_race_support import (
    PROJECT,
    TS,
    USER,
    add_row,
    allow_deep,
    install,
)


@pytest.mark.parametrize("path", ["reply-parser", "parsed-digest"])
async def test_the_digest_facts_procedures_graph_and_concepts_hold_no_secret(
    sm, monkeypatch, embedded, adjudicated, path: str
) -> None:
    await allow_deep(sm)
    await _clean_turn(sm)
    model = ReplyModel(_xml(FULL_DIGEST)) if path == "reply-parser" else ParsedModel(FULL_DIGEST)
    install(monkeypatch, model, "digest")

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    await _assert_no_column_leaks(sm)
    assert _leaked([*embedded, *model.prompts, *adjudicated]) == []
    rows = await _by_role(sm)
    for role in ("summary", "fact", "procedure"):
        assert any(REDACTED in text for text in rows[role]), role
    names, relations = await _graph(sm)
    assert names == {"billing service", "gateway", f"jwt {REDACTED}"}
    assert relations == {
        ("billing service", "gateway", "related_to"),
        ("billing service", f"jwt {REDACTED}", "holds"),
    }


async def test_the_roll_up_and_the_stored_rows_of_its_prompts_hold_no_secret(
    sm, monkeypatch, embedded, adjudicated
) -> None:
    await allow_deep(sm)
    claim = "The staging deploy of the billing service signs each request with the vault key."
    old = [
        await add_row(sm, content=f"An earlier part set up the service. {ALL_FORMS}"),
        *await _seed_old_fact(sm, claim, f"{claim} {ALL_FORMS}"),
    ]
    await _clean_turn(sm)
    model = ParsedModel(_digest(facts=[claim.replace("vault", "stored")]), f"Rolled. {ALL_FORMS}")
    install(monkeypatch, model, "digest", "synthesis")
    model.digest_session = AsyncMock(wraps=model.digest_session)
    synthesis = AsyncMock(wraps=model.summarize_session)
    model.summarize_session = synthesis

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    known = model.digest_session.await_args.kwargs["known_facts"]
    assert known and _leaked(known) == []
    assert _leaked([turn["content"] for turn in synthesis.await_args.args[0]]) == []
    assert adjudicated and _leaked(adjudicated) == []
    assert _leaked(embedded) == []
    assert any(t.startswith("Rolled. ") for t in (await _by_role(sm))["summary"])
    await _drop(sm, *old)
    await _assert_no_column_leaks(sm)


@pytest.mark.parametrize(
    ("stage", "role", "task"),
    [
        (consolidation.consolidate_episodic_to_semantic, "fact", "facts"),
        (consolidation.consolidate_to_procedural, "procedure", "procedures"),
    ],
    ids=["semantic", "procedural"],
)
async def test_a_legacy_stage_holds_no_secret(
    sm, monkeypatch, embedded, stage: Any, role: str, task: str
) -> None:
    await allow_deep(sm)
    old = await add_row(sm, content=f"The user deployed the billing service. {ALL_FORMS}")
    digests = await session_memory.get_unconsumed_digests(sm, limit=5)
    model = ReplyModel(lines=SENTENCES)
    install(monkeypatch, model, task)

    assert await stage(sm, digests)

    assert model.prompts and _leaked([*model.prompts, *embedded]) == []
    assert all(REDACTED in text for text in (await _by_role(sm))[role])
    await _drop(sm, old)
    await _assert_no_column_leaks(sm)


@pytest.mark.parametrize(
    ("stage", "role", "task"),
    [
        (consolidation.consolidate_episodic_to_semantic, "fact", "facts"),
        (consolidation.consolidate_to_procedural, "procedure", "procedures"),
    ],
    ids=["semantic", "procedural"],
)
async def test_a_key_block_over_several_lines_of_a_mined_reply_is_hidden(
    sm, monkeypatch, embedded, stage: Any, role: str, task: str
) -> None:
    await allow_deep(sm)
    await add_row(sm, content="The user deployed the billing service.")
    digests = await session_memory.get_unconsumed_digests(sm, limit=5)
    body = [JWT.split(".")[1] + UNQUOTED[0], JWT.split(".")[2] + UNQUOTED[1]]
    block = ["-----BEGIN PRIVATE " + "KEY-----", *body, "-----END PRIVATE " + "KEY-----"]
    kept = "Restart the billing service after you replace its signing key."
    model = ReplyModel(lines=[*block, kept])
    install(monkeypatch, model, task)

    assert await stage(sm, digests) == 1

    assert (await _by_role(sm))[role] == [kept]
    assert _leaked(embedded) == []
    await _assert_no_column_leaks(sm)


async def test_a_claim_or_a_name_that_is_only_a_secret_is_dropped(sm, monkeypatch) -> None:
    await api.set_memory_settings({"memoryFactQualityGateEnabled": False})
    await allow_deep(sm)
    await _clean_turn(sm)
    model = ParsedModel(
        _digest(
            facts=[AKIA],
            decisions=[f"({ASIA})."],
            procedures=[f" {JWT} "],
            entities=[(AKIA, "tool"), (f'"{ASIA}"', "tool")],
        )
    )
    install(monkeypatch, model, "digest")

    assert await consolidation.consolidate_working_to_episodic(sm) == 1
    for stage, task in (
        (consolidation.consolidate_episodic_to_semantic, "facts"),
        (consolidation.consolidate_to_procedural, "procedures"),
    ):
        digest_id = await add_row(sm, content="The user deployed the billing service.")
        install(monkeypatch, ReplyModel(lines=[AKIA, f"{JWT}."]), task)
        rows = await session_memory.get_unconsumed_digests(sm, limit=5)
        assert digest_id in [row["id"] for row in rows]
        assert await stage(sm, rows) == 0

    assert set(await _by_role(sm)) == {"user", "summary"}
    assert await _graph(sm) == (set(), set())


async def test_the_shared_ingest_path_holds_no_secret(sm, embedded) -> None:
    await api.set_memory_settings({"memoryFactQualityGateEnabled": False})

    await consolidation.ingest_facts(
        sm,
        user_id=USER,
        facts=[{"text": text, "type": "fact"} for text in (*SENTENCES, AKIA)],
        source_ids=[99],
        event_ts=TS,
        project=PROJECT,
    )

    stored = (await _by_role(sm))["fact"]
    assert stored and all(REDACTED in text and text != REDACTED for text in stored)
    assert _leaked(embedded) == []
    await _assert_no_column_leaks(sm)


async def test_the_quality_gate_reads_the_scrubbed_claim(sm, monkeypatch) -> None:
    # The raw claim ends in a colon, which the gate reads as a cut claim. The scrub takes the
    # colon with the value, so the claim passes only when the scrub runs first.
    claim = f"The mail relay of the build host reads token={SHORT}:"
    scrubbed = f"The mail relay of the build host reads token={REDACTED}"
    how_to = f"Restart the search cluster after you export token={SHORT}:"
    await allow_deep(sm)
    await _clean_turn(sm)
    install(monkeypatch, ParsedModel(_digest(facts=[claim], procedures=[how_to])), "digest")
    await consolidation.consolidate_working_to_episodic(sm)
    rows = await _by_role(sm)
    assert rows["fact"] == [scrubbed]
    assert rows["procedure"] == [f"Restart the search cluster after you export token={REDACTED}"]
    assert report_facts.digest_claims(_digest(facts=[claim], procedures=[claim]))[1] == [scrubbed]
    assert report_facts.digest_claims(_digest(facts=[claim]))[0][0]["text"] == scrubbed
    for stage, task, role in (
        (consolidation.consolidate_episodic_to_semantic, "facts", "fact"),
        (consolidation.consolidate_to_procedural, "procedures", "procedure"),
    ):
        async with sm() as session, session.begin():
            await session.execute(delete(SessionMemory).where(SessionMemory.role == role))
        await add_row(sm, content="The user deployed the billing service.")
        install(monkeypatch, ReplyModel(lines=[claim]), task)
        rows = await session_memory.get_unconsumed_digests(sm, limit=5)
        assert await stage(sm, rows) >= 1
        assert (await _by_role(sm))[role] == [scrubbed]


async def test_a_digest_that_is_only_a_secret_is_not_stored(sm, monkeypatch, embedded) -> None:
    await allow_deep(sm)
    await _clean_turn(sm)
    install(monkeypatch, ParsedModel(_digest(title="", summary=f"{AKIA} {ASIA}")), "digest")

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    assert set(await _by_role(sm)) == {"user"}
    assert embedded == []


@pytest.mark.parametrize(
    ("title", "summary"),
    [
        ("The service reads DB_PASSWORD", "!".join(UNQUOTED) + " from the vault at its start."),
        ("Key block -----BEGIN PRIVATE " + "KEY-----", f"{JWT.split('.')[1]} and more text."),
    ],
    ids=["key-and-value", "pem"],
)
async def test_a_secret_that_sits_across_the_title_and_the_summary_is_hidden(
    sm, monkeypatch, embedded, title: str, summary: str
) -> None:
    await allow_deep(sm)
    await _clean_turn(sm)
    model = ReplyModel(_xml(_digest(title=title, summary=summary)))
    install(monkeypatch, model, "digest")

    await consolidation.consolidate_working_to_episodic(sm)

    (stored,) = (await _by_role(sm))["summary"]
    assert REDACTED in stored
    assert _leaked([stored, *embedded]) == []


@pytest.mark.parametrize(
    ("template", "limit"),
    [
        ("<title>{}</title>", 200),
        ("<summary>{}</summary>", summarizer._MAX_SUMMARY_CHARS),
        ("<decision>{}</decision>", 2 * summarizer._MAX_FACT_CHARS),
        ('<fact type="setup">{}</fact>', 2 * summarizer._MAX_FACT_CHARS),
        ("<procedure>{}</procedure>", 2 * summarizer._MAX_PROCEDURE_CHARS),
        ('<entity name="{}"/>', 200),
        ('<relation source="{}" target="b"/>', 200),
        ('<relation source="a" target="{}"/>', 200),
        ('<relation source="a" target="b" type="{}"/>', 40),
    ],
    ids=[
        "title",
        "summary",
        "decision",
        "fact",
        "procedure",
        "entity",
        "source",
        "target",
        "type",
    ],
)
def test_the_parser_scrubs_before_it_cuts_a_text(template: str, limit: int) -> None:
    # The cut falls inside the key id, where no pattern can find the part that stays.
    text = "x" * (limit - 10) + " " + AKIA

    parsed = summarizer.parse_digest_xml(f"<digest>{template.format(text)}</digest>")

    assert AKIA[:8].lower() not in str(parsed).lower()


async def test_the_extractive_summary_scrubs_before_it_picks_its_sentences() -> None:
    # The sentence with the key name is over the budget, so only the line with the value stays.
    filler = "filler " * (summarizer.effective_summary_max_chars() // 6)
    content = f"{filler}client_secret:\n'{'!'.join(QUOTED)}' for the relay."

    summary = await summarizer.ExtractiveSummarizer().summarize_session([{"content": content}])

    assert "for the relay." in summary
    assert _leaked([summary]) == []


def test_the_merge_of_chunk_digests_scrubs_before_it_cuts_the_summary() -> None:
    first = "x" * (summarizer._MAX_SUMMARY_CHARS - 12)

    merged = summarizer._merge_digests([_digest(summary=first), _digest(summary=AKIA)])

    assert AKIA[:8] not in merged["summary"]


async def test_the_reply_of_a_synthesis_is_cut_after_the_scrub(monkeypatch) -> None:
    budget = summarizer.effective_summary_max_chars()
    model = summarizer.ApiSummarizer()
    digest = _digest(title="", summary="x" * (budget - 10) + " " + AKIA)
    monkeypatch.setattr(model, "digest_session", AsyncMock(return_value=digest))

    assert AKIA[:8] not in await model.summarize_session([])


async def test_the_extractive_digest_holds_no_secret(sm, monkeypatch, embedded) -> None:
    await allow_deep(sm)
    # The sentence split cuts at each new line, so the key and its value part here.
    split = "We decided to keep client_secret:\n" + repr("!".join(QUOTED)) + " for the relay."
    old = [
        await _clean_turn(sm, f"We decided to use this today. {sentence}") for sentence in SENTENCES
    ]
    old.append(await _clean_turn(sm, split))
    install(monkeypatch, summarizer.ExtractiveSummarizer(), "digest")

    assert await consolidation.consolidate_working_to_episodic(sm) == 1

    assert len((await _by_role(sm))["summary"]) == 1
    assert _leaked(embedded) == []
    await _drop(sm, *old)
    await _assert_no_column_leaks(sm)
    names, _relations = await _graph(sm)
    assert names and REDACTED not in names


NORMAL = (
    "The service runs with MODE=fast, version 2.14.3-rc.1 and max_tokens=2048, and it reads "
    "PRIVATE_KEY=~/.ssh/id_ed25519 from the build host."
)


async def test_normal_text_is_stored_as_written(sm, monkeypatch) -> None:
    await allow_deep(sm)
    await _clean_turn(sm)
    model = ReplyModel(_xml(_digest(summary=NORMAL, facts=[NORMAL], procedures=[NORMAL])))
    install(monkeypatch, model, "digest")

    await consolidation.consolidate_working_to_episodic(sm)

    rows = await _by_role(sm)
    assert rows["summary"] == [f"Deploy notes: {NORMAL}"]
    assert NORMAL in [*rows.get("fact", []), *rows.get("procedure", [])]


async def test_a_redaction_mark_gives_no_concept_and_no_entity_of_its_own(sm) -> None:
    turn = {"role": "user", "content": f'The relay reads client_secret="{"!".join(QUOTED)}".'}
    request = IngestServiceRequest(user_id=USER, project=PROJECT, turns=[turn], remember=True)

    await direct_ingest.remember_durable_memory(request)

    names, _relations = await _graph(sm)
    assert REDACTED not in names
    assert extract_concepts(f"{REDACTED} relay {REDACTED}") == ["relay"]
