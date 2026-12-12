"""Targeted read of the latest semantic rows for the exact-text dedup check of ``ingest_facts``.

``get_semantic_facts`` takes ``texts`` and returns only the committed latest semantic rows that a
claim of the batch can restate. Each test compares the narrowed read with the full read filtered
in Python, so a dedup decision cannot change. The live-PostgreSQL proof of the same equivalence,
for the real ``lower`` of the server, is in
test_migration_c9e4a7b2d158_latest_semantic_text_md5_index_pg.py.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.dialects import postgresql

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.ingestion import consolidation
from memtrunk_memory.ingestion.summarizer import reset_summarizer_for_testing
from memtrunk_memory.repositories import session_memory
from memtrunk_memory.repositories.session_memory import (
    _POSTGRES_LOWER_DIVERGENCES,
    _casefold_special_chars,
    _python_whitespace,
    _text_candidate_filter,
    _text_key,
    get_semantic_facts,
    insert_memories,
    supersede_memory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

_TS = "2026-07-11T00:00:00.000Z"
_MODEL = "fake"
_counter = itertools.count(1)

_NBSP = " "
_IDEOGRAPHIC = "　"


@pytest.fixture(autouse=True)
def _fake_providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_SUMMARIZER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    reset_summarizer_for_testing()
    yield
    reset_settings_caches()
    reset_models_for_testing()
    reset_summarizer_for_testing()


@pytest.fixture
def statements(db_engine) -> list[str]:
    seen: list[str] = []

    @event.listens_for(db_engine.sync_engine, "before_cursor_execute")
    def _capture(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        seen.append(statement)

    yield seen
    event.remove(db_engine.sync_engine, "before_cursor_execute", _capture)


def _row(content: str, **overrides: Any) -> dict[str, Any]:
    return {
        "sessionContentId": next(_counter),
        "userId": "u1",
        "sessionId": None,
        "ts": _TS,
        "role": "fact",
        "content": content,
        "embedding": None,
        "importance": 0.5,
        "concepts": None,
        "enrichedAt": _TS,
        "tier": "semantic",
        "confidence": 0.6,
        "sourceIds": [1],
        **overrides,
    }


_CORPUS = [
    _row("Deploys go out on Tuesday"),
    _row("  DEPLOYS GO OUT ON TUESDAY  "),
    _row(f"\t\n{_NBSP}deploys go out on tuesday{_IDEOGRAPHIC}\n"),
    _row("Deploys go out on Tuesday", userId="u2"),
    _row("Deploys go out on Tuesday", project="proj-a"),
    _row("Deploys go out on Tuesday", project="proj-b"),
    _row("Deploys go out on Tuesday", project=None, knowledgeType="constraint"),
    _row("Deploys go out on Tuesday", project=None),
    _row("Deploys go out on Tuesday", isLatest=False),
    _row("Deploys go out on Tuesday", tier="procedural"),
    _row("Deploys go out on Tuesday", tier="episodic"),
    _row("Rollbacks need a second approver", project="proj-a"),
    _row("Strasse rules apply"),
    _row("Straße rules apply"),
    _row("Another unrelated fact"),
    _row("Šiandien diegiame į produkciją"),
    _row("  ŠIANDIEN DIEGIAME Į PRODUKCIJĄ "),
    _row("Příliš žluťoučký kůň"),
    _row("Příliš žluťoučký kůň", userId="u2"),
]
_SCOPES = [None, "proj-a", ["proj-a", "proj-b"], []]
_ASCII_CLAIMS = ["deploys go out on tuesday", "Rollbacks need a second approver", "no match at all"]
_NON_ASCII_CLAIMS = ["Straße rules apply", "Deploys go out on Tuesday"]
_ACCENTED_CLAIMS = ["šiandien diegiame į produkciją", "PŘÍLIŠ ŽLUŤOUČKÝ KŮŇ", "no match at all"]


@pytest.fixture
async def corpus(db_session):
    await insert_memories(db_session, _CORPUS, current_model=_MODEL)
    await db_session.commit()


async def _full_then_filtered(claims: list[str], **scope: Any) -> list[dict[str, Any]]:
    keys = {_text_key(claim) for claim in claims}
    full = await get_semantic_facts(get_memory_sessionmaker(), user_id="u1", **scope)
    return [row for row in full if _text_key(row["content"]) in keys]


def _by_id(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: row["id"])


@pytest.mark.parametrize("project", _SCOPES, ids=["none", "str", "list", "empty-list"])
@pytest.mark.parametrize(
    "claims",
    [_ASCII_CLAIMS, _NON_ASCII_CLAIMS, _ACCENTED_CLAIMS],
    ids=["ascii", "special-set", "accented"],
)
async def test_the_targeted_read_equals_the_full_read_filtered_by_the_key(corpus, claims, project):
    expected = await _full_then_filtered(claims, project=project)
    targeted = await get_semantic_facts(
        get_memory_sessionmaker(), user_id="u1", project=project, texts=claims
    )

    assert _by_id(targeted) == _by_id(expected)
    assert all(
        set(row) == {"id", "content", "importance", "sourceIds", "confidence"} for row in targeted
    )


async def test_the_targeted_read_matches_mixed_case_and_every_kind_of_padding(corpus):
    rows = await get_semantic_facts(
        get_memory_sessionmaker(),
        user_id="u1",
        project="proj-a",
        texts=["deploys go out on tuesday"],
    )

    assert {row["content"] for row in rows} == {
        "Deploys go out on Tuesday",
        "  DEPLOYS GO OUT ON TUESDAY  ",
        f"\t\n{_NBSP}deploys go out on tuesday{_IDEOGRAPHIC}\n",
    }
    # Three NULL-project rows with the padding variants, the proj-a row and two NULL-project
    # durable rows. Never proj-b, u2, a retired row or another tier.
    assert len(rows) == 6


async def test_an_ascii_claim_set_pre_filters_in_sql_and_a_special_set_claim_reads_in_full(
    corpus, statements
):
    statements.clear()
    await get_semantic_facts(get_memory_sessionmaker(), user_id="u1", texts=_ASCII_CLAIMS)
    assert "lower(" in statements[-1].lower()

    statements.clear()
    rows = await get_semantic_facts(
        get_memory_sessionmaker(), user_id="u1", texts=_NON_ASCII_CLAIMS
    )
    assert "lower(" not in statements[-1].lower()
    assert "Straße rules apply" in {row["content"] for row in rows}


def _rendered(filter_: Any) -> str:
    stmt = sa.select(session_memory.SessionMemory.id).where(filter_)
    return str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))


@pytest.mark.parametrize(
    "claims", [_ACCENTED_CLAIMS, ["Žemaitijos pilys"], ["Příliš žluťoučký kůň"]]
)
def test_an_accented_claim_takes_the_targeted_path_on_postgresql(claims):
    rendered = _rendered(_text_candidate_filter(claims, "postgresql"))

    assert "= ANY (CAST((SELECT array_agg(md5(lower(btrim(claim," in rendered
    assert "unnest(ARRAY[" in rendered


@pytest.mark.parametrize(
    "claims",
    [
        ["Straße rules apply"],
        ["ΟΔΟΣ ς"],
        ["ligature ﬀ"],
        ["Šiandien diegiame", "Strasse is spelled with ß"],
        ["İstanbul"],
        ["i̇stanbul rules", "dotted İ rules"],
        ["Ɤ"],
        ["Ɤ rules apply"],
        ["\U00010d50 rules apply"],
        ["rules \U00010d65"],
    ],
    ids=[
        "sharp-s",
        "final-sigma",
        "ligature",
        "one-special-claim-in-a-batch",
        "capital-i-with-dot",
        "capital-i-with-dot-in-a-batch",
        "newer-letter-a7cb",
        "newer-letter-a7cb-in-text",
        "range-start-10d50",
        "range-end-10d65",
    ],
)
def test_a_claim_with_a_special_set_character_reads_in_full(claims):
    assert _text_candidate_filter(claims, "postgresql") is None
    assert _text_candidate_filter(claims, "sqlite") is None


def test_the_special_set_is_the_casefold_versus_lower_difference_plus_the_postgresql_ones():
    special = _casefold_special_chars()
    casefold_only = {c for c in map(chr, range(0x110000)) if c.casefold() != c.lower()}

    assert len(_POSTGRES_LOWER_DIVERGENCES) == 28
    assert special == casefold_only | _POSTGRES_LOWER_DIVERGENCES
    assert not casefold_only & _POSTGRES_LOWER_DIVERGENCES
    assert {"ß", "ẞ", "ſ", "ﬀ", "ς", "İ", "Ɤ", "Ɤ", "\U00010d50", "\U00010d65"} <= special
    # The Kelvin sign lowercases to "k" and so is not special.
    assert not {"é", "Š", "ą", "ů", "A", "z", "Σ", "Я", "K", "\U00010d66"} & special
    assert all(char.casefold() != char.lower() for char in casefold_only)


def test_a_key_set_above_the_limit_has_no_filter_on_either_dialect(monkeypatch):
    monkeypatch.setattr(session_memory, "_TEXT_PREFILTER_MAX_KEYS", 2)

    assert _text_candidate_filter(["a", "b", "c"], "postgresql") is None
    assert _text_candidate_filter(["a", "b", "c"], "sqlite") is None
    assert _text_candidate_filter(["a", "b"], "postgresql") is not None


def test_a_batch_of_the_largest_allowed_size_still_has_a_filter():
    claims = [f"claim {n}" for n in range(session_memory._TEXT_PREFILTER_MAX_KEYS)]

    assert _text_candidate_filter(claims, "postgresql") is not None
    assert _text_candidate_filter([*claims, "one more claim"], "postgresql") is None


def test_a_claim_set_reaches_postgresql_as_one_array_parameter_whatever_its_size():
    small = _text_candidate_filter(["a fact"], "postgresql")
    large = _text_candidate_filter([f"fact {n}" for n in range(300)], "postgresql")

    shapes = {
        str(
            sa.select(session_memory.SessionMemory.id)
            .where(filter_)
            .compile(dialect=postgresql.dialect())
        )
        for filter_ in (small, large)
    }
    assert len(shapes) == 1


def test_a_sqlite_accented_claim_set_has_no_sql_filter():
    assert _text_candidate_filter(["Šiandien diegiame"], "sqlite") is None
    assert _text_candidate_filter(["ascii only"], "sqlite") is not None


async def test_a_stored_special_character_is_missed_by_a_claim_spelled_without_it(corpus):
    """The documented residual: only the claim side is checked for a special character."""
    rows = await get_semantic_facts(
        get_memory_sessionmaker(), user_id="u1", texts=["Strasse rules apply"]
    )
    full = await _full_then_filtered(["Strasse rules apply"])

    assert [row["content"] for row in rows] == ["Strasse rules apply"]
    assert {row["content"] for row in full} == {"Strasse rules apply", "Straße rules apply"}


async def test_a_key_set_above_the_limit_reads_in_full_with_the_same_result(
    corpus, statements, monkeypatch
):
    monkeypatch.setattr(session_memory, "_TEXT_PREFILTER_MAX_KEYS", 2)
    statements.clear()

    rows = await get_semantic_facts(get_memory_sessionmaker(), user_id="u1", texts=_ASCII_CLAIMS)

    assert "lower(" not in statements[-1].lower()
    assert _by_id(rows) == _by_id(await _full_then_filtered(_ASCII_CLAIMS))


async def test_none_texts_read_every_row_in_scope(corpus, statements):
    statements.clear()

    rows = await get_semantic_facts(get_memory_sessionmaker(), user_id="u1", texts=None)

    assert "lower(" not in statements[-1].lower()
    assert len(rows) == len(await get_semantic_facts(get_memory_sessionmaker(), user_id="u1"))
    assert len(rows) > len(await _full_then_filtered(_ASCII_CLAIMS))


async def test_a_retired_row_is_never_returned_by_the_targeted_read(db_session):
    old_id, new_id = await insert_memories(
        db_session, [_row("Old fact"), _row("New fact")], current_model=_MODEL
    )
    await supersede_memory(
        db_session, memory_id=old_id, new_id=new_id, tvalid_end=_TS, user_id="u1"
    )
    await db_session.commit()

    rows = await get_semantic_facts(
        get_memory_sessionmaker(), user_id="u1", session=db_session, texts=["old fact", "new fact"]
    )

    assert [row["id"] for row in rows] == [new_id]


def test_the_sql_trim_set_is_every_python_whitespace_character():
    assert {_NBSP, _IDEOGRAPHIC, "\x1c", "\x85", " ", "\t", " "} <= set(_python_whitespace())
    assert all(char.isspace() for char in _python_whitespace())
    assert len(_python_whitespace()) == len({c for c in map(chr, range(0x110000)) if c.isspace()})


async def test_empty_texts_run_no_query(corpus, statements):
    statements.clear()

    assert await get_semantic_facts(get_memory_sessionmaker(), user_id="u1", texts=[]) == []
    assert statements == []


async def test_a_batch_with_no_claim_reads_no_memory_row(db_session, statements):
    await insert_memories(db_session, _CORPUS, current_model=_MODEL)
    await db_session.commit()
    statements.clear()

    changed = await consolidation.ingest_facts(
        get_memory_sessionmaker(),
        user_id="u1",
        facts=[{"text": "   "}, {}],
        source_ids=[1],
        event_ts=_TS,
    )

    assert changed == 0
    assert not [s for s in statements if "session_memory" in s]


async def test_ingest_facts_reads_only_the_rows_that_restate_a_claim(corpus, monkeypatch):
    seen: list[list[str]] = []
    real = session_memory.get_semantic_facts

    async def _spy(sm, **kwargs: Any):
        rows = await real(sm, **kwargs)
        seen.append([row["content"] for row in rows])
        return rows

    monkeypatch.setattr(session_memory, "get_semantic_facts", _spy)

    changed = await consolidation.ingest_facts(
        get_memory_sessionmaker(),
        user_id="u1",
        facts=[{"text": "ROLLBACKS NEED A SECOND APPROVER", "type": "fact"}],
        source_ids=[1],
        event_ts=_TS,
        project="proj-a",
    )

    assert seen == [["Rollbacks need a second approver"]]
    assert changed == 1
