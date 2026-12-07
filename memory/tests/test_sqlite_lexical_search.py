"""The SQLite lexical leg: stop words are dropped and a hit must carry enough query information."""

from __future__ import annotations

import threading
from typing import Any

import pytest

from memtrunk_memory.repositories.session_memory import insert_memories, lexical_search
from memtrunk_memory.shared.fts_terms import FtsQuery
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_FILLER = (
    "The release of the service was delayed by a week",
    "The staff reviewed the following release notes together",
    "A release process for the team is described in the handbook",
    "The service follows the usual process for the quarterly report",
    "Notes about the proxy were recorded by the team",
)


def _row(content: str, index: int, *, user_id: str = "alice") -> dict[str, Any]:
    return {
        "sessionContentId": index,
        "userId": user_id,
        "sessionId": f"s{index}",
        "ts": "2026-08-06T00:00:00.000Z",
        "role": "user",
        "content": content,
        "embedding": None,
        "importance": None,
        "concepts": None,
        "enrichedAt": "2026-08-06T00:00:00.000Z",
    }


async def _store(
    db_session, contents: list[str], *, user_id: str = "alice", start: int = 1
) -> dict[str, int]:
    rows = [_row(c, i, user_id=user_id) for i, c in enumerate(contents, start)]
    ids = await insert_memories(db_session, rows)
    await db_session.commit()
    return dict(zip(contents, ids, strict=True))


async def _search(query: str, *, limit: int = 20, user_id: str | list[str] = "alice") -> list[int]:
    hits = await lexical_search(
        get_memory_sessionmaker(), user_id=user_id, query=query, limit=limit
    )
    return [memory_id for memory_id, _score in hits]


async def test_a_paraphrase_that_shares_only_stop_words_and_one_common_word_returns_nothing(
    db_session,
):
    await _store(db_session, [f"{text} ({copy})" for copy in range(2) for text in _FILLER])
    query = "what was the final projected cost and budget of the release for all of us"
    assert await _search(query) == []


async def test_a_hit_that_holds_only_common_terms_of_the_query_is_dropped(db_session):
    singles = [
        f"The {word} {phrase}, note {i}"
        for i in range(15)
        for word, phrase in (
            ("release", "was delayed"),
            ("process", "was reviewed"),
            ("team", "met on Monday"),
        )
    ]
    target = "A release process for the team is described in the handbook"
    stored = await _store(db_session, [*singles, target])
    hits = await _search("what is the release process for the team handbook and the budget")
    assert hits == [stored[target]]


async def test_a_keyed_question_still_finds_its_target_in_the_top_five(db_session):
    target = "Zorblax renewed the Quillmark contract in March"
    stored = await _store(db_session, [*_FILLER * 8, target])
    hits = await _search("When did Zorblax renew the Quillmark contract?")
    assert hits[:5] == [stored[target]]


async def test_a_keyword_query_of_two_rare_terms_is_unchanged(db_session):
    target = "Zorblax renewed the Quillmark contract in March"
    stored = await _store(db_session, [*_FILLER, target, "Zorblax is out of office"])
    assert await _search("zorblax quillmark") == [
        stored[target],
        stored["Zorblax is out of office"],
    ]


async def test_a_query_of_code_identifiers_finds_the_memory_that_holds_them(db_session):
    target = "The retry wrapper in my_func_name raises ERR_TIMEOUT_42 after three tries"
    stored = await _store(db_session, [*_FILLER, target])
    assert await _search("my_func_name ERR_TIMEOUT_42") == [stored[target]]
    assert await _search("what raises ERR_TIMEOUT_42 in my_func_name?") == [stored[target]]


async def test_a_lithuanian_query_still_matches(db_session):
    target = "Susitikimas dėl sutarties įvyko pirmadienį ryte"
    stored = await _store(db_session, [*_FILLER, target, "Rytoj lyja visą dieną"])
    assert await _search("Kada įvyko susitikimas dėl sutarties") == [stored[target]]


async def test_a_german_query_still_matches(db_session):
    target = "Der Vertrag wurde gestern unterschrieben"
    stored = await _store(db_session, [*_FILLER, target, "Das Wetter war gestern schön"])
    assert await _search("Wann wurde der Vertrag unterschrieben") == [stored[target]]


async def test_a_query_of_only_stop_words_falls_back_to_the_full_word_list(db_session):
    stored = await _store(db_session, ["What is the plan", *(f"The plan {i}" for i in range(20))])
    assert await _search("what is the") == [stored["What is the plan"]]


async def test_a_query_without_a_token_returns_nothing(db_session):
    await _store(db_session, list(_FILLER))
    assert await _search("?? ... !!") == []


async def test_the_candidate_cap_still_bounds_the_hits(db_session):
    await _store(db_session, [f"Quillmark note {i}" for i in range(10)])
    assert len(await _search("quillmark", limit=3)) == 3


async def test_hits_keep_their_bm25_order(db_session):
    stored = await _store(
        db_session,
        [
            "Quillmark appears once among many other unrelated words in this long sentence",
            "Quillmark Quillmark Quillmark",
        ],
    )
    assert await _search("quillmark") == list(reversed(list(stored.values())))


async def test_two_rare_names_out_of_six_terms_stay_and_a_hit_with_one_common_term_goes(
    db_session,
):
    target = "Priya also ran the Banff half marathon after we finished hiking"
    common = "The race was cancelled because of the rain"
    crowd = [f"Theo's sister will run the race again in spring, note {i}" for i in range(30)]
    mentions = [f"Priya sent a note, number {i}" for i in range(4)]
    trips = [f"A trip to Banff was booked, number {i}" for i in range(5)]
    stored = await _store(db_session, [*crowd, *mentions, *trips, common, target])
    hits = await _search("Which race did Theo's sister Priya run in Banff?", limit=100)
    assert stored[target] in hits
    assert stored[common] not in hits


async def test_a_question_whose_words_are_mostly_absent_from_the_corpus_keeps_no_common_hit(
    db_session,
):
    updates = [f"Weekly status update {i}: the release is on track" for i in range(40)]
    await _store(db_session, updates)
    assert await _search("what was the final cost of the weekly release", limit=50) == []


_ABSENT = " ".join(f"absentword{i}" for i in range(6))


async def test_a_rare_exact_key_keeps_its_hit_beside_many_absent_words(db_session):
    target = "Ticket INC7731 was closed on Friday"
    stored = await _store(db_session, [*(f"Weekly status update {i}" for i in range(40)), target])
    assert await _search(f"INC7731 {_ABSENT}") == [stored[target]]


@pytest.mark.parametrize(("rows", "kept"), [(3, 3), (4, 0)])
async def test_a_term_that_three_rows_hold_is_rare_and_one_that_four_rows_hold_is_not(
    db_session, rows: int, kept: int
):
    holders = [f"Zorblax signed off on item {i}" for i in range(rows)]
    await _store(db_session, [*(f"Weekly status update {i}" for i in range(40)), *holders])
    assert len(await _search(f"zorblax {_ABSENT}")) == kept


@pytest.mark.parametrize("words", [2_500, 6_000])
async def test_a_query_of_thousands_of_distinct_words_still_returns_its_hit(db_session, words):
    target = "Quillmark renewed the contract"
    stored = await _store(db_session, [*_FILLER, target])
    query = "quillmark " + " ".join(f"absentword{i}" for i in range(words - 1))
    assert await _search(query) == [stored[target]]


async def test_the_keep_filter_runs_on_a_worker_thread_not_on_the_event_loop(
    db_session, monkeypatch
):
    seen: list[int] = []
    keeps = FtsQuery.keeps

    def recording(self, content, stats):
        seen.append(threading.get_ident())
        return keeps(self, content, stats)

    monkeypatch.setattr(FtsQuery, "keeps", recording)
    await _store(db_session, [*_FILLER, "Quillmark renewed the contract"])
    assert await _search("quillmark")
    assert seen and threading.get_ident() not in seen


_BOB_ROWS = [f"Bob note number {i} about the weekly sync and the roadmap" for i in range(60)] + [
    f"Bob met Zorblax on Tuesday, meeting {i}" for i in range(5)
]
_COUNT_SENSITIVE_QUERY = "zorblax zebraquux violinmoo"


def _zorblax_rows(owner: str) -> list[str]:
    return [f"{owner} item {i}: Zorblax is mentioned here" for i in range(400)]


async def test_the_rows_of_another_user_never_change_which_hits_a_user_keeps(db_session):
    await _store(db_session, _BOB_ROWS, user_id="bob")
    alone = await _search(_COUNT_SENSITIVE_QUERY, user_id="bob")
    assert len(alone) == 5
    await _store(db_session, _zorblax_rows("Alice"), user_id="alice", start=1000)
    assert set(await _search(_COUNT_SENSITIVE_QUERY, user_id="bob")) == set(alone)


async def test_a_shared_scope_counts_the_rows_of_its_owners_and_no_others(db_session):
    await _store(db_session, _BOB_ROWS, user_id="bob")
    await _store(db_session, _zorblax_rows("Alice"), user_id="alice", start=1000)
    await _store(
        db_session, [f"Carol unrelated note {i}" for i in range(10)], user_id="carol", start=2000
    )
    bob_alone = await _search(_COUNT_SENSITIVE_QUERY, user_id="bob")
    shared = await _search(_COUNT_SENSITIVE_QUERY, user_id=["bob", "carol"])
    assert len(bob_alone) == 5 and set(shared) == set(bob_alone)
    await _store(db_session, _zorblax_rows("Carol"), user_id="carol", start=3000)
    assert await _search(_COUNT_SENSITIVE_QUERY, user_id=["bob", "carol"]) == []
    assert set(await _search(_COUNT_SENSITIVE_QUERY, user_id="bob")) == set(bob_alone)
