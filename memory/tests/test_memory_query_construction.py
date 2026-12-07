"""Recall-query construction — memory/retrieval/query_construction.py.

Covers the three stages and their fixed order:
- strip_recall_noise over the real Claude Code plumbing shapes (system-reminder +
  claudeMd dump, slash-command markers, <env> preamble), idempotence, all-noise -> "".
  <command-args> is UNWRAPPED, not stripped — it carries the user's own request.
- The strip's cost model: it runs synchronously on the inline recall path, where the
  recall deadline cannot preempt it, so an orphan opening tag must not trigger
  an end-of-string rescan. Pinned three ways — the containment guard (structurally,
  by making the scan fatal), the span bound, and a size-vs-time ratio.
- keep_tail at the cap boundary, including the direction (TAIL, not head) and the
  word-boundary snap.
- classify_question_type's truth table and a coding-domain negative set (the distribution
  of coding traffic).
- The consumer contract: the ONE constructed string reaches every leaf of recall()
  (query embed, lexical, cross-encoder, time-window parse) unmodified.
- Regression guard: recall() fuses exactly three RRF streams (lexical,
  dense, concept) with exactly three weights — no 4th (graph) stream reappears.
- Evidence that stripping changes the embedding, not just the string: the constructed
  query embeds identically to the bare question while the raw noisy turn does not.
"""

from __future__ import annotations

import math
import re
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from memtrunk_memory.retrieval import query_construction as qc
from memtrunk_memory.retrieval.query_construction import (
    TEMPORAL_REASONING,
    build_recall_query,
    classify_question_type,
    keep_tail,
    strip_recall_noise,
)
from tests.test_text_scrub_shapes import assert_scales_linearly, calibrated_count

_QUESTION = "How do I roll back the last deploy without dropping the pgvector index?"

_SYSTEM_REMINDER = (
    "<system-reminder>\n"
    "As you answer the user's questions, you can use the following context:\n"
    "# claudeMd\n"
    "Codebase and user instructions are shown below.\n\n"
    "Contents of /repo/CLAUDE.md (project instructions, checked into the codebase):\n\n"
    "# Project Instructions for MemTrunk\n\n"
    "## Identity\n\nMemTrunk is a local AI control plane and unified model-proxy.\n\n"
    "# currentDate\nToday's date is 2026-07-28.\n\n"
    "      IMPORTANT: this context may or may not be relevant to your tasks. You should\n"
    "not respond to this context unless it is highly relevant to your task.\n"
    "</system-reminder>"
)
_CLAUDE_MD_DUMP = (
    "# claudeMd\nCodebase and user instructions are shown below.\n\n"
    "Contents of /repo/CLAUDE.md (project instructions):\n\n"
    "# Run & test\n\n```bash\npython -m pytest -q\n```\n\n"
    "# currentDate\nToday's date is 2026-07-28."
)
# The PLUMBING members of the slash-command triplet — the ones recall strips outright.
# <command-args> is deliberately not among them (see _SLASH_COMMAND_TURN).
_COMMAND_MARKERS = (
    "<command-message>work is running…</command-message>\n"
    "<command-name>/work</command-name>\n"
    "<skill-format>true</skill-format>"
)
# A realistic non-/work slash-command turn: the template's boilerplate is all that
# survives a naive strip, and the user's actual request lives only in <command-args>.
_SLASH_ARGS = "focus on the memory recall pipeline"
_SLASH_COMMAND_TURN = (
    "<command-message>deep-audit</command-message>\n"
    "<command-name>/deep-audit</command-name>\n"
    f"<command-args>{_SLASH_ARGS}</command-args>\n"
    "Run the 13-specialist fan-out over the repository and report findings by severity."
)
_ENV_BLOCK = (
    "Here is useful information about the environment you are running in:\n"
    "<env>\nWorking directory: /workspace/project/service\n"
    "Is directory a git repo: Yes\nPlatform: darwin\nOS Version: Darwin 24.6.0\n</env>"
)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return dot / norms if norms else 0.0


# ─── strip_recall_noise ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "noise",
    [_SYSTEM_REMINDER, _CLAUDE_MD_DUMP, _COMMAND_MARKERS, _ENV_BLOCK],
    ids=["system_reminder", "claude_md_dump", "command_markers", "env_block"],
)
def test_strip_removes_each_harness_shape_as_a_prefix(noise: str):
    assert strip_recall_noise(f"{noise}\n\n{_QUESTION}") == _QUESTION


@pytest.mark.parametrize(
    "noise",
    [_SYSTEM_REMINDER, _CLAUDE_MD_DUMP, _COMMAND_MARKERS, _ENV_BLOCK],
    ids=["system_reminder", "claude_md_dump", "command_markers", "env_block"],
)
def test_strip_removes_each_harness_shape_as_a_suffix(noise: str):
    assert strip_recall_noise(f"{_QUESTION}\n\n{noise}") == _QUESTION


def test_strip_removes_a_full_claude_code_turn_leaving_only_the_question():
    raw = f"{_COMMAND_MARKERS}\n{_SYSTEM_REMINDER}\n{_ENV_BLOCK}\n\n{_QUESTION}"
    assert strip_recall_noise(raw) == _QUESTION


def test_strip_of_an_all_plumbing_turn_is_empty():
    assert strip_recall_noise(f"{_SYSTEM_REMINDER}\n{_ENV_BLOCK}\n{_COMMAND_MARKERS}") == ""


def test_strip_leaves_a_clean_question_untouched():
    assert strip_recall_noise(_QUESTION) == _QUESTION


def test_strip_keeps_prose_between_two_reminders():
    raw = f"{_SYSTEM_REMINDER}\nfirst half.\n{_SYSTEM_REMINDER}\nsecond half."
    assert strip_recall_noise(raw) == "first half.\n\nsecond half."


def test_strip_is_idempotent():
    raw = f"{_SYSTEM_REMINDER}\n{_ENV_BLOCK}\n\n{_QUESTION}"
    once = strip_recall_noise(raw)
    assert strip_recall_noise(once) == once


# ─── <command-args> is unwrapped, not stripped ────────────────────────────────


def test_strip_unwraps_command_args_keeping_the_users_request():
    """For a slash command the user's real request lives ONLY inside <command-args>.
    Stripping the span with the rest of the triplet leaves the command template's
    boilerplate and loses the intent — so the tags go and the text stays."""
    stripped = strip_recall_noise(_SLASH_COMMAND_TURN)
    assert _SLASH_ARGS in stripped
    assert "command-args" not in stripped
    assert "deep-audit" not in stripped


def test_build_keeps_the_slash_command_argument_text_in_the_query():
    query, _type = build_recall_query(f"{_SYSTEM_REMINDER}\n{_SLASH_COMMAND_TURN}")
    assert _SLASH_ARGS in query
    assert "<" not in query


def test_strip_removes_an_orphan_command_args_tag_but_keeps_its_text():
    """The unwrap deletes the tags themselves rather than matching a span, so a
    truncated paste with only the opening tag still yields the argument text."""
    assert strip_recall_noise(f"<command-args>{_SLASH_ARGS}") == _SLASH_ARGS


# ─── strip cost model: no end-of-string rescan from an orphan opening tag ─────


def test_orphan_opening_tags_never_reach_the_span_scan(monkeypatch):
    """`<tag>.*?</tag>` with DOTALL rescans to end-of-string from every UNMATCHED
    opening tag, and this strip runs synchronously inside the recall coroutine — where
    memoryRecallDeadlineMs wraps an await and cannot preempt it, so the stall
    is the whole event loop's. Pinned structurally rather than by wall clock: with no
    closing tag anywhere, the containment guard must skip the .sub() outright, so a
    scan running at all is the failure."""
    fatal = MagicMock()
    fatal.sub.side_effect = AssertionError("span scan ran with no closing tag present")
    monkeypatch.setattr(qc, "_COMMAND_MARKER_RE", fatal)
    monkeypatch.setattr(qc, "_ENV_BLOCK_RE", fatal)

    flood = "<command-message>\n<env>\n" * 2000 + _QUESTION
    assert strip_recall_noise(flood) == flood


def test_a_paired_span_longer_than_the_bound_is_left_in_place():
    """The bound is what keeps the scan linear once a closing tag IS present, and its
    price is a deliberate under-strip. Recorded so the trade is visible if a harness
    ever grows an <env> block past it — under-stripping is the same failure mode
    content_filters already takes for an unpaired claudeMd dump."""
    fits = f"<env>{'x' * (qc._MAX_MARKER_SPAN - 1)}</env>"
    assert strip_recall_noise(f"{fits}\n\n{_QUESTION}") == _QUESTION

    oversized = f"<env>{'x' * (qc._MAX_MARKER_SPAN + 1)}</env>"
    left_alone = strip_recall_noise(f"{oversized}\n\n{_QUESTION}")
    assert left_alone.startswith("<env>") and left_alone.endswith(_QUESTION)


def _orphan_tag_corpus(size: int) -> str:
    unit = "<command-message>\n<env>\nfiller text for the scan to cross. "
    head = "<command-message>x</command-message><env>x</env>\n"
    return head + unit * (size // len(unit)) + _QUESTION


def test_the_span_scan_stays_linear_in_input_size():
    """One real closing tag defeats the containment guard, leaving the span bound as
    the only thing keeping an orphan-tag flood off the event loop. Pinned as a
    size-vs-time RATIO rather than an absolute ceiling, which would not port across
    boxes: 4x the input must not cost ~16x the time. The ratio check is the shared
    ``assert_scales_linearly`` of test_text_scrub_shapes: thread CPU time, best of a few runs,
    with a floor for runs too fast to time."""
    assert_scales_linearly(_orphan_tag_corpus, 160_000, strip_recall_noise)


def test_the_scaling_check_fails_for_a_span_scan_with_no_bound():
    unbounded = re.compile(r"<env>.*?</env>", re.DOTALL)

    def scan(text: str) -> str:
        return unbounded.sub("", text)

    count = calibrated_count(_orphan_tag_corpus, scan, start=30_000)
    with pytest.raises(AssertionError, match="ratio"):
        assert_scales_linearly(_orphan_tag_corpus, count, scan)


# ─── keep_tail ────────────────────────────────────────────────────────────────


def test_keep_tail_under_the_cap_is_unchanged():
    assert keep_tail("abc def", 100) == "abc def"


def test_keep_tail_exactly_at_the_cap_is_unchanged():
    text = "abcdefghij"
    assert keep_tail(text, len(text)) == text


def test_keep_tail_one_over_the_cap_keeps_the_tail_not_the_head():
    assert keep_tail("head tail", 5) == "tail"


def test_keep_tail_snaps_forward_when_the_cut_lands_mid_word():
    # cap 6 cuts "noisy question" at "estion" — the window advances past the partial
    # word rather than opening the embed on a broken subword.
    assert keep_tail("noisy question here", 6) == "here"


def test_keep_tail_cut_exactly_on_whitespace_keeps_the_whole_next_word():
    assert keep_tail("noise question", 8) == "question"


def test_keep_tail_disabled_by_a_non_positive_cap():
    text = "a" * 5000
    assert keep_tail(text, 0) == text
    assert keep_tail(text, -1) == text


def test_keep_tail_of_one_unbroken_token_falls_back_to_the_raw_tail():
    assert keep_tail("x" * 20, 5) == "xxxxx"


# ─── classify_question_type ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "query",
    [
        "How many days ago did I buy a smoker?",
        "How many weeks ago did I attend the friends and family sale?",
        "I mentioned participating in a sports event two weeks ago. What was the event?",
        "How many months have passed since I last visited a museum with a friend?",
        "How many days passed between the workshop and the day I planted the saplings?",
        "How long had I been bird watching when I attended the workshop?",
        "how long had the test been failing before we noticed?",
        "What is the order of the three trips I took in the past three months?",
        "What is the order of the six museums I visited from earliest to latest?",
        "Which event happened first, my cousin's wedding or the engagement party?",
        "Which vehicle did I take care of first in February, the bike or the car?",
        "How many days ago did we ship v1.2?",
    ],
)
def test_classifier_positives(query: str):
    assert classify_question_type(query) == TEMPORAL_REASONING


@pytest.mark.parametrize(
    "query",
    [
        "What certification did I complete last month?",
        "How many doctor's appointments did I go to in March?",
        "How long is my daily commute to work?",
        "How long have I been using my Fitbit Charge 3?",
        "What did I say about the retry policy?",
        "which file should I edit first?",
        "which test should we run first",
        "What is the order of the arguments to foo()?",
        "the order of imports in this module",
        "How do I fix the failing test?",
        "",
    ],
)
def test_classifier_negatives(query: str):
    assert classify_question_type(query) is None


# Coding-domain negatives — the distribution MemTrunk actually proxies. The classifier's
# P=0.989 is measured on LongMemEval-S, which is personal-life chat with no code in it,
# so it says nothing about these: elapsed-time arithmetic is a routine THING TO WRITE in
# a codebase, and "chronological order" / "earliest to latest" are ordinary imperatives.
# 10 of these 23 fired before the interrogative gates in _TEMPORAL_SHAPE_RES; pinned so
# the distribution the benchmark does not cover cannot regress silently.
@pytest.mark.parametrize(
    "query",
    [
        "refactor this so months elapsed is computed correctly",
        "write a function that returns whether N days have passed",
        "explain how the years passed calculation works",
        "list the files in chronological order",
        "sort the log entries earliest to latest",
        "add a test that asserts days elapsed rounds down",
        "the days_passed helper is off by one, fix it",
        "rename weeks_elapsed to weeks_since and update the callers",
        "sort the migrations from first to last and check for gaps",
        "print the commits in chronological order",
        "order the changelog entries earliest to latest before rendering",
        "show me the order of the middleware in the app factory",
        "document the order in which we register the routers",
        "how long does the test suite take to run?",
        "how many retries does the pool do before it gives up?",
        "which provider did the request fail over to?",
        "what happened when I ran the migration?",
        "why did the deploy fail?",
        "how much memory does the embedder arena hold?",
        "explain how many months of usage data we retain",
        "which file should I edit first?",
        "run the failing test first, then the rest",
        "what is the order of the arguments to build_recall_query()?",
    ],
)
def test_classifier_does_not_fire_on_coding_turns(query: str):
    assert classify_question_type(query) is None


# ─── build_recall_query ───────────────────────────────────────────────────────


def test_build_strips_then_caps_then_classifies():
    raw = f"{_SYSTEM_REMINDER}\n\nHow many days ago did we ship v1.2?"
    assert build_recall_query(raw) == ("How many days ago did we ship v1.2?", TEMPORAL_REASONING)


def test_build_of_an_all_plumbing_turn_yields_an_empty_query():
    assert build_recall_query(f"{_SYSTEM_REMINDER}\n{_ENV_BLOCK}") == ("", None)


def test_build_honours_the_configured_cap(monkeypatch):
    monkeypatch.setenv("MEMORY_QUERY_MAX_CHARS", "40")
    query, _type = build_recall_query("filler " * 40 + _QUESTION)
    assert len(query) <= 40
    assert _QUESTION.endswith(query)


def test_build_classifies_the_constructed_text_not_the_raw_noise():
    """A date phrase inside stripped plumbing must not type the user's question."""
    noisy = (
        "<system-reminder>\nThe last deploy was three weeks ago.\n</system-reminder>\n\n"
        f"{_QUESTION}"
    )
    assert build_recall_query(noisy) == (_QUESTION, None)


def test_build_is_idempotent():
    raw = f"{_COMMAND_MARKERS}\n{_SYSTEM_REMINDER}\n\n{_QUESTION}"
    query, question_type = build_recall_query(raw)
    assert build_recall_query(query) == (query, question_type)


# ─── the constructed string reaches every consumer ────────────────────────────


async def test_one_constructed_string_reaches_every_recall_consumer():
    """recall() fans its query out to four leaves — the query embed, the lexical
    predicate, the cross-encoder's query side and parse_time_window. Each must see
    the CONSTRUCTED string, byte for byte."""
    from memtrunk_memory.retrieval import recall as recall_module

    query, _type = build_recall_query(f"{_SYSTEM_REMINDER}\n\n{_QUESTION}")
    seen: dict[str, list[str]] = {k: [] for k in ("embed", "lexical", "rerank", "window")}

    def _embed_query(text: str) -> list[float]:
        seen["embed"].append(text)
        return [0.1] * 8

    async def _lexical(_sm, *, query: str, **_kw):
        seen["lexical"].append(query)
        return []

    def _rerank(query: str, rows, _reranker, chunk_text_by_id=None):
        seen["rerank"].append(query)
        return rows

    def _window(query: str, *, now: str):
        seen["window"].append(query)
        return None

    with (
        patch.object(
            recall_module, "get_embedder", return_value=MagicMock(embed_query=_embed_query)
        ),
        patch.object(recall_module, "current_embedder_model", return_value="m"),
        patch.object(recall_module, "dense_search", AsyncMock(return_value=[])),
        patch.object(recall_module, "concept_search", AsyncMock(return_value=[])),
        patch.object(recall_module, "fetch_memories", AsyncMock(return_value={})),
        patch.object(recall_module, "lexical_search", _lexical),
        patch.object(recall_module, "rerank_rows", _rerank),
        patch.object(recall_module, "parse_time_window", _window),
    ):
        rows = await recall_module.recall(
            MagicMock(), user_id="u1", query=query, now="2026-07-28T10:00:00.000Z"
        )

    assert rows == []
    assert all(calls for calls in seen.values()), f"a consumer was never reached: {seen}"
    assert {text for calls in seen.values() for text in calls} == {query}


async def test_reciprocal_rank_fusion_still_receives_exactly_three_streams():
    """Regression guard: recall() must fuse exactly three RRF lists
    (lexical, dense, concept) with exactly three weights. A future 4th-stream
    reintroduction, or drift in ``_stream_weights``' ``[:3]`` clamp, must fail
    this test rather than silently reshaping the fusion call."""
    from memtrunk_memory.retrieval import recall as recall_module

    captured = {}

    def _embed_query(text: str) -> list[float]:
        return [0.1] * 8

    def _rerank(query: str, rows, _reranker, chunk_text_by_id=None):
        return rows

    def _window(query: str, *, now: str):
        return None

    def _fusion(ranked_lists, *, k, weights=None):
        captured["ranked_lists"] = ranked_lists
        captured["k"] = k
        captured["weights"] = weights
        return []

    with (
        patch.object(
            recall_module, "get_embedder", return_value=MagicMock(embed_query=_embed_query)
        ),
        patch.object(recall_module, "current_embedder_model", return_value="m"),
        patch.object(recall_module, "dense_search", AsyncMock(return_value=[])),
        patch.object(recall_module, "concept_search", AsyncMock(return_value=[])),
        patch.object(recall_module, "fetch_memories", AsyncMock(return_value={})),
        patch.object(recall_module, "lexical_search", AsyncMock(return_value=[])),
        patch.object(recall_module, "rerank_rows", _rerank),
        patch.object(recall_module, "parse_time_window", _window),
        patch.object(recall_module, "reciprocal_rank_fusion", _fusion),
    ):
        rows = await recall_module.recall(
            MagicMock(), user_id="u1", query=_QUESTION, now="2026-07-28T10:00:00.000Z"
        )

    assert rows == []
    assert "ranked_lists" in captured, "reciprocal_rank_fusion was never reached"
    assert len(captured["ranked_lists"]) == 3
    assert captured["weights"] is not None and len(captured["weights"]) == 3
    assert captured["k"] == 60


# ─── evidence: stripping changes the embedding, not just the string ───────────


def test_stripping_recovers_the_bare_questions_embedding(monkeypatch):
    """The raw noisy turn and the bare question embed to materially different
    vectors; the constructed query and the bare question embed identically."""
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    from memtrunk_memory.clients.embedder_client import get_embedder

    embedder = get_embedder()
    assert embedder is not None

    raw = f"{_COMMAND_MARKERS}\n{_SYSTEM_REMINDER}\n{_ENV_BLOCK}\n\n{_QUESTION}"
    constructed, _type = build_recall_query(raw)
    ideal = embedder.embed_query(_QUESTION)

    assert _cosine(embedder.embed_query(constructed), ideal) == pytest.approx(1.0)
    assert _cosine(embedder.embed_query(raw), ideal) < 0.5
