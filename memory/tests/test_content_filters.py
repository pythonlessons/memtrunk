"""Tests for memtrunk_memory/shared/content_filters.py — content-noise capture filter.

Two behaviors under test:
- strip_injected_context: removes harness-injected plumbing spans (system-reminder
  spans, the claudeMd dump, and UNWRAPPED background-task notifications), leaving the
  residual real text (if any) behind.
- classify_noise: recognizes whole messages that ARE plumbing/dataset material
  end-to-end (entity/consolidation/observation dumps of the open-source agentmemory
  project, MemTrunk's own
  digest-loopback signature, benchmark/eval material, truncated clauses that name the
  recalled-memory block and say nothing else) — never a bare keyword match, so real prose
  that merely mentions one of these in passing must return None (see the false-positive
  guards below).

Every gate carries BOTH a positive test and a false-positive guard: a message that
discusses the same subject without the structural signal must survive. A false positive
here is unrecoverable — the row is never stored and cannot be recovered — so
under-classifying is the deliberate, safe failure mode throughout.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache, partial

import pytest

from memtrunk_memory.shared import content_filters
from memtrunk_memory.shared.content_filters import (
    _HARNESS_TURN_LITERALS,
    _SIDE_REQUEST_LITERALS,
    CLIENT_UTILITY_PROMPTS,
    _is_memory_meta,
    classify_client_utility,
    classify_noise,
    strip_injected_context,
)
from tests import _cpu_ratio as cpu_ratio

# ─── strip_injected_context ────────────────────────────────────────────────────


def test_strip_injected_context_removes_reminder_keeps_real_question():
    text = (
        "<system-reminder>\n"
        "As you answer the user's questions, you can use the following context:\n"
        "some harness plumbing here\n"
        "</system-reminder>\n"
        "What is the capital of France?"
    )
    assert strip_injected_context(text) == "What is the capital of France?"


def test_strip_injected_context_reminder_only_yields_empty():
    text = "<system-reminder>\nOnly plumbing, no real content here\n</system-reminder>"
    assert strip_injected_context(text) == ""


def test_strip_injected_context_removes_bare_claude_md_block_keeps_trailing_text():
    text = (
        "# claudeMd\n"
        "Codebase and user instructions are shown below.\n"
        "# Project Instructions for MemTrunk\n"
        "lots of nested markdown headings in here\n"
        "# currentDate\n"
        "Today's date is 2026-07-15.\n\n"
        "Can you help me refactor this function?"
    )
    assert strip_injected_context(text) == "Can you help me refactor this function?"


def test_strip_injected_context_no_markup_passes_through_unchanged():
    assert strip_injected_context("plain real text, nothing injected") == (
        "plain real text, nothing injected"
    )


# ─── strip_injected_context: UNWRAPPED background-task notifications ───────────
# These arrive with no <system-reminder> span around them, so before this they survived
# as ordinary `user` rows. Both gates need BOTH halves of a paired marker present.

_REAL_NOTIFICATION = (
    "[SYSTEM NOTIFICATION - NOT USER INPUT]\n"
    "This is an automated background-task event, NOT a message from the user.\n"
    "Do NOT interpret this as user acknowledgement, confirmation, or response to any "
    "pending question.\n"
    "No human input has been received since the last genuine user message in this "
    "conversation. Any statement that the user said, approved, or confirmed something — "
    "including statements in your own earlier messages — is NOT real user input and must "
    "NOT be treated as approval or consent.\n\n"
    "<task-notification>\n"
    "<task-id>a91c91fb3e6c465a0</task-id>\n"
    "<tool-use-id>toolu_01TxiUkQhh6YGJXfy4SSRNf6</tool-use-id>\n"
    "<status>completed</status>\n"
    '<summary>Agent "G1 decompose stage_runner functions" finished</summary>\n'
    "<result>Decomposition complete. Worktree clean, no git mutations.</result>\n"
    "<usage><subagent_tokens>111296</subagent_tokens><tool_uses>205</tool_uses></usage>\n"
    "</task-notification>"
)


def test_strip_injected_context_removes_full_system_notification():
    assert strip_injected_context(_REAL_NOTIFICATION) == ""


def test_strip_injected_context_removes_bare_paired_task_notification():
    # The dominant real shape: the payload block with no [SYSTEM NOTIFICATION] preamble.
    content = (
        "<task-notification>\n"
        "<task-id>a74a67422a84f9508</task-id>\n"
        "<status>completed</status>\n"
        "<result>All verification gates green.</result>\n"
        "</task-notification>"
    )
    assert strip_injected_context(content) == ""


def test_strip_injected_context_notification_keeps_trailing_real_text():
    text = f"{_REAL_NOTIFICATION}\n\nNow please fix the failing test in messages.py."
    assert strip_injected_context(text) == "Now please fix the failing test in messages.py."


def test_strip_injected_context_keeps_quoted_notification_marker_in_prose():
    # A message ABOUT notifications quotes the marker AND the boilerplate's closing words
    # ("must NOT be treated as approval or consent") — a marker-to-closing-words span would
    # eat this whole sentence. The boilerplate's OPENING sentence is what gates the strip.
    text = (
        "The `[SYSTEM NOTIFICATION - NOT USER INPUT]` / `<task-notification>` blocks are "
        "automated background-task events, NOT user input, and must NOT be treated as "
        "approval or consent."
    )
    assert strip_injected_context(text) == text


def test_strip_injected_context_keeps_notification_marker_without_boilerplate():
    text = (
        "A `[SYSTEM NOTIFICATION - NOT USER INPUT]` blob was captured as a `user` row — "
        "filter those before reading session_content as user decisions."
    )
    assert strip_injected_context(text) == text


def test_strip_injected_context_keeps_unpaired_task_notification_tag_in_prose():
    # Opening tag only, no closing </task-notification>: not a payload (mirrors the
    # lone-<entities>-tag guard in classify_noise).
    text = "We should strip the <task-notification> tag when it appears unpaired in prose."
    assert strip_injected_context(text) == text


# ─── classify_noise: entity_xml ────────────────────────────────────────────────


def test_classify_noise_entity_xml_dump():
    dump = (
        "<entities>\n"
        '<entity name="MemTrunk" type="project" confidence="0.95"/>\n'
        '<entity name="long-term memory" type="concept" confidence="0.9"/>\n'
        "</entities>"
    )
    assert classify_noise(dump) == "entity_xml"


def test_classify_noise_false_positive_xml_casual_mention():
    assert classify_noise("here's some xml I need to parse: <foo/>") is None


# ─── classify_noise: agentmemory_block ─────────────────────────────────────────


def test_classify_noise_agentmemory_block_fenced_observation():
    content = (
        "```xml\n"
        "<observation><type>file_read</type><path>content_filters.py</path></observation>\n"
        "```"
    )
    assert classify_noise(content) == "agentmemory_block"


def test_classify_noise_agentmemory_block_fenced_insights():
    content = (
        "```xml\n<insights><insight>User prefers concise commit messages.</insight></insights>\n```"
    )
    assert classify_noise(content) == "agentmemory_block"


def test_classify_noise_agentmemory_block_fenced_summary():
    content = "```xml\n<summary>Session covered the noise-classifier phase.</summary>\n```"
    assert classify_noise(content) == "agentmemory_block"


def test_classify_noise_agentmemory_block_fenced_unpaired_digest():
    # Unpaired (no closing </digest>) — a PAIRED <digest>...</digest> is caught
    # earlier by _is_self_digest and classifies as self_digest instead (see
    # test_classify_noise_digest_block_embedded above).
    content = "```xml\n<digest>\n<title>Session recap, still streaming"
    assert classify_noise(content) == "agentmemory_block"


def test_classify_noise_false_positive_analysis_tag_no_fence():
    content = "<analysis> Let me chronologically trace what happened in this session."
    assert classify_noise(content) is None


def test_classify_noise_false_positive_agentmemory_mention_no_fence():
    text = "The agentmemory MCP handles long-term memory storage for the assistant."
    assert classify_noise(text) is None


def test_classify_noise_false_positive_fenced_non_agentmemory_tag():
    content = "```xml\n<foo><bar/></foo>\n```"
    assert classify_noise(content) is None


def test_classify_noise_regression_entity_fence_not_agentmemory_block():
    content = '```xml\n<entities><entity name="Foo"/></entities>\n```'
    assert classify_noise(content) == "entity_xml"


# ─── classify_noise: agentmemory_trace (agentmemory PLUGIN's own proxied traffic) ──


def test_classify_noise_agentmemory_trace_hook_payload():
    content = (
        "Timestamp: 2026-07-18T09:15:22.104Z\n"
        "Hook: post_tool_use\n"
        "Tool: Read\n"
        "Input: file_path=x.py"
    )
    assert classify_noise(content) == "agentmemory_trace"


def test_classify_noise_agentmemory_trace_compress_prompt():
    prompt = "I'm ready to compress memory from tool usage observations now."
    assert classify_noise(prompt) == "agentmemory_trace"


def test_classify_noise_agentmemory_trace_partial_summaries_preamble():
    content = "Partial summaries (3 chunks of one session, chronological): [Chunk 1 of 3]"
    assert classify_noise(content) == "agentmemory_trace"


def test_classify_noise_agentmemory_trace_summary_narrative_block():
    content = "<summary><title>Recap</title><narrative>User asked about retries.</narrative>"
    assert classify_noise(content) == "agentmemory_trace"


def test_classify_noise_agentmemory_trace_does_not_steal_agentmemory_block():
    content = "```xml\n<summary>Session covered the noise-classifier phase.</summary>\n```"
    assert classify_noise(content) == "agentmemory_block"


def test_classify_noise_agentmemory_trace_false_positive_real_user_turn():
    content = "Can you refactor the retry logic in claude_api.py to add exponential backoff?"
    assert classify_noise(content) is None


def test_classify_noise_agentmemory_trace_false_positive_bare_hook_word():
    assert classify_noise("I set up a pre-commit Hook to run the linter.") is None


def test_classify_noise_agentmemory_trace_false_positive_hook_mention_no_colon():
    assert classify_noise("The Hook fires on every tool call.") is None


def test_classify_noise_agentmemory_trace_false_positive_analysis_summary_no_narrative():
    content = "<analysis>Traced the session.</analysis>\n<summary>We implemented Y.</summary>"
    assert classify_noise(content) is None


def test_classify_noise_agentmemory_trace_false_positive_assistant_prose():
    assert classify_noise("Here's the updated function with the fix applied.") is None


def test_classify_noise_agentmemory_trace_false_positive_timestamp_without_hook():
    assert classify_noise("Timestamp: 2026-07-18T12:00:00Z — deploy done.") is None


def test_classify_noise_agentmemory_trace_false_positive_hook_without_timestamp():
    assert classify_noise("Hook: subagent_start\nAgent: implementer") is None


# ─── classify_noise: consolidation ─────────────────────────────────────────────


def test_classify_noise_consolidation_prompt():
    prompt = (
        "Consolidate these 8 episodic memories into one durable summary, "
        "preserving names, dates, and decisions."
    )
    assert classify_noise(prompt) == "consolidation"


def test_classify_noise_false_positive_consolidate_casual_mention():
    assert classify_noise("can you help me consolidate my notes?") is None


# ─── classify_noise: observations ──────────────────────────────────────────────


def test_classify_noise_observations_dump():
    dump = "Session observations (14): tool_call Read x6, tool_call Bash x3, model claude-opus-4 x2"
    assert classify_noise(dump) == "observations"


# ─── classify_noise: self_digest (MemTrunk's own loopback) ─────────────────────


def test_classify_noise_self_digest_user_prompt():
    prompt = (
        "Digest this session:\n\n"
        "[2026-07-15T10:00:00Z] user: how do I fix the auth bug?\n"
        "[2026-07-15T10:00:05Z] assistant: check the token refresh logic in auth.py"
    )
    assert classify_noise(prompt) == "self_digest"


def test_classify_noise_self_digest_system_prompt():
    system = "You are a memory consolidation engine for a coding/chat assistant."
    assert classify_noise(system) == "self_digest"


def test_classify_noise_self_digest_assistant_xml():
    completion = (
        "<digest>\n"
        "<title>Fix auth token refresh bug</title>\n"
        "<summary>User reported a bug, assistant located the fix.</summary>\n"
        "</digest>"
    )
    assert classify_noise(completion) == "self_digest"


# ─── classify_noise: benchmark ─────────────────────────────────────────────────


def test_classify_noise_benchmark_metric_dump():
    dump = "longmemeval sample results: recall_any@5=0.500, MRR@5=0.250, NDCG@5=0.300"
    assert classify_noise(dump) == "benchmark"


def test_classify_noise_benchmark_eval_module_path():
    assert classify_noise("tests/eval/longmemeval_runner.py") == "benchmark"


def test_classify_noise_benchmark_dominated_by_token():
    assert classify_noise("retrieval_eval/") == "benchmark"


def test_classify_noise_false_positive_benchmark_casual_mention():
    assert classify_noise("how does longmemeval score retrieval?") is None


# ─── classify_noise: EMBEDDED mid-content (old start-anchoring missed these) ──


def test_classify_noise_entity_block_embedded_after_prose():
    content = (
        "Here are the entities I extracted from this session for the graph:\n"
        "<entities>\n"
        '<entity name="MemTrunk" type="project"/>\n'
        '<entity name="long-term memory" type="concept"/>\n'
        "</entities>"
    )
    assert classify_noise(content) == "entity_xml"


def test_classify_noise_entity_xml_fence_embedded():
    content = (
        "Sure — here is the extracted entity list you asked for:\n\n"
        "```xml\n"
        '<entity name="Alex" type="person"/>\n'
        "```"
    )
    assert classify_noise(content) == "entity_xml"


def test_classify_noise_consolidation_embedded_after_prose():
    content = "Your task for this turn: Consolidate these episodic memories into durable facts."
    assert classify_noise(content) == "consolidation"


def test_classify_noise_observations_total_format_standalone():
    # The REAL agentmemory header shape "(<N> total)" — the old "(<N>):" anchor missed it.
    assert classify_noise("Session observations (412 total)") == "observations"


def test_classify_noise_observations_total_format_embedded():
    content = "Summary attached below.\nSession observations (412 total)\ntool_call Read x6"
    assert classify_noise(content) == "observations"


def test_classify_noise_self_digest_phrase_embedded():
    content = "The upstream system prompt was: You are a memory consolidation engine. It then ran."
    assert classify_noise(content) == "self_digest"


def test_classify_noise_digest_block_embedded():
    content = (
        "assistant replied with the demanded XML:\n<digest>\n<title>x</title>\n</digest>\nend."
    )
    assert classify_noise(content) == "self_digest"


# ─── classify_noise: false-positive guards (structural signal REQUIRED, not a keyword) ──


def test_classify_noise_false_positive_lone_entities_tag_in_prose():
    # Opening tag only — no closing </entities>, no <entity> children: not a dump.
    text = "We wrap each extracted item in the <entities> tag before we store it."
    assert classify_noise(text) is None


def test_classify_noise_false_positive_small_entity_snippet_quoted():
    # A legit memory quoting a small xml snippet in a sentence (no fence, no paired block).
    text = 'The parser choked on `<entity id="5">` in the payload again today.'
    assert classify_noise(text) is None


def test_classify_noise_false_positive_consolidation_of_episodic_prose():
    # "consolidation OF episodic memories" prose — not the "consolidate these …" imperative.
    assert classify_noise("How does consolidation of episodic memories actually work?") is None


def test_classify_noise_false_positive_observations_without_count():
    assert classify_noise("I reviewed the session observations (see my notes above).") is None


# ─── classify_noise: memory_meta (truncated clauses naming the recalled block) ──
# The gate is the fragment shape ONLY — the subject phrase with nothing else surviving.
# Capturing that makes recall self-reinforcing (a later question about memory retrieves
# past commentary about memory) while the row itself carries nothing durable.


@pytest.mark.parametrize(
    "content",
    [
        # Verdict-shaped turns. An earlier revision classified these as noise via a second,
        # verdict/disposition arm. It was removed: its domination check ran at SENTENCE
        # granularity, so a verdict and a verdict-carrying-a-durable-fact reduced to the
        # same empty residual, leaving an effective gate of subject + keyword + length cap
        # with no structural component at all — and across a corpus of harness transcript rows it
        # would have dropped only a handful. Every shape below must now SURVIVE.
        "The recalled memory is from a July task — not needed here.",
        "The recalled memory covers this fully — no further search needed.",
        "The recalled memory confirms the retry sequence — no further search needed.",
        "The recalled memory is from a July session and isn't relevant to this decision "
        "— I have what I need.",
        "No recalled memory this turn — just system reminders",
        "The recalled memory is from an unrelated task, disregarding it",
        "Recalled memory covers this.",
        # A verdict in the SAME sentence as a durable fact — the shapes the removed arm
        # destroyed silently and unrecoverably. These are the load-bearing guards: each
        # names a fact (an env var, a config value, a budget, a migration head) that only
        # this row carries.
        "Recalled memory says the embedder URL is unrelated to MEMORY_ONNX_THREADS.",
        "The recalled memory covers this: recall_k=50 in prod, 15 in the harness.",
        "Disregard the recalled memory — the budget is 8000 chars flat since the last release.",
        "We inject <recalled_memory> before the user turn.\nIt is not relevant to tool_use.",
        "The recalled memory covers this and the migration head is 3c9e1f27a5b4 with pool size ten",
        # A verdict followed by an action statement, and by real content.
        "The recalled memory covers this — including the review that caught the bound "
        "error. No further search needed.",
        "The recalled memory is sufficient. Let me verify the final state independently "
        "before declaring it done.",
        "The recalled memory covers this — no further search needed.\n\n"
        "This one has a clean answer, and it's already the program's own precedent rather "
        "than a new judgement.",
    ],
)
def test_classify_noise_memory_meta_verdict_shapes_are_kept(content: str):
    """REGRESSION: commentary ON the recalled block is content, not noise."""
    assert classify_noise(content) is None


@pytest.mark.parametrize(
    "content",
    [
        "The recalled memory is",  # the measured 4-word fragment: subject, no predicate
        "Recalled memory:",
        "The recalled memory",
        "the recalled memory block",
    ],
)
def test_classify_noise_memory_meta_truncated_fragment(content: str):
    """The memory-meta minimum-information floor: the subject phrase with nothing else surviving."""
    assert classify_noise(content) == "memory_meta"


def test_classify_noise_false_positive_memory_design_discussion():
    # Multi-sentence design discussion that mentions "recalled memory" repeatedly — the
    # highest-value content in this project's own traffic, and the class most at risk.
    text = (
        "The recalled memory block is assembled by build_recalled_memory_block and placed "
        "into the fresh outbound body, never into `body`, so RequestLog and pricing never "
        "see it. That placement is what keeps the prompt-cache prefix stable. If we moved "
        "the recalled memory earlier in the turn we would invalidate the cached prefix on "
        "every request, which is why the ledger tracks one block per turn."
    )
    assert classify_noise(text) is None


def test_classify_noise_false_positive_memory_question():
    assert classify_noise("how does the recalled memory block get built?") is None


@pytest.mark.parametrize("content", ["option 2", "yes, ship it", "LGTM", "1", "2", "L2", "go"])
def test_classify_noise_short_genuine_reply_is_kept(content: str):
    """DELIBERATE: there is NO global length floor. These one-to-two-token replies are the
    approval and autonomy-level decisions that coding workflows run on (such replies recur
    in practice) — every one of them is SHORTER
    than the noise fragment the memory-meta floor targets, so any character floor able to
    catch that fragment would delete the most valuable rows in the corpus. That floor is
    therefore scoped to memory-meta subject matter, never applied to content generally."""
    assert classify_noise(content) is None


# ─── classify_noise: priority order ────────────────────────────────────────────


def test_classify_noise_priority_self_digest_wins_over_agentmemory_block():
    """A paired <digest> inside an ```xml fence trips BOTH _is_self_digest and
    _AGENTMEMORY_FENCE_RE; the earlier gate must win. Binding, not tautological: the first
    assertion proves the later gate does fire on this fence shape on its own, so swapping
    the two checks in classify_noise would flip the second assertion."""
    assert classify_noise("```xml\n<digest>\n<title>still streaming") == "agentmemory_block"
    assert classify_noise("```xml\n<digest>\n<title>x</title>\n</digest>\n```") == "self_digest"


def test_classify_noise_memory_meta_cannot_co_occur_with_another_gate():
    """memory_meta is mutually exclusive with every other gate BY CONSTRUCTION: its
    domination check requires that no alphabetic word survives removal of the subject
    phrase, and any other gate's signal is itself residual content. So a priority test on
    memory_meta cannot be non-tautological — there is no input that trips both. Asserted
    directly here (the ordering property is covered by the pair above instead)."""
    combined = "The recalled memory is\n<digest>\n<title>x</title>\n</digest>"
    assert classify_noise("The recalled memory is") == "memory_meta"
    assert _is_memory_meta(combined) is False
    assert classify_noise(combined) == "self_digest"


def test_classify_noise_benchmark_token_inside_a_verdict_is_kept():
    """A benchmark TOKEN with no benchmark structural signal must not be swallowed by the
    benchmark gate. With the verdict arm gone there is no later gate to fall through to
    either, so the row stays captured."""
    content = "The recalled memory covers longmemeval — no further search needed."
    assert classify_noise(content) is None


# ─── classify_noise: baseline sanity ────────────────────────────────────────────


def test_classify_noise_none_for_real_conversation_text():
    assert classify_noise("hello, can you help me refactor this function?") is None


# ─── classify_client_utility ───────────────────────────────────────────────────

# Hardcoded copies of the 16 pinned literals, taken from the original source's own tables,
# never from the module under
# test: a typo or a dropped em dash in the shipped table must fail here, not pass tautologically.
_PINNED_SIDE_REQUEST = (
    "Describe your most recent action in 3-5 words",
    "CRITICAL: Respond with TEXT ONLY. Do NOT call an",
    "The user stepped away and is coming back",
    "[SUGGESTION MODE: Suggest what the user might naturally type next into Claude Code.]",
    "Perform a web search for the query:",
    "Web page content:\n---\n",
    "Stage 1 does NOT apply user intent or ALLOW exceptions",
    "Review the classification process and follow it carefully",
    "Err on the side of blocking. Your ENTIRE response MUST begin with <block>",
    "Err on the side of blocking. Stage 1 does NOT apply user intent or ALLOW exceptions",
)
_PINNED_HARNESS_TURN = (
    "The previous response failed to produce a valid tool call",
    "[Your previous response had no visible output",
    "Output token limit hit. Resume directly \u2014 no apology, no recap of what you were doing.",
    "The coordinator sent a message while you were working:\n",
    'Another Claude session sent a message while you were working:\n<agent-message from="',
    "This session is being continued from a previous conversation that ran out of context.",
)
_ALL_LITERALS = [
    *[(lit, "side_request") for lit in _PINNED_SIDE_REQUEST],
    *[(lit, "harness_turn") for lit in _PINNED_HARNESS_TURN],
]
_REMINDER = "<system-reminder>\nplumbing\n</system-reminder>"


def _user(content):
    return {"messages": [{"role": "user", "content": content}]}


def test_the_shipped_literal_tables_equal_the_hardcoded_pinned_strings_exactly():
    assert _SIDE_REQUEST_LITERALS == _PINNED_SIDE_REQUEST
    assert _HARNESS_TURN_LITERALS == _PINNED_HARNESS_TURN
    literals = [lit for lit, _ in _ALL_LITERALS]
    assert len(literals) == 16 and len(set(literals)) == 16


def test_the_pinned_copies_keep_the_characters_a_typo_would_change():
    assert "\u2014" in _PINNED_HARNESS_TURN[2] and "3-5" in _PINNED_SIDE_REQUEST[0]
    assert _PINNED_SIDE_REQUEST[5].endswith("\n---\n")
    assert _PINNED_HARNESS_TURN[3].endswith(":\n")


@pytest.mark.parametrize(("literal", "expected"), _ALL_LITERALS)
def test_each_literal_classifies_as_its_own_class_with_trailing_content(literal, expected):
    assert classify_client_utility(_user(literal + " and then some real text")) == expected


@pytest.mark.parametrize(("literal", "expected"), _ALL_LITERALS)
def test_each_literal_classifies_when_it_is_the_whole_stripped_message(literal, expected):
    """Equality-after-trailing-newline: strip_injected_context's own .strip() removed the
    literal's bare trailing newline (an empty WebFetch page / empty coordinator relay)."""
    assert classify_client_utility(_user(literal.rstrip())) == expected
    assert classify_client_utility(_user(literal)) == expected


@pytest.mark.parametrize(("literal", "expected"), _ALL_LITERALS)
def test_each_literal_classifies_in_a_block_list_content(literal, expected):
    assert classify_client_utility(_user([{"type": "text", "text": literal + "x"}])) == expected


@pytest.mark.parametrize("literal", [lit for lit, _ in _ALL_LITERALS])
def test_a_literal_quoted_mid_text_is_never_a_match(literal):
    quoted = f'My notes say the client sends "{literal}" sometimes; what does that mean?'
    assert classify_client_utility(_user(quoted)) is None
    assert classify_client_utility(_user("Intro sentence. " + literal)) is None


@pytest.mark.parametrize("literal", [lit for lit, _ in _ALL_LITERALS])
def test_a_proper_prefix_of_a_literal_is_not_a_match(literal):
    assert classify_client_utility(_user(literal.rstrip()[:-3])) is None


def test_the_auto_mode_classifier_is_a_side_request_after_a_long_transcript():
    """The classifier prompt closes a long transcript block, so the literal opens the LAST
    text block and a real earlier block does not hide it."""
    blocks = [
        {"type": "text", "text": "real conversation history " * 200},
        {"type": "text", "text": f"{_PINNED_SIDE_REQUEST[8]}\n"},
    ]
    assert classify_client_utility(_user(blocks)) == "side_request"


@pytest.mark.parametrize(
    "near_miss",
    [
        "Err on the side of blocking.",
        "Err on the side of caution. Stage 1 does NOT apply user intent or ALLOW exceptions",
        "stage 1 does not apply user intent or allow exceptions",
        "Review the classification process",
    ],
)
def test_a_near_miss_of_a_classifier_literal_is_not_a_side_request(near_miss):
    assert classify_client_utility(_user(near_miss)) is None


def test_a_literal_in_an_earlier_user_message_is_ignored():
    body = {
        "messages": [
            {"role": "user", "content": _PINNED_SIDE_REQUEST[0]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "A real question about the repo"},
        ]
    }
    assert classify_client_utility(body) is None


def test_only_the_final_user_message_decides_even_after_an_assistant_turn():
    body = {
        "messages": [
            {"role": "user", "content": "A real question"},
            {"role": "assistant", "content": _PINNED_SIDE_REQUEST[0]},
            {"role": "user", "content": _PINNED_HARNESS_TURN[0]},
        ]
    }
    assert classify_client_utility(body) == "harness_turn"


def test_the_literal_must_open_the_last_text_block_not_the_joined_blocks():
    """A real earlier block followed by the literal as its OWN last block matches; the same
    literal followed by a later real block does not (the last block is what is anchored)."""
    appended = [
        {"type": "text", "text": "real conversation history"},
        {"type": "text", "text": _PINNED_SIDE_REQUEST[2]},
    ]
    assert classify_client_utility(_user(appended)) == "side_request"
    followed = [
        {"type": "text", "text": _PINNED_SIDE_REQUEST[2]},
        {"type": "text", "text": "real text after it"},
    ]
    assert classify_client_utility(_user(followed)) is None


def test_a_trailing_non_text_block_does_not_hide_the_last_text_block():
    blocks = [
        {"type": "text", "text": _PINNED_HARNESS_TURN[1]},
        {"type": "tool_result", "tool_use_id": "t", "content": "x"},
    ]
    assert classify_client_utility(_user(blocks)) == "harness_turn"


def test_injected_context_is_stripped_before_the_start_anchor():
    assert classify_client_utility(_user(f"{_REMINDER}\n{_PINNED_SIDE_REQUEST[1]} x")) == (
        "side_request"
    )
    only_reminder = [{"type": "text", "text": f"{_REMINDER}"}]
    assert classify_client_utility(_user(only_reminder)) is None


@pytest.mark.parametrize(
    "body",
    [
        None,
        {},
        {"messages": "nope"},
        {"messages": []},
        {"messages": [{"role": "assistant", "content": _PINNED_SIDE_REQUEST[0]}]},
        {"messages": ["not-a-dict"]},
        _user(""),
        _user(None),
        _user([{"type": "image"}]),
        _user([{"type": "text", "text": 5}]),
    ],
)
def test_unusable_bodies_classify_as_none(body):
    assert classify_client_utility(body) is None


def test_the_classifier_is_heuristic_not_a_privacy_exemption_for_classify_noise():
    """classify_noise and strip_injected_context are untouched: a utility literal is NOT noise
    by itself, and ordinary plumbing is still noise regardless of the utility classifier."""
    assert classify_noise(_PINNED_SIDE_REQUEST[0]) is None
    assert strip_injected_context(f"{_REMINDER} kept") == "kept"
    assert classify_noise("digest this session: x") == "self_digest"
    assert classify_client_utility(_user("digest this session: x")) is None


def test_client_utility_prompts_export_is_the_first_two_side_request_literals():
    assert CLIENT_UTILITY_PROMPTS == (
        ("claude-code", "Describe your most recent action in 3-5 words"),
        ("claude-code", "CRITICAL: Respond with TEXT ONLY. Do NOT call an"),
    )
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in CLIENT_UTILITY_PROMPTS)


def test_empty_webfetch_and_relay_literals_keep_their_trailing_newline_in_the_table():
    assert "Web page content:\n---\n" in _SIDE_REQUEST_LITERALS
    assert "The coordinator sent a message while you were working:\n" in _HARNESS_TURN_LITERALS
    assert classify_client_utility(_user("Web page content:\n---")) == "side_request"


# ─── strip_injected_context: tag blocks ────────────────────────────────────────


def test_strip_injected_context_removes_a_single_well_formed_reminder_block():
    assert strip_injected_context("before <system-reminder>x\ny</system-reminder> after") == (
        "before  after"
    )


def test_strip_injected_context_removes_each_of_several_reminder_blocks():
    text = "a<system-reminder>1</system-reminder>b<system-reminder>2</system-reminder>c"
    assert strip_injected_context(text) == "abc"


def test_strip_injected_context_nested_reminder_lookalike_ends_at_the_first_closing_tag():
    text = "<system-reminder>a<system-reminder>b</system-reminder>c</system-reminder>d"
    assert strip_injected_context(text) == "c</system-reminder>d"


def test_strip_injected_context_leaves_an_unclosed_reminder_tag_alone():
    text = "keep <system-reminder> this text"
    assert strip_injected_context(text) == text


def test_strip_injected_context_removes_a_closed_block_after_many_unclosed_openers():
    openers = "<system-reminder>" * 5_000
    assert strip_injected_context(f"{openers}x</system-reminder>tail") == "tail"


def test_strip_injected_context_removes_only_the_closed_pairs_among_unclosed_openers():
    text = "<system-reminder>a</system-reminder> keep <system-reminder>b"
    assert strip_injected_context(text) == "keep <system-reminder>b"


def test_strip_injected_context_removes_task_notification_blocks_with_attributes_and_case():
    text = 'a<task-notification id="1">x</task-notification >b<TASK-NOTIFICATION>y</Task-Notification>c'
    assert strip_injected_context(text) == "abc"


def test_strip_injected_context_task_notification_tag_needs_its_own_closing_angle():
    assert strip_injected_context("<task-notificationx>y</task-notification>") == (
        "<task-notificationx>y</task-notification>"
    )
    text = "<task-notification a=1 </task-notification>"
    assert strip_injected_context(text) == "<task-notification a=1 </task-notification>"


def test_strip_injected_context_nested_task_notification_ends_at_the_first_closing_tag():
    text = "<task-notification>a<task-notification>b</task-notification>c</task-notification>d"
    assert strip_injected_context(text) == "c</task-notification>d"


def test_strip_injected_context_closed_task_notification_after_many_unclosed_openers():
    openers = "<task-notification>" * 5_000
    assert strip_injected_context(f"{openers}x</task-notification>tail") == "tail"


def test_strip_injected_context_leaves_an_unclosed_claude_md_block_alone():
    text = "# claudeMd\nrules\n# currentDate\nno date stamp here"
    assert strip_injected_context(text) == text


def test_strip_injected_context_system_notification_header_stops_at_a_newline():
    text = (
        "[SYSTEM NOTIFICATION - X\n]\n"
        "This is an automated background-task event, NOT a message from the user."
    )
    assert strip_injected_context(text) == text.strip()


# ─── linear time on hostile input ──────────────────────────────────────────────
# Every scan that sees prompt text must stay linear. A lazy ``.*?`` pattern rescans the rest
# of the text from every unclosed opening tag, so the time would grow with the square of the size.
# Each check compares the CPU time of a small and a large input. No wall-clock bound is used.
#
# Each call sets ``fast_is_linear``: on 200,000 characters, a rescan from each opening tag, one
# at least each 25 characters, or a backtrack over a run takes at least 8 * 10^8 character steps.
# That work cannot stay under the floor.

_SMALL_SIZE = 50_000
_LARGE_SIZE = _SMALL_SIZE * cpu_ratio.SCALE


def _repeated(unit: str, size: int) -> str:
    return (unit * (size // len(unit) + 1))[:size]


_SYSTEM_NOTIFICATION_HEAD = (
    "[SYSTEM NOTIFICATION x] This is an automated background-task event, NOT a message from "
    "the user."
)

_ANCHORED_PATTERNS = frozenset({"_SYSTEM_NOTIFICATION_BODY_RE"})

_HOSTILE_UNITS = (
    "<system-reminder>",
    "<task-notification>",
    "<task-notification ",
    "# claudeMd\n# currentDate\n",
    "[SYSTEM NOTIFICATION ",
    "[SYSTEM NOTIFICATION x] ",
    "<digest>",
    "<entities>",
    "<summary>",
    "consolidate these ",
    "Timestamp: 2020-01-01T",
    "eval.",
    "a/eval",
    " ",
    "\n",
)


_HOSTILE_TEXTS: tuple[Callable[[int], str], ...] = (
    *(partial(_repeated, unit) for unit in _HOSTILE_UNITS),
    lambda size: "locomo " + _repeated("eval.", size),
    lambda size: "locomo " + _repeated("eval/x-", size),
    lambda size: "<digest>" + " " * size,
    lambda size: "<entities " + "\n" * size,
    lambda size: "[SYSTEM NOTIFICATION x]" + " " * size,
    lambda size: _SYSTEM_NOTIFICATION_HEAD + " " * size + "x",
)
_HOSTILE_CASES = [
    pytest.param(build, id=f"{index}-{build(60)[:24]!r}")
    for index, build in enumerate(_HOSTILE_TEXTS)
]


def _module_scans() -> dict[str, Callable[[str], object]]:
    scans: dict[str, Callable[[str], object]] = {}
    for name, value in vars(content_filters).items():
        if isinstance(value, re.Pattern):
            scans[name] = value.match if name in _ANCHORED_PATTERNS else value.search
        elif isinstance(value, tuple) and value and all(isinstance(p, re.Pattern) for p in value):
            scans[f"{name}[span]"] = lambda text, stages=value: content_filters._find_staged_span(
                text, stages
            )
            scans[f"{name}[remove]"] = lambda text, stages=value: (
                content_filters._remove_staged_spans(text, stages)
            )
    scans["_find_system_notification"] = lambda text: content_filters._find_system_notification(
        text, 0
    )
    scans["_has_eval_module_path"] = content_filters._has_eval_module_path
    scans["_is_self_digest"] = content_filters._is_self_digest
    scans["_is_agentmemory_trace"] = content_filters._is_agentmemory_trace
    return scans


@pytest.mark.parametrize("unit", ["<system-reminder>", "<task-notification>"])
def test_strip_injected_context_unclosed_tags_run_in_linear_time(unit: str):
    build = partial(_repeated, unit)
    cpu_ratio.assert_grows_linearly(build, _SMALL_SIZE, strip_injected_context, fast_is_linear=True)
    for text in (build(_SMALL_SIZE), build(_LARGE_SIZE)):
        assert strip_injected_context(text) == text.strip()


@pytest.mark.parametrize("unit", ["<system-reminder>", "<task-notification>"])
def test_strip_injected_context_closed_block_after_unclosed_openers_runs_in_linear_time(unit: str):
    closer = unit.replace("<", "</", 1)

    def build(size: int) -> str:
        return _repeated(unit, size) + "x" + closer + "tail"

    cpu_ratio.assert_grows_linearly(build, _SMALL_SIZE, strip_injected_context, fast_is_linear=True)
    for size in (_SMALL_SIZE, _LARGE_SIZE):
        assert strip_injected_context(build(size)) == "tail"


@pytest.mark.parametrize("build", _HOSTILE_CASES)
def test_the_content_filter_entry_points_run_in_linear_time_on_hostile_text(
    build: Callable[[int], str],
):
    entry_points: dict[str, Callable[[str], object]] = {
        "strip_injected_context": strip_injected_context,
        "classify_noise": classify_noise,
        "classify_client_utility": lambda text: classify_client_utility(_user(text)),
    }
    cached = lru_cache(maxsize=None)(build)
    for name, scan in entry_points.items():
        cpu_ratio.assert_grows_linearly(cached, _SMALL_SIZE, scan, f"{name}:", fast_is_linear=True)


@pytest.mark.parametrize("build", _HOSTILE_CASES)
def test_every_module_scan_runs_in_linear_time_on_hostile_text(build: Callable[[int], str]):
    scans = _module_scans()
    assert {"_has_eval_module_path", "_SYSTEM_REMINDER_STAGES[remove]"} <= scans.keys()
    assert len(scans) >= 30
    cached = lru_cache(maxsize=None)(build)
    growths = {
        name: cpu_ratio.measure(cached, _SMALL_SIZE, scan, fast_is_linear=True)
        for name, scan in scans.items()
    }
    assert not {name: str(growth) for name, growth in growths.items() if not growth.linear}


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("locomo see run_eval.py now", "benchmark"),
        ("locomo see eval.json then x.py", None),
        ("locomo eval./x.py", "benchmark"),
        ("locomo xeval.pyz", None),
        ("locomo EVAL.PY", "benchmark"),
    ],
)
def test_classify_noise_eval_module_path_keeps_its_meaning(content: str, expected: str | None):
    assert classify_noise(content) == expected
