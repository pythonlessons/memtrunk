"""Content-noise classification for session-content capture.

Pure pattern-matching helpers applied BEFORE a session_content row is built, so
plumbing/dataset text never becomes a captured row — and is therefore never later
enriched/embedded into a recall-eligible session_memory row (see memory/ingestion/enrichment.py,
which this module deliberately does NOT touch: skipping capture here is the correct
seam — skipping enrichment instead would strand rows against a permanent backlog).

Two concerns:

- ``strip_injected_context`` removes harness-injected plumbing (system-reminder
  spans, the auto-injected claudeMd dump, and background-task notifications — which
  arrive UNWRAPPED by any reminder span and so would otherwise survive as ordinary
  ``user`` rows) from otherwise-real message text, returning whatever residual real
  text is left.
- ``classify_noise`` recognizes messages that ARE plumbing/dataset material
  end-to-end: MCP entity/consolidation/observation dumps of the open-source agentmemory
  project, proxied
  through MemTrunk (external traffic — no in-repo source of truth for their exact
  prompt wording, so those anchors are deliberately narrow structural markers
  rather than loose keyword matches), the agentmemory PLUGIN's own proxied LLM
  traffic (hook-observation payloads, consolidation compress-prompts and their
  partial-summaries preamble, and paired summary/narrative blocks — same
  external-traffic caveat), MemTrunk's own digest-loopback signature
  (memory/ingestion/summarizer.py's ApiSummarizer calls back into THIS instance's
  /v1/messages, so its own system/user/assistant turns would otherwise get
  captured as if they were a real conversation), long-term-memory benchmark/eval
  dataset material, and truncated clauses that name the injected
  ``<recalled_memory>`` block and carry no predicate at all ("The recalled memory
  is" — capturing those makes recall self-reinforcing, since a later question about
  memory then retrieves past commentary about memory).

Every category is gated on a distinctive STRUCTURAL signal that may appear
ANYWHERE in the (already-stripped) content — paired ``<entities>…</entities>``
tags, a ```` ```xml ```` fence wrapping an ``<entity`` child, an exact multi-word
agentmemory prompt phrase, a parenthesized observation count, or a paired
``<digest>`` block — never a bare keyword-anywhere match. The dumps routinely
arrive embedded after a prose preamble (not at offset 0), so the earlier
start-anchoring silently missed them; matching anywhere fixes that while the
structural gate keeps it conservative. A real message that merely mentions
"consolidate", quotes a lone ``<entities>`` tag or a small ``<entity …>``
snippet in prose, or names a benchmark in passing carries no such structural
signal and must never be classified as noise.

Two of the gates match ordinary prose rather than machine output, so their structural
signal IS a DOMINATION check (the ``_dominated_by_benchmark_token`` template: remove
every signal match, then require that no alphabetic word survives) plus a length cap:
``benchmark`` (a benchmark token AND a metric dump, an eval module path, or domination)
and ``memory_meta`` (domination alone). A message that discusses the same subject at any
length keeps residual content and is therefore never classified — which also makes
``memory_meta`` mutually exclusive with every other gate, since any other gate's signal
is itself residual content.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

# ─── staged span search ───────────────────────────────────────────────────────
# A span is a chain of stage patterns, each searched from the end of the one before. This
# gives the same leftmost span as the lazy chain ``a.*?b.*?c`` and costs one pass over the
# text. A lazy ``.*?`` regex rescans the rest of the text from every unclosed opening tag,
# which is quadratic (or worse) on hostile or accidental large input. Once one stage fails
# from some position, every later start fails too, so the search stops at the first failure.
_Stages = tuple[re.Pattern[str], ...]

_ANGLE_CLOSE_RE = re.compile(">")


def _find_staged_span(text: str, stages: _Stages, pos: int = 0) -> tuple[int, int] | None:
    """Leftmost ``(start, end)`` that *stages* match in order at or after *pos*, else None."""
    if (first := stages[0].search(text, pos)) is None:
        return None
    end = first.end()
    for stage in stages[1:]:
        if (found := stage.search(text, end)) is None:
            return None
        end = found.end()
    return first.start(), end


def _has_staged_span(text: str, stages: _Stages) -> bool:
    return _find_staged_span(text, stages) is not None


def _remove_spans(text: str, find: Callable[[str, int], tuple[int, int] | None]) -> str:
    """*text* with every non-overlapping span that *find* reports removed, left to right."""
    kept: list[str] = []
    pos = 0
    while (span := find(text, pos)) is not None:
        kept.append(text[pos : span[0]])
        pos = span[1]
    if not kept:
        return text
    kept.append(text[pos:])
    return "".join(kept)


def _remove_staged_spans(text: str, stages: _Stages) -> str:
    return _remove_spans(text, lambda source, pos: _find_staged_span(source, stages, pos))


# ─── injected-context stripping ───────────────────────────────────────────────

# <system-reminder>...</system-reminder> spans (harness-injected context wrapped
# around real turns). The closing tag is the first one after the opening tag, so
# back-to-back reminders don't merge into one span across real text between them. An
# opening tag with no closing tag removes nothing.
_SYSTEM_REMINDER_STAGES: _Stages = (
    re.compile(re.escape("<system-reminder>")),
    re.compile(re.escape("</system-reminder>")),
)

# The auto-injected "# claudeMd" dump (this harness's project-instructions bundle)
# always pairs with a "# currentDate\nToday's date is YYYY-MM-DD." marker right
# after it (observed harness structure) — anchor the end there, through the date
# stamp, rather than at the next markdown heading: the dumped CLAUDE.md content
# itself routinely contains top-level "# " headings, so a next-heading cutoff
# would truncate the strip mid-dump and leak the rest into the "residual real
# text". If the paired marker is absent this simply does not match (no strip) —
# under-stripping an edge case is the safe failure mode, not consuming real
# trailing text out to end-of-string.
_CLAUDE_MD_STAGES: _Stages = (
    re.compile(r"# claudeMd\b"),
    re.compile(r"# currentDate\b"),
    re.compile(r"Today's date is \d{4}-\d{2}-\d{2}\."),
)

# Background-task notifications arrive UNWRAPPED — no <system-reminder> span around them —
# so they survive as ordinary `user` rows. Two independent paired-marker shapes, each
# requiring BOTH halves, exactly as _CLAUDE_MD_STAGES reasons:
#
# - The payload: a PAIRED <task-notification>…</task-notification> block. Prose discussing
#   the mechanism normally writes a lone `<task-notification>` in backticks with no closing
#   tag, so the pairing requirement separates the two. A paired span marks a notification
#   payload, and a lone opening tag in prose is quoted discussion. Prose that quotes BOTH tags
#   outside a paired span is rare, but the requirement is not a guarantee in principle:
#   prose quoting BOTH tags in one sentence would lose the text between
#   them. Same latent over-strip _SYSTEM_REMINDER_STAGES carries, accepted on the same terms: the
#   row is still captured either way.
# - Its optional "[SYSTEM NOTIFICATION …]" preamble, anchored through the harness's exact
#   boilerplate rather than through the bracket marker alone. Over the same corpus the marker
#   heads a REAL notification in most of the rows that carry it, against far fewer rows
#   quoting it in prose.
#   So the preamble is a common shape worth stripping, not a rare-shape hedge. What rules out
#   anchoring the span on the boilerplate's closing words ("must NOT be treated as approval
#   or consent") is that some of those prose rows reproduce them: a marker-to-closing-words
#   span would eat whole real sentences. Each boilerplate sentence is instead matched as its
#   own exact phrase, OPTIONAL and bounded to the next period without crossing a newline: a
#   reworded or absent sentence leaves that sentence behind (under-strip) instead of
#   consuming real trailing text. (The prose count drifts upward as sessions discussing this
#   filter are themselves transcribed.)
_TASK_NOTIFICATION_STAGES: _Stages = (
    re.compile(r"<task-notification\b", re.I),
    _ANGLE_CLOSE_RE,
    re.compile(r"</task-notification\s*>", re.I),
)
_SYSTEM_NOTIFICATION_HEAD_RE = re.compile(r"\[SYSTEM NOTIFICATION\b")
_SYSTEM_NOTIFICATION_HEAD_END_RE = re.compile(r"[\]\n]")
_SYSTEM_NOTIFICATION_BODY_RE = re.compile(
    r"\s*This is an automated background-task event, NOT a message from the user\."
    r"(?:\s*Do NOT interpret this as user acknowledgement[^.\n]*\.)?"
    r"(?:\s*No human input has been received[^.\n]*\.)?"
    r"(?:\s*Any statement that the user said[^.\n]*\.)?"
)


def _find_system_notification(text: str, pos: int) -> tuple[int, int] | None:
    """Leftmost ``[SYSTEM NOTIFICATION …]`` header plus boilerplate at or after *pos*.

    The header runs to the first ``]`` on its line. Every opening marker before that
    ``]`` or newline shares it, so after a failure the search resumes behind it.
    """
    while head := _SYSTEM_NOTIFICATION_HEAD_RE.search(text, pos):
        if (head_end := _SYSTEM_NOTIFICATION_HEAD_END_RE.search(text, head.end())) is None:
            return None
        pos = head_end.end()
        if head_end.group() == "]" and (body := _SYSTEM_NOTIFICATION_BODY_RE.match(text, pos)):
            return head.start(), body.end()
    return None


def strip_injected_context(text: str) -> str:
    """Remove harness-injected plumbing spans, returning the residual real text.

    Every step is linear in the length of *text*.
    """
    stripped = _remove_staged_spans(text, _SYSTEM_REMINDER_STAGES)
    stripped = _remove_staged_spans(stripped, _CLAUDE_MD_STAGES)
    stripped = _remove_spans(stripped, _find_system_notification)
    stripped = _remove_staged_spans(stripped, _TASK_NOTIFICATION_STAGES)
    return stripped.strip()


# ─── noise categories ─────────────────────────────────────────────────────────
# entity_xml / consolidation / observations: agentmemory MCP conventions observed
# proxied through MemTrunk (external traffic, not MemTrunk's own code) — there is
# no in-repo source of truth for their exact prompt wording, so each is gated on a
# distinctive STRUCTURAL marker matched ANYWHERE in the content (the real dumps
# routinely arrive embedded after a prose preamble, not at offset 0), never a bare
# keyword-anywhere match.

# entity_xml — a PAIRED <entities>…</entities> wrapper (BOTH tags present), OR a
# ```xml fence whose body carries an <entity>/<entities> child. A lone <entities>
# opening tag or a small quoted <entity …> snippet in prose has neither signal.
_ENTITIES_BLOCK_STAGES: _Stages = (
    re.compile(r"<entities\b", re.I),
    _ANGLE_CLOSE_RE,
    re.compile(r"</entities\s*>", re.I),
)
_ENTITY_FENCE_RE = re.compile(r"```xml\b[^`]*<entit(?:y|ies)\b", re.I)
# agentmemory_block — a ```xml fence IMMEDIATELY wrapping an agentmemory
# observation/insights/summary/digest tag (whitespace only in between — unlike
# entity_xml's looser fence). A paired <digest>…</digest> is caught earlier by
# _is_self_digest as self_digest; this only trips an unpaired fenced digest.
_AGENTMEMORY_FENCE_RE = re.compile(r"```xml\b\s*<(?:observation|insights|summary|digest)\b", re.I)

# agentmemory_trace — the agentmemory PLUGIN's own proxied LLM traffic (distinct
# from the agentmemory MCP dumps above): a hook-observation payload (an ISO
# Timestamp: line immediately followed by a Hook: event — CASE-SENSITIVE, the
# plugin emits both capitalized, so lowercase prose never trips it), the
# consolidation pipeline's compress-prompt imperative, its partial-summaries
# preamble, or a paired <summary>…<narrative> block (unlike Claude's own
# <analysis>+<summary> compaction summaries, which never pair with <narrative>).
_AM_TRACE_HOOK_RE = re.compile(
    r"Timestamp:\s*\d{4}-\d{2}-\d{2}T[\d:.]+(?:Z|[+-]\d{2}:?\d{2})?\s+Hook:\s*\w+"
)
_AM_TRACE_COMPRESS_RE = re.compile(r"compress memory from tool[- ]usage observations", re.I)
_AM_TRACE_PARTIAL_SUMMARIES_RE = re.compile(r"Partial summaries\s*\(\s*\d+\s+chunks?\b", re.I)
_AM_TRACE_SUMMARY_BLOCK_STAGES: _Stages = (
    re.compile(r"<summary\b", re.I),
    _ANGLE_CLOSE_RE,
    re.compile(r"<narrative\b", re.I),
    _ANGLE_CLOSE_RE,
)

# consolidation — the agentmemory prompt's exact imperative "consolidate these
# [N] episodic memories". Prose like "consolidation OF episodic memories" lacks
# the "these" imperative and does not match.
_CONSOLIDATION_RE = re.compile(r"consolidate\s+these\b.{0,40}?\bepisodic\s+memories\b", re.I)
# observations — the agentmemory session-observation header "Session observations
# (<N> total)" (a bare "(<N>)" count is also accepted, matching older shapes).
_OBSERVATIONS_RE = re.compile(r"session observations\s*\(\s*\d+(?:\s+total)?\s*\)", re.I)

# MemTrunk's OWN digest-loopback (memory/ingestion/summarizer.py ApiSummarizer.digest_session):
# the outgoing user prompt always starts "Digest this session:", the system prompt
# always starts "You are a memory consolidation engine", and the assistant's raw
# completion is the <digest> XML the prompt demands — all three would
# be captured as if they were a real conversation turn if this loopback call is
# itself proxied through a route with session-content capture enabled. Defensive:
# guards against MemTrunk consuming its own summarization traffic as "content".
_SELF_DIGEST_PHRASE_RE = re.compile(
    r"digest this session:|you are a memory consolidation engine", re.I
)
_SELF_DIGEST_BLOCK_STAGES: _Stages = (
    re.compile(r"<digest\b", re.I),
    _ANGLE_CLOSE_RE,
    re.compile(r"</digest\s*>", re.I),
)

# Benchmark/eval dataset material — gated on a TOKEN (a known long-term-memory
# benchmark/eval identifier) AND a structural signal; never a bare keyword match,
# so a casual sentence that just names a benchmark is never caught (see
# _dominated_by_benchmark_token for the "how does longmemeval score retrieval?"
# guard). Lookaround (not \b) on the token boundaries: these compound names
# commonly sit inside snake_case filenames/module paths (e.g. "longmemeval_v2",
# "retrieval_eval/"), where a plain \b would fail because underscore is a \w char.
_BENCHMARK_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])(?:longmemeval|locomo|retrieval_eval)(?![A-Za-z])", re.I
)
_METRIC_DUMP_RE = re.compile(r"\b(?:recall_any|mrr|ndcg)@?\d*\s*[:=]\s*[\d.]", re.I)
_PATH_RUN_RE = re.compile(r"[\w./-]+")
_EVAL_WORD_RE = re.compile(r"eval", re.I)
_PY_SUFFIX_RE = re.compile(r"\.py\b", re.I)
_WORD_RE = re.compile(r"[A-Za-z]+")
_BENCHMARK_DOMINATED_MAX_LEN = 80


def _dominated_by_benchmark_token(stripped: str) -> bool:
    """True when *stripped* is little more than a bare token/label/path drop:
    short, and no OTHER alphabetic word survives once every benchmark-token
    match is removed. Guards e.g. "how does longmemeval score retrieval?" —
    residual words ("how", "does", "score", "retrieval") remain -> not dominated.
    """
    if len(stripped) > _BENCHMARK_DOMINATED_MAX_LEN:
        return False
    residual = _BENCHMARK_TOKEN_RE.sub("", stripped)
    return _WORD_RE.search(residual) is None


def _has_eval_module_path(text: str) -> bool:
    """True when a run of path characters holds ``eval`` and, after it, a ``.py`` suffix.

    The leftmost ``eval`` leaves the most room for the suffix, so one pass over each run is
    enough. One regex over the run is cubic on input like ``eval.eval.``.
    """
    return any(
        (word := _EVAL_WORD_RE.search(text, run.start(), run.end())) is not None
        and _PY_SUFFIX_RE.search(text, word.end(), run.end()) is not None
        for run in _PATH_RUN_RE.finditer(text)
    )


def _is_benchmark_material(stripped: str) -> bool:
    """Benchmark token present AND (a metric-dump line, an eval-module file path,
    or the content being little more than a bare token/label) — see module docstring."""
    if not _BENCHMARK_TOKEN_RE.search(stripped):
        return False
    return bool(
        _METRIC_DUMP_RE.search(stripped)
        or _has_eval_module_path(stripped)
        or _dominated_by_benchmark_token(stripped)
    )


# memory_meta — a turn that is a truncated clause naming the injected <recalled_memory>
# block with no predicate at all ("The recalled memory is", "Recalled memory:"). It carries
# nothing durable, and capturing it makes recall self-reinforcing — a later question about
# memory retrieves past commentary about memory instead of content.
#
# The subject phrase with its article/copula, and nothing else: removing that phrase must
# leave no alphabetic word at all (the _dominated_by_benchmark_token template). The
# domination check IS the whole structural signal here, which is what keeps the gate off
# the shapes that share the subject and must survive — a verdict ON the block ("The
# recalled memory covers this — no further search needed."), design discussion of the
# injection machinery, a question about it, and any sentence that pairs a remark about
# recall with a durable fact. Every one of those keeps residual words.
#
# Deliberately NOT extended to verdicts ON the block. Verdict wording is ordinary prose,
# and a domination check at SENTENCE granularity cannot separate "The recalled memory
# covers this." (drop) from "The recalled memory covers this and the migration head is
# <revision id> with pool size ten" (keep): both are one sentence carrying the subject, so
# both reduce to an empty residual and the effective gate collapses to subject + keyword +
# a length cap, with no structural component at all. Such an arm would drop few rows, and it
# would also destroy every one-sentence verdict that carries a durable fact under the cap. A
# verdict turn is left captured instead.
#
# Length cap set just above the longest such fragment ("the recalled memory block", 25
# chars); the domination check is the real gate.
_MEMORY_META_FRAGMENT_RE = re.compile(
    r"(?:the\s+)?recalled[ _-]memor(?:y|ies)(?:\s+(?:is|are|was|were|block|section))?", re.I
)
_MEMORY_META_FRAGMENT_MAX_LEN = 40


def _is_memory_meta(stripped: str) -> bool:
    """True when *stripped* is the recall-block subject phrase and nothing else — see the
    comment block above.

    The phrase must actually be present: a row carrying no alphabetic word at all (a bare
    "2", the autonomy-level replies this project's workflow runs on) would otherwise
    satisfy the domination check vacuously.
    """
    if len(stripped) > _MEMORY_META_FRAGMENT_MAX_LEN:
        return False
    if not _MEMORY_META_FRAGMENT_RE.search(stripped):
        return False
    return _WORD_RE.search(_MEMORY_META_FRAGMENT_RE.sub("", stripped)) is None


def _is_self_digest(content: str) -> bool:
    return bool(
        _SELF_DIGEST_PHRASE_RE.search(content)
        or _has_staged_span(content, _SELF_DIGEST_BLOCK_STAGES)
    )


def _is_agentmemory_trace(content: str) -> bool:
    """True for the agentmemory plugin's own proxied LLM traffic — a
    hook-observation payload, a consolidation compress-prompt or its
    partial-summaries preamble, or a paired <summary>…<narrative> block."""
    return bool(
        _AM_TRACE_HOOK_RE.search(content)
        or _AM_TRACE_COMPRESS_RE.search(content)
        or _AM_TRACE_PARTIAL_SUMMARIES_RE.search(content)
        or _has_staged_span(content, _AM_TRACE_SUMMARY_BLOCK_STAGES)
    )


def classify_noise(content: str) -> str | None:
    """Category name for whole-message plumbing/dataset content, else None.

    Fixed priority order (a row may trip more than one gate — the dedup logic in
    the cleanup counts it once, under the winner): self-digest, entity-XML, and
    agentmemory-block are the most structurally certain, checked first;
    agentmemory-trace (the agentmemory PLUGIN's own hook/consolidation/summary
    traffic) is checked next; consolidation/observations are the exact
    agentmemory prompt/header shapes; benchmark is the most heuristic (token +
    structural signal); memory-meta is checked last because it is the MOST heuristic of
    all — a domination check plus a length cap over ordinary prose rather than machine
    output. That domination check also makes memory-meta mutually exclusive with every
    earlier gate (another gate's signal is itself residual content), so its position is
    defence in depth rather than a live tie-break.
    Callers apply this to already-stripped content (see strip_injected_context) —
    a message that CONTAINS a full agentmemory structural block classifies here
    even when prose precedes it, while a real message that merely mentions a
    keyword, quotes a lone ``<entities>`` tag or a small ``<entity …>`` snippet, or
    names a benchmark never does: every gate requires the distinctive structural
    signal (paired tags / the exact multi-word phrase / a parenthesized count),
    not a bare keyword-anywhere match.
    """
    if _is_self_digest(content):
        return "self_digest"
    if _has_staged_span(content, _ENTITIES_BLOCK_STAGES) or _ENTITY_FENCE_RE.search(content):
        return "entity_xml"
    if _AGENTMEMORY_FENCE_RE.search(content):
        return "agentmemory_block"
    if _is_agentmemory_trace(content):
        return "agentmemory_trace"
    if _CONSOLIDATION_RE.search(content):
        return "consolidation"
    if _OBSERVATIONS_RE.search(content):
        return "observations"
    if _is_benchmark_material(content):
        return "benchmark"
    if _is_memory_meta(content):
        return "memory_meta"
    return None


# ─── client-utility-prompt classification ─────────────────────────────────────
# A HEURISTIC over the Claude Code client's own utility-request opening strings, not provenance:
# no proof of who sent a turn, and no project-authority, privacy or tenant exemption.
# "side_request" is a fork (status line, compaction, away recap, suggestion mode, auto-mode action
# classifier) or fresh tool sub-request (never a conversation turn: no capture, no fresh recall).
# "harness_turn" is a harness-authored turn inside a real conversation (user row dropped,
# assistant reply kept). Matching is start-anchored on the LAST text block of the FINAL
# user message after strip_injected_context, never "contains". The strings drift with client
# versions, so they live in this one table.
_SIDE_REQUEST_LITERALS: tuple[str, ...] = (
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

_HARNESS_TURN_LITERALS: tuple[str, ...] = (
    "The previous response failed to produce a valid tool call",
    "[Your previous response had no visible output",
    "Output token limit hit. Resume directly — no apology, no recap of what you were doing.",
    "The coordinator sent a message while you were working:\n",
    'Another Claude session sent a message while you were working:\n<agent-message from="',
    "This session is being continued from a previous conversation that ran out of context.",
)

# The two class-A literals an agent-selection denylist would key on.
CLIENT_UTILITY_PROMPTS: tuple[tuple[str, str], ...] = (
    ("claude-code", _SIDE_REQUEST_LITERALS[0]),
    ("claude-code", _SIDE_REQUEST_LITERALS[1]),
)


def _matches_utility_literal(text: str, literals: tuple[str, ...]) -> bool:
    """True if *text* starts with one of *literals*, or IS a literal whose bare trailing
    whitespace strip_injected_context's own ``.strip()`` already removed (an empty WebFetch
    page or an empty coordinator relay). A literal with no trailing whitespace is unaffected:
    its equality branch is a subset of its startswith branch."""
    return any(text.startswith(literal) or text == literal.rstrip() for literal in literals)


def _last_text_block(content: Any) -> str:
    """The LAST text block of a message's ``content`` — deliberately not the joined-all-blocks
    text capture stores: a harness literal is appended as its own block after real
    conversation history, so only the last block is start-anchored against it."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for block in reversed(content):
            if isinstance(block, dict) and isinstance(text := block.get("text"), str):
                return text
    return ""


_SKILL_BODY_PREFIX = "Base directory for this skill: "
_SKILL_TAG_PREFIX = "<command-message>"
_SKILL_TAG_MAX_CHARS = 1024


def _is_skill_load_block(block: Any) -> bool:
    if not (isinstance(block, dict) and isinstance(text := block.get("text"), str)):
        return False
    if text.startswith(_SKILL_BODY_PREFIX):
        return True
    return (
        text.startswith(_SKILL_TAG_PREFIX)
        and len(text) <= _SKILL_TAG_MAX_CHARS
        and "<skill-format>" in text
        and "<command-args>" not in text
    )


def without_skill_load_blocks(content: Any) -> Any:
    """*content* minus the text blocks that Claude Code adds when it loads a skill.

    Two kinds of block go: the body block, which starts with a fixed prefix, and the bare
    ``<skill-format>`` tag block that precedes a preloaded skill. A typed ``/skill args``
    block carries ``<command-args>`` and stays. A block that starts with the body prefix goes
    whole, even when real text follows the prefix. The result is *content* itself when nothing
    goes, so a caller can test ``result is not content``. Each block costs one ``startswith``
    and, for a short tag block, two bounded substring tests. No regex runs over user text.
    """
    if not isinstance(content, list):
        return content
    kept = [block for block in content if not _is_skill_load_block(block)]
    return content if len(kept) == len(content) else kept


def classify_client_utility(body: dict[str, Any] | None) -> str | None:
    """``"side_request"`` | ``"harness_turn"`` | None for the FINAL user message of *body*.

    A message that holds only skill-load blocks and no text of a person is a harness turn.
    """
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list):
        return None
    final_user = next(
        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None
    )
    if final_user is None:
        return None
    content = final_user.get("content")
    kept = without_skill_load_blocks(content)
    if not (text := strip_injected_context(_last_text_block(kept))):
        return (
            "harness_turn"
            if kept is not content
            and not any(
                strip_injected_context(block["text"])
                for block in kept
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            )
            else None
        )
    if _matches_utility_literal(text, _SIDE_REQUEST_LITERALS):
        return "side_request"
    if _matches_utility_literal(text, _HARNESS_TURN_LITERALS):
        return "harness_turn"
    return None


def is_harness_user_turn(role: str | None, content: str | None) -> bool:
    return (
        role == "user"
        and classify_client_utility({"messages": [{"role": "user", "content": content or ""}]})
        is not None
    )
