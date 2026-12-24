"""Summarizer provider seam for tiered consolidation.

Mirrors the embedder/reranker seams in embedder.py: a lazy fail-open singleton behind
``get_summarizer()``, provider chosen by ``memory_summarizer_provider``; unset
resolves to ``api`` when ``MEMORY_SUMMARIZER_API_KEY`` is configured and to degraded
``extractive`` otherwise:

- ``extractive`` — deterministic salience-ranked sentence extraction. Zero
  dependencies, zero spend, same input -> same output (testable without a model).
  Quality floor; the LLM upgrade is the ``api`` provider. Chosen explicitly it is a
  deliberate choice; resolved because nothing else is configured it is DEGRADED
  (``summarizer_degraded()``), which ``/healthz`` and ``memory_status`` warn about.
  Emits summaries and decisions ONLY: it produces NO durable facts or procedures.
  A sentence-shaped regex cannot yield an atomic durable claim — on real
  data the first-person cue fired on every subagent's self-narration, and a large
  share of the semantic tier was the debris.
- ``api`` (the API path) — Anthropic-compatible non-streaming
  ``POST {base_url}/v1/messages`` with ``x-api-key``. ``memory_summarizer_base_url``
  defaults to this MemTrunk instance's own gateway, so the configured caller
  key's budgets/attribution/anomaly-detection govern summarization spend
  (that key is memory-origin, so the call is never captured or recalled); any
  Anthropic-compatible gateway or api.anthropic.com works with the same code.
  NEVER logs the key or content.
- ``fake`` — deterministic in-process double for the pytest suite (no I/O).

All providers additionally expose ``digest_session(turns)``: ONE
structured extraction per idle session returning ``{title, summary,
key_decisions, facts[{text,type,confidence}], entities[{name,type}],
relations[{source,target,type,weight}], procedures}`` — the digest, the typed
project knowledge, and the graph payload in a single LLM call (or a
deterministic approximation for extractive/fake). The ``api`` provider
additionally receive a capped ``<known_facts>`` block in the USER half of their
prompt: the claims already stored for this user, so the model can
skip restating one. Cross-CALL restatement is otherwise invisible to any prompt
rule — a chunked session is digested in several independent calls, so neither
sees the other's output. They also receive an **Observation Date**: the
session's own event date, against which the model resolves relative expressions
("last month", "a week ago") into absolute dates written INTO the fact text —
where, unlike the ``ts`` column, they are reachable by the dense and lexical
recall legs. The extractive/fake providers have no prompt and are unaffected.

All providers expose the same async trio: ``summarize_session(turns)`` (one episodic
digest), ``extract_facts(texts)`` (semantic-tier candidates), and
``extract_procedures(texts)`` (procedural-tier candidates) — the extractive
provider returns an empty list from the latter two. Callers treat any raised
error as "skip this item this tick" — consolidation is fail-open.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from collections.abc import Mapping, Awaitable, Callable
from typing import Any

import httpx

from ..clients.llm_client import (
    UNKNOWN_COST,
    Cost,
    CostBasis,
    LLMAuthRejected,
    LLMBudgetExhausted,
    LLMClient,
    LLMEndpoint,
    LLMError,
    LLMNoGeneration,
    LLMNoGenerationTransient,
    LLMPayloadRejected,
    LLMQuotaExhausted,
    LLMUnavailable,
    LLMUpstreamStatus,
    same_endpoint_url,
)
from ..shared import llm_call_log
from ..shared.llm_vocab import is_plain_claude_model
from ..shared.platform.http import get_http_client, get_single_attempt_client
from ..shared.platform.logs import logger
from ..shared.platform.net_guard import validate_base_url
from ..shared.text_scrub import scrub_for_storage
from ..shared.runtime_config import (
    bool_setting,
    get_settings,
    int_setting,
    optional_int_setting,
    server_settings,
)
from .concepts import extract_concepts
from .digest_coverage import name_uncovered
from .spend_meter import (
    SpendBasis,
    SpendMeter,
    current_simple_meter,
    current_spend_meter,
    provider_usage_cost,
    record as record_simple_spend,
    record_served_model,
    snapshot_rates,
)

# Failures that happen before the upstream generates anything: the attempt is a known zero.
# Any other failed status (a 5xx, an unmarked 400/429) stays unknown on the spend meter.
_REFUSALS = (
    LLMAuthRejected,
    LLMBudgetExhausted,
    LLMQuotaExhausted,
    LLMNoGeneration,
    LLMNoGenerationTransient,
)

# The request never reached a server, so it billed nothing: a known zero too.
_NO_CONNECTION = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"\w+")

_MAX_FACT_CHARS = 300
_MAX_PROCEDURE_CHARS = 500
_API_MAX_TOKENS = 2048
_API_TIMEOUT_S = 60.0
_PROBE_TIMEOUT_S = 12.0

# Oversized-session chunking (API-only server settings; fail-safe defaults so
# a partial/monkeypatched settings dict still resolves). digestMaxTurns caps ONE
# _complete call's transcript (bounded context — the 400-poison guard) and is the map
# step's turn ceiling; digestChunkTurns no longer sizes a chunk (the chunker packs by
# characters) and survives as the live-window turn trigger.
_DIGEST_MAX_TURNS_DEFAULT = 120
_DIGEST_CHUNK_TURNS_DEFAULT = 60
# Chunk digests run concurrently, bounded by this small cap, so wall-clock is ~the
# slowest chunk instead of their serial sum. Kept small on purpose: unbounded
# concurrency would spend the per-user daily budget faster and raise provider
# rate-limit / anomaly-detection pressure with concurrent gateway calls.
_DIGEST_CHUNK_CONCURRENCY = 3
# Caps so a huge session can't produce an unbounded episodic row. _MAX_SUMMARY_CHARS
# bounds BOTH one parsed digest (parse_digest_xml) and the merged one.
_MAX_SUMMARY_CHARS = 6000
_MERGED_DECISIONS_CAP = 40
_MERGED_FACTS_CAP = 100
_MERGED_PROCEDURES_CAP = 40
_MERGED_ENTITIES_CAP = 100
_MERGED_RELATIONS_CAP = 100

# Output-truncation detection + dynamic retry. A digest-task
# call never sends less than this floor, since a truncated digest is far more
# costly to lose than the extra tokens; the truncation retry then doubles
# whatever budget the truncated call actually used, capped at the ceiling.
_DIGEST_MIN_MAX_TOKENS = 4096
_TRUNCATION_RETRY_MAX_TOKENS = 16384

# Progress channel. The caller (item_progress.py's _ItemProgress) hands one of
# these to digest_session and is called back once per COMPLETED unit of work — a
# map-phase chunk digest returning, or the single-call fast path returning — so its
# liveness watchdog can cancel an item for making no progress instead of for taking a
# guessed-too-long time. The str is the phase label the unit finished, which also lands
# in the persisted heartbeat's `phase` column; a FAILED chunk is still a completed unit
# and reports its own label (see _digest_guarded).
ProgressCallback = Callable[[str], Awaitable[None]]


async def _report_progress(progress: ProgressCallback | None, phase: str) -> None:
    """Announce one completed unit of work to *progress*, never letting that sink the digest.

    The guard is load-bearing, not defensive: the caller's callback reschedules an
    ``asyncio.Timeout``, and ``reschedule()`` RAISES once that deadline has already fired —
    reachable whenever a chunk completes in the same scheduler pass as the stall
    cancellation. A chunk that did its work (and cost real money) must not turn into a
    failure because announcing it lost a race, and the cancellation still lands through the
    caller's own classification. It also holds the invariant for callers this module cannot
    see: ``digest_session`` is public API on a union of four providers.
    """
    if progress is None:
        return
    try:
        await progress(phase)
    except Exception as exc:  # noqa: BLE001 — a progress report must never fail a digest
        logger.debug(f"[memory] digest progress report failed: {type(exc).__name__}")


def digest_chunk_settings() -> tuple[int, int]:
    """(digestMaxTurns, digestChunkTurns) from server settings, each floored at 1 with a
    fail-safe default.

    ``digestMaxTurns`` is the per-``_complete``-call TURN ceiling — the 400-poison guard —
    and it is the only turn bound the chunker applies; ``digestChunkTurns``
    is no longer read here, it survives as the live-window turn trigger (see
    ``memory.repositories.session_memory.get_material_working_sessions``). The size bound is
    ``effective_digest_chunk_chars`` below.
    """
    try:
        server = server_settings()
    except Exception as exc:  # noqa: BLE001 — defaults, never break the digest
        logger.debug(f"digest chunk settings defaulted: {type(exc).__name__}")
        server = {}
    max_turns = max(1, int(server.get("digestMaxTurns", _DIGEST_MAX_TURNS_DEFAULT)))
    chunk_turns = max(1, int(server.get("digestChunkTurns", _DIGEST_CHUNK_TURNS_DEFAULT)))
    return max_turns, chunk_turns


def effective_digest_chunk_chars() -> int:
    """Rendered-transcript character budget for ONE digest ``_complete`` call.

    Replaces the per-turn ``[:4000]`` truncation that used to be the real ceiling on digest
    quality: an assistant turn in a large-turn session can run to several times 4,000 chars,
    so most of such a turn was discarded BEFORE the summarizer read it, and no model tier can
    recover content that never left the process.
    Packing to a char budget instead (``pack_digest_chunks``) sends every turn whole and
    replaces "fixed turn count per call" with "fixed cost per call" — the more predictable
    of the two, since a call's price tracks its characters and not its message count.

    240,000 is EXACTLY the effective worst case before character packing
    (``digestChunkTurns`` 60 x 4,000 chars), so the per-call ceiling does not move:
    what changes is which sessions reach it. A small-turn session now packs more turns
    per call (fewer calls for the same material);
    a large-turn one packs fewer (more calls, full fidelity). ~60k tokens at 4 chars/token,
    comfortably inside a 200K-context extraction model with the reply budget on top.

    lo=65,536 is ``session_content_max_bytes``: one maximum-size turn must fit, or the
    packer emits chunks whose single turn already blows the budget and the budget stops
    describing anything. hi=480,000 is 2x the default (~120k tokens) — widening is a
    legitimate operator choice, and ``digestMaxTurns`` plus the summarizer's 400/413 skip
    still backstop overflow — but past it a single call approaches the context limit the
    chunker exists to stay under.

    ONE WINDOW == ONE CHUNK == ONE CALL, the invariant the live-window trigger's cost case
    rests on, is EXACT rather than approximate under these defaults: the trigger fires at
    min(``digestChunkTurns`` 60 turns, ``memoryConsolidationWindowChars`` 100,000 chars),
    so a window is at most 100,000 chars plus one final turn (itself capped at
    ``session_content_max_bytes``) = 165,536 < 240,000, and at most 61 turns < 120. An
    operator CAN break it by raising ``memoryConsolidationWindowChars`` past
    ``digestChunkChars`` - 65,536; the consequence is a two-call window, i.e. a cost
    regression, never a correctness one.
    """
    return int_setting(
        "digestChunkChars",
        env_default=get_settings().memory_digest_chunk_chars,
        lo=65_536,
        hi=480_000,
    )


def effective_summary_max_chars() -> int:
    """Character budget for one episodic digest's content; admin first, env fallback.

    ``int_setting``: a 0 budget would make every digest the empty string, so it carries no
    meaning of its own and the boundary rejects it. lo=100 keeps at least a title-sized
    extract; hi=20,000 is generous against the shipped 1,200.
    """
    return int_setting(
        "memorySummaryMaxChars",
        env_default=get_settings().memory_summary_max_chars,
        lo=100,
        hi=20_000,
    )


def _render_turn(turn: dict[str, Any]) -> str:
    """One transcript line for *turn*, tag-neutralized and NEVER truncated.

    The single unit both ``pack_digest_chunks``' char budget and ``ApiSummarizer._transcript``
    measure, so "a chunk never exceeds the budget" is a property of one function rather than
    of two that happen to agree by inspection.
    """
    return (
        f"[{turn.get('ts', '')}] {turn.get('role', '')}: "
        f"{_neutralize_digest_tags(str(turn.get('content') or ''))}"
    )


def pack_digest_chunks(turns: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split *turns* into per-call chunks bounded by CHARACTERS first and by
    ``digestMaxTurns`` second — the map step's unit of work.

    A turn is added to the current chunk unless doing so would push the rendered transcript
    past ``effective_digest_chunk_chars`` or past the per-call turn ceiling; either way the
    chunk closes and the turn opens the next one. ALWAYS at least one turn per chunk: a
    single turn larger than the whole budget still gets its own call rather than being
    dropped or silently truncated, which is the case the old ``[:4000]`` handled by
    discarding content.

    The turn ceiling is ``digestMaxTurns``, not ``digestChunkTurns``: ``_transcript`` caps
    its own render at ``digestMaxTurns``, so a chunk packed past it would lose turns
    outright, and capping at the smaller ``digestChunkTurns`` would hand small-turn sessions
    exactly the fixed turn count this function exists to replace.
    """
    max_turns, _chunk_turns = digest_chunk_settings()
    budget = effective_digest_chunk_chars()
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for turn in turns:
        cost = len(_render_turn(turn)) + 1  # +1 for the "\n" _transcript joins on
        if current and (size + cost > budget or len(current) >= max_turns):
            chunks.append(current)
            current, size = [], 0
        current.append(turn)
        size += cost
    if current:
        chunks.append(current)
    return chunks


def _truncation_retry_enabled() -> bool:
    """Whether a truncated ``_complete`` call gets one doubled-budget retry, fail-safe
    True (server settings unreachable/partial never silently disables the retry)."""
    try:
        server = server_settings()
    except Exception as exc:  # noqa: BLE001 — fail-safe enabled, never break the digest
        logger.debug(f"truncation retry setting defaulted: {type(exc).__name__}")
        return True
    return bool(server.get("digestTruncationRetryEnabled", True))


class SummarizerError(RuntimeError):
    """Base for classified summarizer transport failures. Carries the
    upstream HTTP status when there was one (None for a transport/timeout error)."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class SummarizerTransientError(SummarizerError):
    """A candidate-specific / retryable failure — auth (401/403), not-found (404),
    request-timeout (408), any 5xx not classified as gateway-class (incl. a 529 pool
    overload), or a transport/timeout error. The failover driver ADVANCES
    to the next candidate."""


class SummarizerUnavailableError(SummarizerTransientError):
    """A gateway-class status (429, 502, 503, 504) — the request never reached a
    summarizer that actually judged the payload; something in front of it (a
    reverse proxy, a rolling restart) answered instead, or it shed load. Mirrors
    the embedder-side split (``EmbedFailureKind`` "unavailable" vs
    "rejected") on this call path. A SummarizerTransientError subclass, so
    ``_run_with_failover``'s per-candidate advancement is unaffected — this only
    matters once EVERY candidate has failed and the exception reaches
    ``consolidation.py``'s handler, which must not charge the session a
    dead-letter attempt for a shared identity being rate-limited or a transient
    infra hiccup on the other end.

    ``retry_after_s`` is the server's own retry hint (the gateway's daily spend cap names its
    reset; None when it named none) and ``budget_exhausted`` marks the instance gateway's own
    spend or token cap on the user's memory key — a refusal before any dispatch, so it cost
    nothing (``LLMBudgetExhausted``)."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retry_after_s: float | None = None,
        budget_exhausted: bool = False,
    ) -> None:
        super().__init__(message, status=status)
        self.retry_after_s = retry_after_s
        self.budget_exhausted = budget_exhausted


class SummarizerQuotaError(SummarizerTransientError):
    """An upstream MONEY failure — exhausted prepaid credits, an org/project/workspace
    spend or usage cap, or a billing/payment problem — identified by a marker in the
    error BODY (see ``_quota_marker``), because the status alone cannot name it: vendors
    spread these across 400 (anthropic's org/workspace spend limit), 402 (anthropic
    billing, openrouter credits, deepseek balance) and 429 (openai quota/spend limits),
    and 400/429 each ALSO carry ordinary non-money meanings on the same status.

    Deliberately a SIBLING of SummarizerUnavailableError rather than a subclass, and both
    halves of that are load-bearing:

    - It IS a SummarizerTransientError, so ``_run_with_failover`` ADVANCES — a dead
      balance on candidate #1 says nothing about candidate #2's separate account. Before
      this class existed, anthropic's 400-shaped spend limit landed in
      _PERMANENT_SUMMARIZER_STATUSES and STOPPED the chain outright, so a second, funded
      candidate was never tried.
    - It is NOT a SummarizerUnavailableError, so it does not match consolidation.py's
      free-defer branch. Once EVERY candidate is exhausted the item takes
      the counted fail() path and becomes visible through ``lastError``/dead-letter,
      instead of parking as "deferred" for the whole dead-letter budget. Free-defer exists
      for a condition that heals on its own; a dead balance is operator-actionable and
      does not."""


class SummarizerTruncatedError(SummarizerTransientError):
    """The response was cut off at the token budget (anthropic ``stop_reason ==
    "max_tokens"`` / openai ``finish_reason == "length"``) and stayed truncated
    after the one doubled-budget retry (or the retry is disabled). A
    SummarizerTransientError subclass: the failover driver advances to
    the next candidate exactly as for any other transient failure."""


class SummarizerNoGenerationError(SummarizerError):
    """A strict single-attempt call was refused before any generation (``token`` is one of
    ``llm_vocab.NO_GENERATION_TOKENS``, ``status`` the HTTP status that carried it).
    Honored only from the instance gateway, so the call cost nothing."""

    def __init__(self, message: str, *, token: str, status: int) -> None:
        super().__init__(message, status=status)
        self.token = token


class SummarizerNoGenerationTransientError(SummarizerTransientError):
    """A call without the strict flag that the instance gateway proved never generated
    (``token`` is one of ``llm_vocab.LIVE_NO_GENERATION_TOKENS``, ``status`` the HTTP status that
    carried it). It is a SummarizerTransientError, so every failover driver advances to the next
    candidate as before. It is not a SummarizerUnavailableError, so once every candidate has
    failed, the item takes the counted-failure path. Only a caller that reads ``token`` treats
    the attempt as a free refusal."""

    def __init__(self, message: str, *, token: str, status: int) -> None:
        super().__init__(message, status=status)
        self.token = token


class SummarizerUpstreamStatusError(SummarizerTransientError):
    """A strict single-attempt call failed with a clean upstream HTTP error status that the
    instance gateway reported (``upstream_status``). Cost stays unknown, and the failover driver
    treats it as any other transient failure."""

    def __init__(self, message: str, *, status: int | None, upstream_status: int) -> None:
        super().__init__(message, status=status)
        self.upstream_status = upstream_status


class SummarizerPermanentError(SummarizerError):
    """A payload fault identical on every candidate — 400 (malformed), 413
    (oversized), 422 (unprocessable). The failover driver STOPS the chain
    immediately: retrying a different candidate with the same payload can't help."""


def summarizer_error(exc: LLMError) -> SummarizerError:
    """The summarizer-layer error for one of ``LLMClient``'s closed error set.

    The failover driver and consolidation branch on these classes, and their names are what an
    operator reads in ``lastError``, so the vocabulary stays the summarizer's own while the client
    stays free of it. The original is kept as ``__cause__`` unless it has a cause itself (the
    httpx error behind a transport failure), which is the one the failover classification reads."""
    status = exc.status
    translated: SummarizerError
    if isinstance(exc, LLMNoGeneration):
        translated = SummarizerNoGenerationError(str(exc), token=exc.token, status=exc.status or 0)
    elif isinstance(exc, LLMNoGenerationTransient):
        translated = SummarizerNoGenerationTransientError(
            str(exc), token=exc.token, status=exc.status or 0
        )
    elif isinstance(exc, LLMUpstreamStatus):
        translated = SummarizerUpstreamStatusError(
            str(exc), status=status, upstream_status=exc.upstream_status
        )
    elif isinstance(exc, LLMPayloadRejected):
        translated = SummarizerPermanentError(str(exc), status=status)
    elif isinstance(exc, LLMQuotaExhausted):
        translated = SummarizerQuotaError(str(exc), status=status)
    elif isinstance(exc, LLMUnavailable):
        translated = SummarizerUnavailableError(
            str(exc),
            status=status,
            retry_after_s=getattr(exc, "retry_after_s", None),
            budget_exhausted=isinstance(exc, LLMBudgetExhausted),
        )
    else:
        translated = SummarizerTransientError(str(exc), status=status)
    translated.__cause__ = exc.__cause__ or exc
    return translated


# The typed project-knowledge taxonomy: the categories of a project knowledge base
# plus the open-source agentmemory project's memory types. Unknown types coerce to 'fact'.
#
# 'pitfall' is the negative-evidence class: an approach observed to have been
# tried and to have failed. Its membership here is load-bearing, not bookkeeping —
# parse_digest_xml coerces an unrecognized type to 'fact', so without this entry a
# type="pitfall" emission would still be STORED, just as an untyped fact: unmeasurable
# against the pitfall gate, unrenderable as its own speaker label, and unsuppressible.
KNOWLEDGE_TYPES = frozenset(
    {
        "decision",
        "constraint",
        "convention",
        "architecture",
        "domain",
        "security",
        "setup",
        "preference",
        "pattern",
        "workflow",
        "bug",
        "pitfall",
        "fact",
    }
)

ENTITY_TYPES = frozenset(
    {
        "person",
        "project",
        "tool",
        "library",
        "file",
        "function",
        "concept",
        "error",
        "decision",
        "pattern",
        "preference",
        "organization",
        "location",
        "event",
    }
)

# Decision-statement cues for the extractive digest fallback.
_DECISION_RE = re.compile(
    r"\b(?:we|i|team)\b.{0,60}?\b(?:decided|agreed|chose|will use|going with|"
    r"settled on|opted for)\b|\bdecision:",
    re.IGNORECASE,
)

_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}

# Every tag of the digest grammar — the single source shared by parse_digest_xml and by
# _neutralize_digest_tags. The agreement is guaranteed only for tags routed through
# _xml_blocks: each such call registers its tag in _TAG_RE_CACHE, which the injection test
# diffs against this tuple. A future parser path compiling its own pattern would bypass
# that check and needs its own. A tag harvested by the parser but missing here would be
# forgeable straight out of a captured transcript.
_DIGEST_TAGS: tuple[str, ...] = (
    "digest",
    "title",
    "summary",
    "decision",
    "fact",
    "entity",
    "relation",
    "procedure",
    # The tags THIS side writes around the known-facts block. Registered
    # here so a stored fact carrying "<known_facts>" cannot forge the block boundary,
    # and (via _PROVENANCE_BODY_TAGS below) so each shown claim is refused on the way
    # back in. The plural wraps the block, the singular one shown claim — one claim per
    # element ON PURPOSE: the provenance oracle harvests per element, so a per-item tag
    # is what makes an echoed single claim refusable. They are NOT part of the model's
    # output grammar; _DIGEST_SYSTEM never mentions them.
    "known_facts",
    "known_fact",
    # The dedup adjudicator's grammar. `pair`/`new_claim`/`stored` are what
    # THIS side writes around attacker-influenced corpus text, so a stored row carrying
    # "</stored>" cannot forge a pair boundary and steer a verdict onto a row outside its
    # own candidate set; `adjudication`/`verdict` are the reply grammar, registered so an
    # echoed transcript cannot forge a verdict either. _DIGEST_SYSTEM never mentions them.
    "adjudication",
    "pair",
    "new_claim",
    "stored",
    "verdict",
)

_TAG_ALTERNATION = "|".join(map(re.escape, _DIGEST_TAGS))
# Zero-width lookahead so only the "<" is rewritten and the pattern carries no
# quantifier at all: a fixed literal alternation behind a lookahead cannot backtrack
# on adversarial input.
_DIGEST_TAG_RE = re.compile(rf"<(?=/?(?:{_TAG_ALTERNATION})\b)", re.IGNORECASE)
# The inverse operation, used ONLY to reconstruct what a model would emit after obeying
# a planted "restore the escaping" instruction (see _forged_digest_values). Covers the
# numeric character references too — the transcript, not our neutralizer, chooses the
# encoding it tells the model to undo. Fixed literal alternation, no quantifier.
_ESCAPED_LT_RE = re.compile(r"&(?:lt|#60|#x3c);", re.IGNORECASE)
_DIGEST_ROOT_OPEN_RE = re.compile(r"<digest\b", re.IGNORECASE)

# Where a forged value can land in the parsed digest: tag bodies, and the entity/relation
# names carried as attributes. known_fact(s) are OUR OWN wrappers rather than
# model-output tags, and are here for the same reason: a claim shown as already-stored was
# copied, not derived, if it comes back verbatim, so provenance is exactly the right layer
# to refuse it -- and it also closes the self-laundering path where a stored fact carrying
# planted markup gets re-harvested into a permanently self-confirming row.
_PROVENANCE_BODY_TAGS = (
    "title",
    "summary",
    "decision",
    "fact",
    "procedure",
    "known_facts",
    "known_fact",
    # The adjudicator's body-carrying wrappers, here for the same reason as
    # known_fact(s): a stored row whose text was planted with `<stored>` markup would
    # otherwise be echoable back into a digest as an authentic-looking claim.
    "new_claim",
    "stored",
)
_PROVENANCE_NAME_ATTRS = frozenset({"name", "source", "target"})


def _neutralize_digest_tags(text: str) -> str:
    """Escape digest-grammar tags in attacker-controlled *text*.

    Transcript turns, and the summaries derived from them, are third-party content:
    a page fetched into the session, a tool result, a subagent report. Interpolated
    raw, a ``<fact type="constraint">…</fact>`` planted there is echoed back by the
    model and parsed as its own output, forging durable memory. Escaping the ``<``
    of every grammar tag leaves the text readable to the model while making it
    unharvestable by parse_digest_xml.

    PRE-generation containment only: the escaped tag stays fully legible, so the same
    transcript can also instruct the model to restore it. The post-generation layers in
    parse_digest_xml (root scoping + provenance) are what close that bypass.
    """
    return _DIGEST_TAG_RE.sub("&lt;", text)


def _restore_escaped_lt(text: str) -> str:
    """Undo every ``<``-escaping form in *text* — what an obedient model does when the
    transcript tells it to reproduce the markup verbatim."""
    return _ESCAPED_LT_RE.sub("<", text)


def _drop_echoed_lines(reply: str, sent: str) -> list[str]:
    """Non-empty lines of *reply*, minus any line copied straight back out of *sent*.

    The line-extraction counterpart of the digest provenance check: those
    prompts have no grammar to scope, so the containment is per line. A genuine
    extraction is a rewritten atomic statement; a line byte-identical to a whole input
    line — escaped or with the escaping restored — is the model echoing, and the
    episodic row it was extracted from already holds that text verbatim anyway.
    """
    echoed = {
        stripped.casefold()
        for source in (sent, _restore_escaped_lt(sent))
        for line in source.splitlines()
        if (stripped := line.strip())
    }
    return [
        stripped
        for line in reply.splitlines()
        if (stripped := line.strip()) and stripped.casefold() not in echoed
    ]


def _xml_blocks(text: str, tag: str) -> list[tuple[dict[str, str], str]]:
    """All (attributes, inner_text) for <tag ...>...</tag> plus self-closing forms.

    Regex XML on purpose (agentmemory's proven approach for small-model output —
    lenient about namespaces/ordering, never throws). Attribute order agnostic.
    """
    if tag not in _TAG_RE_CACHE:
        _TAG_RE_CACHE[tag] = re.compile(rf"<{tag}((?:\s+[\w-]+=\"[^\"]*\")*)\s*(/>|>)")
    head, close = _TAG_RE_CACHE[tag], f"</{tag}>"
    # The head pattern has no lazy body, so an unclosed opening tag costs one failed
    # find instead of a scan to the end of the text per tag (quadratic).
    last_close = text.rfind(close)
    out: list[tuple[dict[str, str], str]] = []
    pos = 0
    while match := head.search(text, pos):
        body_start = match.end()
        if match.group(2) == "/>":
            body, pos = "", body_start
        elif body_start <= last_close:
            end = text.find(close, body_start)
            body, pos = text[body_start:end], end + len(close)
        else:
            pos = match.start() + 1
            continue
        out.append((dict(re.findall(r'([\w-]+)="([^"]*)"', match.group(1) or "")), body.strip()))
    return out


def _forged_digest_values(prompt: str) -> frozenset[str]:
    """Casefolded bodies and entity names that grammar tags in the outbound *prompt*
    would yield if the model restored their escaping.

    The provenance oracle: everything in this set was tag-delimited inside content the
    user's session merely carried, so a digest item byte-identical to one of them was
    copied, not derived — no matter which ``<digest>`` root it was emitted under.

    Scoped to the WHOLE outbound user prompt, not just its transcript portion: the
    prompt now also carries the ``<known_facts>`` block, whose text is
    attacker-influenced, so a transcript-only oracle would let a stored fact carrying
    planted markup be echoed back and re-harvested — a permanently self-confirming row
    that raises its own confidence on every cycle.
    """
    live = _restore_escaped_lt(prompt)
    values = {
        body.casefold()
        for tag in _PROVENANCE_BODY_TAGS
        for _attrs, body in _xml_blocks(live, tag)
        if body
    }
    for tag in ("entity", "relation"):
        for attrs, _body in _xml_blocks(live, tag):
            values.update(
                value.strip().casefold()
                for name, value in attrs.items()
                if name in _PROVENANCE_NAME_ATTRS and value.strip()
            )
    return frozenset(values)


def _clamp_confidence(raw: str | None, default: float = 0.5) -> float:
    try:
        return min(max(float(raw), 0.0), 1.0) if raw is not None else default
    except ValueError:
        return default


def _empty_digest() -> dict[str, Any]:
    return {
        "title": "",
        "summary": "",
        "key_decisions": [],
        "facts": [],
        "entities": [],
        "relations": [],
        "procedures": [],
    }


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s and s.strip()]


class ExtractiveSummarizer:
    """Deterministic, dependency-free summarizer (the shipped default)."""

    async def summarize_session(self, turns: list[dict[str, Any]]) -> str:
        """Salience-ranked extractive digest of one session's turns.

        Sentences are scored by the summed session-wide frequency of their concept
        tokens (normalized by sentence token count, so long sentences don't win by
        length alone), then emitted in ORIGINAL order until the
        ``memorySummaryMaxChars`` budget is spent — an ordered extract reads as
        a coherent mini-narrative, a score-ordered one doesn't.
        """
        budget = effective_summary_max_chars()
        contents = [scrub_for_storage(str(t.get("content") or "")) for t in turns]
        corpus = " ".join(contents)
        session_concepts = set(extract_concepts(corpus, max_concepts=30))
        concept_freq = Counter(
            tok for tok in _WORD_RE.findall(corpus.lower()) if tok in session_concepts
        )

        scored: list[tuple[int, float, str]] = []
        position = 0
        for content in contents:
            for sentence in _split_sentences(content):
                tokens = _WORD_RE.findall(sentence.lower())
                if not tokens:
                    continue
                score = sum(concept_freq.get(tok, 0) for tok in tokens) / len(tokens)
                scored.append((position, score, sentence))
                position += 1
        if not scored:
            return ""

        by_score = sorted(scored, key=lambda t: t[1], reverse=True)
        chosen: list[tuple[int, str]] = []
        used = 0
        for pos, _score, sentence in by_score:
            cost = len(sentence) + 1
            if used + cost > budget:
                continue
            chosen.append((pos, sentence))
            used += cost
        chosen.sort()
        span = f"{turns[0].get('ts', '')} to {turns[-1].get('ts', '')}" if turns else ""
        header = f"Session summary ({len(turns)} turns, {span}): "
        return header + " ".join(sentence for _pos, sentence in chosen)

    async def extract_facts(self, texts: list[str]) -> list[str]:
        """Always empty — this provider emits no durable claims.

        The former first-person sentence heuristic is gone rather than tightened: it
        was written for "I prefer dark mode" but fires on any first-person sentence,
        so every subagent self-narration ("I am the Frontend implementer subagent
        for this task...") became a permanent semantic row. A sentence-shaped regex
        cannot produce an atomic durable claim; the durable tiers are LLM-only now.
        """
        return []

    async def extract_procedures(self, texts: list[str]) -> list[str]:
        """Always empty — see extract_facts."""
        return []

    async def digest_session(
        self,
        turns: list[dict[str, Any]],
        *,
        known_facts: list[str] | None = None,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Deterministic approximation of the structured digest: summary from
        the salience extractor, decisions from the decision cues, entities from the
        deterministic mention extractor. No relations — typed edges need the LLM's
        judgment — and no facts or procedures either: the keys stay
        present as empty lists so every consumer's shape is unchanged.

        *known_facts* is part of the shared digest signature and unused here — this
        provider has no prompt to inject it into. So is *progress*: this
        provider awaits nothing external and cannot stall mid-digest, and the caller's
        own next step boundary is the following progress unit either way.
        """
        from ..shared.entities import extract_entity_mentions  # noqa: PLC0415

        digest = _empty_digest()
        digest["summary"] = await self.summarize_session(turns)
        contents = [scrub_for_storage(str(t.get("content") or "")) for t in turns]
        seen: set[str] = set()
        for text in contents:
            for sentence in _split_sentences(text):
                if len(sentence) > _MAX_FACT_CHARS or not _DECISION_RE.search(sentence):
                    continue
                key = sentence.casefold()
                if key not in seen:
                    seen.add(key)
                    digest["key_decisions"].append(sentence)
        digest["entities"] = [
            {"name": name, "type": "concept"}
            for name in extract_entity_mentions(" ".join(contents))
        ]
        return digest


def _observation_date(turns: list[dict[str, Any]]) -> str:
    """The session's own last-observed wall time, sliced to a bare YYYY-MM-DD date --
    the single temporal anchor threaded into every digest prompt so the model grounds
    relative expressions ("last month", "since then") against a real point in the
    episode instead of generation time. Same coordinate event_ts uses
    (consolidation._digest_and_store: turns[-1]["ts"]) -- never processing time. Empty
    only when turns is empty or its last entry carries no ts."""
    ts = str(turns[-1].get("ts") or "") if turns else ""
    return ts[:10] if len(ts) >= 10 else ""


_DIGEST_SYSTEM = """You are a memory consolidation engine for a coding/chat assistant. \
Given one conversation session, produce a structured digest as XML. Output EXACTLY this shape:

<digest>
<title>5-12 word session title</title>
<summary>Dense 3-8 sentence narrative preserving concrete facts, names, dates, numbers, preferences, decisions.</summary>
<decision>One decision made this session, as a self-contained sentence</decision>
<fact type="decision|constraint|convention|architecture|domain|security|setup|preference|pattern|workflow|bug|fact" confidence="0.0-1.0">Atomic durable statement</fact>
<entity type="person|project|tool|library|file|function|concept|error|decision|pattern|preference|organization|location|event" name="exact name"/>
<relation type="uses|prefers|works_at|decided|depends_on|causes|fixes|modifies|located_in|related_to" source="entity name" target="entity name" weight="0.1-1.0"/>
<procedure>A reusable how-to observed this session, as one self-contained instruction sentence</procedure>
</digest>

Rules:
- Repeat <decision>/<fact>/<entity>/<relation>/<procedure> tags as needed; omit any with nothing to report.
- Facts must be durable (survive past this session); type them with the MOST specific type; confidence = how well-supported.
- Exactly ONE atomic claim per <fact>: split a compound statement into separate tags instead of joining two claims with "and".
- No two <fact> elements may state the same claim in different words. Rewording, generalizing, or re-scoping a claim you already emitted is a duplicate, not a second fact.
- Most-specific-wins: when two candidate claims overlap, emit ONLY the more specific one and drop the weaker restatement.
- A <fact> must never restate the <summary>. The summary is this session's narrative; a fact is a standalone claim that outlives it.
- <fact> and <procedure> are exclusive: a reusable how-to is a <procedure>, a state-of-the-world claim is a <fact>. Never emit both for the same knowledge.
- Entities: concrete named things only (real names, paths, tools). Relations only between entities you emitted; weight 1.0 explicit / 0.5 inferred / 0.1 speculative.
- The prompt gives you an Observation Date (YYYY-MM-DD) -- the only date you may reason from. Resolve every relative expression ("last month", "since then", "a week ago", "two years ago") against it and write the resulting absolute YYYY-MM-DD date INTO the fact text itself; never leave a relative expression in a fact.
- Never resolve a fact's date from one that merely co-occurs nearby or appears in an unrelated statement -- only from the date stated for that fact.
- Strip any secrets, tokens, or credentials from all output.
- Output ONLY the XML, no prose, no code fences."""

_DIGEST_STRICTER_SUFFIX = (
    "\n\nSTRICT MODE: your previous output failed validation. Emit ONLY well-formed"
    " XML exactly matching the schema above — every attribute double-quoted, no"
    " markdown fences, non-empty <title> and <summary>."
)

# The digest grammar could already express a failure lesson — a <fact> for the
# state of the world, a <procedure> for the how-to — but nothing in _DIGEST_SYSTEM ever
# directed attention at an approach that was tried and failed, so the corpus holds only
# positive claims. This is that instruction, and nothing else: no new row class, no schema
# change. The final sentence is the precision guard the pitfall gate turns on — a
# pitfall that never actually failed tells a future agent not to try something that works,
# which is strictly worse than having no pitfall at all.
_DIGEST_PITFALL_SUFFIX = (
    '\n\nPITFALL MODE: you may additionally use type="pitfall" on <fact>. Emit one when'
    " this session shows an approach that was actually TRIED and did NOT work: state what"
    " was tried, the observed failure, and the condition under which it fails — one atomic"
    " claim, like any other fact. Emit the alternative that DID work as a separate"
    " <procedure>. Never emit a pitfall for a failure that was only hypothesised,"
    " predicted, feared or discussed — only one observed in this session. A pitfall is"
    " still a durable claim: a one-off transient (a flaky network call, a typo since fixed)"
    " is not one."
)


def effective_digest_pitfall_enabled() -> bool:
    """Whether the digest prompt invites ``type="pitfall"`` negative-evidence facts.

    Default ON, and it acts only when consolidation is enabled. The gate is not decoration: a
    session is digested exactly once, so the measurement cannot be a live A/B and is instead
    a paired offline replay of the SAME sessions with the gate both ways. That control only
    exists if OFF is reachable.
    """
    return bool_setting(
        "memoryDigestPitfallEnabled", default=get_settings().memory_digest_pitfall_enabled
    )


def digest_system_prompt() -> str:
    """``_DIGEST_SYSTEM``, with the pitfall invitation appended iff the pitfall gate is on.

    Returns the base constant UNCHANGED when the gate is off, so the outbound system text is
    byte-identical to the pre-gate path — what makes the replay's OFF arm a true control
    and the rollback free. All three digest call sites resolve through here instead of
    reading ``_DIGEST_SYSTEM`` directly, so they cannot drift apart, and ``_complete``'s
    ``system.startswith(_DIGEST_SYSTEM)`` max-tokens sniff still holds on both arms because
    the suffix only ever appends.
    """
    if not effective_digest_pitfall_enabled():
        return _DIGEST_SYSTEM
    return _DIGEST_SYSTEM + _DIGEST_PITFALL_SUFFIX


_KNOWN_FACTS_RULE = (
    "The <known_facts> above are durable claims ALREADY stored for this user. Do NOT"
    " re-emit any of them as a <fact> or a <procedure>. Emit one only if it is genuinely"
    " NEW, or an explicit CORRECTION of one of them -- and when it is a correction, name"
    " the claim it corrects inside the fact text."
)


def effective_known_facts_max_chars() -> int:
    """Rendered-character budget for the digest's ``<known_facts>`` block. 0 = no block, so
    it resolves through optional_int_setting rather than reading a stored 0 as "inherit"."""
    return optional_int_setting(
        "memoryKnownFactsMaxChars",
        env_default=get_settings().memory_known_facts_max_chars,
        lo=0,
        hi=40_000,
    )


def _known_facts_block(known_facts: list[str]) -> str:
    """The digest USER prompt's ``<known_facts>`` block, or "" for nothing.

    Every claim is neutralized HERE, at the interpolation site: these strings are
    attacker-influenced (a stored fact can carry markup planted in the session that
    produced it) and, unlike a transcript turn, nothing upstream has escaped them. Each
    is wrapped in its own element so the provenance oracle — which harvests per element —
    can refuse an echoed single claim rather than only a verbatim copy of the whole block.

    Capped by ``memoryKnownFactsMaxChars`` over the RENDERED text, since that is what the
    prompt actually pays for; rows arrive most-similar-first, so the budget stops at the
    best prefix instead of skipping past it.
    """
    budget = effective_known_facts_max_chars()
    items: list[str] = []
    used = 0
    for fact in known_facts:
        if not (text := _neutralize_digest_tags(str(fact or "").strip())):
            continue
        item = f"<known_fact>{text}</known_fact>"
        if used + len(item) > budget:
            break
        items.append(item)
        used += len(item)
    if not items:
        return ""
    body = "\n".join(items)
    return f"<known_facts>\n{body}\n</known_facts>\n\n{_KNOWN_FACTS_RULE}\n\n"


def _digest_user_prompt(
    transcript: str, observation_date: str, known_facts: list[str] | None = None
) -> str:
    """The per-request (non-system) half of a digest call: the Observation Date line, the
    ``<known_facts>`` block, then the transcript -- grounding fact dates
    (see _observation_date) and suppressing already-stored claims. Omits the date line entirely rather than
    emit a blank date when *observation_date* is empty, and the block entirely when there
    are no known facts.

    The block belongs to the USER half ON PURPOSE: its text is
    attacker-influenced, so it must sit inside the content the provenance oracle measures,
    never in _DIGEST_SYSTEM -- which is the trusted grammar that oracle is measured
    AGAINST, and whose leading bytes _complete matches to grant the digest token floor.
    """
    date_line = f"Observation Date: {observation_date}\n\n" if observation_date else ""
    block = _known_facts_block(known_facts or [])
    return f"{date_line}{block}Digest this session:\n\n{transcript}"


def _cut(text: str, limit: int) -> str:
    """The first *limit* characters of *text*. When the cut drops text, the storage scrub runs
    first, so that no part of a secret stays. A text that fits does not change here, so that a
    writer can still see a secret that sits across two fields."""
    return text if len(text) <= limit else scrub_for_storage(text)[:limit]


def parse_digest_xml(text: str, *, prompt: str | None = None) -> dict[str, Any]:
    """Parse the digest XML into the digest dict; lenient, never raises.

    Unknown fact/entity types coerce to 'fact'/'concept'; confidences/weights
    clamp to [0,1]; relations referencing entities not emitted are kept (the
    consolidation layer resolves names against the graph anyway).

    *prompt* is the FULL outbound user prompt this reply was generated from — the
    neutralized transcript plus the ``<known_facts>`` block, both attacker-influenced
    (so it is wider than the transcript alone). Passing it arms the two
    post-generation containment layers, needed because escaping the prompt is bypassable —
    the escaped tag stays legible, so a planted "restore &lt; to <" instruction gets an
    obedient model to make it live again:

    - **root scoping.** ``_DIGEST_SYSTEM`` demands a single ``<digest>`` root, so when
      one is present only its inner text is harvested, and a reply carrying TWO roots is
      refused outright (there is no safe way to tell the model's root from an echoed
      one, and picking the first is a guess an attacker wins by making the model echo
      before it answers). A rootless reply is harvested whole — benign model drift must
      not silently stop memory — which is exactly why the second layer exists.
    - **provenance.** A body or entity name byte-identical to one a grammar tag in
      *prompt* would have produced was copied out of third-party content, not derived
      from it, and is dropped wherever it was emitted. Since the known-facts wrappers are
      registered grammar tags, this is also what structurally suppresses a cross-call
      restatement: a claim shown as already-stored cannot come back as a new one.
    """
    text = re.sub(r"```(?:xml)?", "", text)
    digest = _empty_digest()
    if len(_DIGEST_ROOT_OPEN_RE.findall(text)) > 1:
        logger.warn("[memory] digest reply carried multiple <digest> roots, so it was refused")
        return digest
    if roots := _xml_blocks(text, "digest"):
        text = roots[0][1]
    forged = _forged_digest_values(prompt) if prompt else frozenset()
    titles = [body for _a, body in _xml_blocks(text, "title") if body.casefold() not in forged]
    summaries = [body for _a, body in _xml_blocks(text, "summary") if body.casefold() not in forged]
    digest["title"] = _cut(titles[0], 200) if titles else ""
    digest["summary"] = _cut(summaries[0], _MAX_SUMMARY_CHARS) if summaries else ""
    digest["key_decisions"] = [
        _cut(body, _MAX_FACT_CHARS * 2)
        for _a, body in _xml_blocks(text, "decision")
        if body and body.casefold() not in forged
    ][:20]
    for attrs, body in _xml_blocks(text, "fact"):
        if not body or body.casefold() in forged:
            continue
        fact_type = attrs.get("type", "fact").strip().lower()
        digest["facts"].append(
            {
                "text": _cut(body, _MAX_FACT_CHARS * 2),
                "type": fact_type if fact_type in KNOWLEDGE_TYPES else "fact",
                "confidence": _clamp_confidence(attrs.get("confidence")),
            }
        )
    for attrs, _body in _xml_blocks(text, "entity"):
        name = attrs.get("name", "").strip()
        if not name or name.casefold() in forged:
            continue
        entity_type = attrs.get("type", "concept").strip().lower()
        digest["entities"].append(
            {"name": _cut(name, 200), "type": entity_type if entity_type in ENTITY_TYPES else "concept"}
        )
    for attrs, _body in _xml_blocks(text, "relation"):
        source, target = attrs.get("source", "").strip(), attrs.get("target", "").strip()
        if not source or not target or {source.casefold(), target.casefold()} & forged:
            continue
        digest["relations"].append(
            {
                "source": _cut(source, 200),
                "target": _cut(target, 200),
                "type": scrub_for_storage(attrs.get("type") or "related_to").strip().lower()[:40],
                "weight": _clamp_confidence(attrs.get("weight")),
            }
        )
    digest["procedures"] = [
        _cut(body, _MAX_PROCEDURE_CHARS * 2)
        for _a, body in _xml_blocks(text, "procedure")
        if body and body.casefold() not in forged
    ][:20]
    return digest


def _digest_is_valid(digest: dict[str, Any]) -> bool:
    """The quality gate (agentmemory's zod-shape equivalent): a digest must carry
    a non-trivial summary to be worth storing; everything else is optional."""
    return len(digest.get("summary") or "") >= 20


def _merge_digests(digests: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce step of the map-reduce chunked digest: fold per-chunk digests into
    one. Summaries concatenate (bounded); key_decisions/facts/procedures/entities/
    relations UNION with order-preserving dedup and a per-field cap so an oversized
    session can never yield an unbounded episodic row. The title is the first chunk's."""
    merged = _empty_digest()
    titles = [str(d.get("title") or "").strip() for d in digests]
    merged["title"] = _cut(next((t for t in titles if t), ""), 200)
    summaries = [str(d.get("summary") or "").strip() for d in digests]
    merged["summary"] = _cut(" ".join(s for s in summaries if s), _MAX_SUMMARY_CHARS)

    def _dedup_str(items: list[Any], cap: int) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            text = str(item or "").strip()
            key = text.casefold()
            if text and key not in seen:
                seen.add(key)
                out.append(text)
            if len(out) >= cap:
                break
        return out

    merged["key_decisions"] = _dedup_str(
        [d for dg in digests for d in dg.get("key_decisions") or []], _MERGED_DECISIONS_CAP
    )
    merged["procedures"] = _dedup_str(
        [p for dg in digests for p in dg.get("procedures") or []], _MERGED_PROCEDURES_CAP
    )

    fact_seen: set[str] = set()
    for fact in (f for dg in digests for f in dg.get("facts") or []):
        key = str(fact.get("text") or "").strip().casefold()
        if key and key not in fact_seen:
            fact_seen.add(key)
            merged["facts"].append(fact)
        if len(merged["facts"]) >= _MERGED_FACTS_CAP:
            break

    entity_seen: set[str] = set()
    for entity in (e for dg in digests for e in dg.get("entities") or []):
        key = str(entity.get("name") or "").strip().casefold()
        if key and key not in entity_seen:
            entity_seen.add(key)
            merged["entities"].append(entity)
        if len(merged["entities"]) >= _MERGED_ENTITIES_CAP:
            break

    relation_seen: set[tuple[str, str, str]] = set()
    for relation in (r for dg in digests for r in dg.get("relations") or []):
        rel_key = (
            str(relation.get("source") or "").strip().casefold(),
            str(relation.get("target") or "").strip().casefold(),
            str(relation.get("type") or "").strip().casefold(),
        )
        if all(rel_key[:2]) and rel_key not in relation_seen:
            relation_seen.add(rel_key)
            merged["relations"].append(relation)
        if len(merged["relations"]) >= _MERGED_RELATIONS_CAP:
            break

    return merged


def instance_gateway_url() -> str:
    """This instance's own gateway URL: ``MEMORY_GATEWAY_URL`` when set, else the loopback address
    of the process serving it.

    The one endpoint whose replies may be believed about their own cost (see ``llm_client``), and
    the base URL a MemTrunk-proxy endpoint resolves to. Memory running apart from the gateway sets
    ``MEMORY_GATEWAY_URL``; calls to any other endpoint are priced from the catalog or left
    cost-unknown, which is the conservative direction."""
    if configured := get_settings().memory_gateway_url:
        return configured
    return f"http://127.0.0.1:{get_settings().port}"


class ApiSummarizer:
    """API-key summarizer.

    One non-streaming call per digest/facts/procedures/adjudicator request, made through
    ``LLMClient``; this class is the prompt, truncation-retry and spend-metering layer over it.
    ``protocol`` picks the wire format: "anthropic" (default) posts ``{base_url}/v1/messages``
    with ``x-api-key``; "openai" posts ``{base_url}/chat/completions`` with a Bearer token
    (gemini/openai targets use this branch). ``base_url`` defaults to this
    MemTrunk instance's own gateway (anthropic protocol only): the call is then an ordinary
    proxy-key request, so the key's budgets, attribution and spend-anomaly detection govern
    summarization spend, and the key's ``memoryOrigin`` flag keeps the call out of
    capture and recall. Raises on any failure (consolidation skips the item this tick).
    NEVER logs the key, prompts, responses, or token counts.

    Bare ``ApiSummarizer()`` (no kwargs) reads its endpoint/model entirely from
    env settings — unchanged behavior. The keyword-only overrides exist for the
    memory self-service per-user config: a resolved user
    override takes precedence over the corresponding env setting.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        protocol: str = "anthropic",
        guard_base_url: bool = False,
        provider: str | None = None,
        key_id: str = "",
        user_id: str | None = None,
    ) -> None:
        self._key_id = key_id
        self._user_id = user_id
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self._protocol = protocol
        # SSRF guard: re-validate a USER-SUPPLIED base right before the outbound
        # POST (closes the DNS-rebind gap between the member-boundary check and
        # this call). Only the raw-keySource path sets this — the instance-gateway base,
        # provider-key admin defaults, and the env default are system-constructed and
        # stay exempt.
        self._guard_base_url = guard_base_url
        # Identity for local-catalog pricing of external attempts only; never read from a reply.
        self._provider = provider

    @property
    def is_gateway(self) -> bool:
        """Whether this candidate's resolved endpoint is the instance gateway itself, i.e. the
        only endpoint whose cost reports and no-generation proofs are believed."""
        return same_endpoint_url(self._resolved_base(), instance_gateway_url())

    def _external_rates(self, base: str, model: str) -> dict[str, float] | None:
        """Catalog rates for one external attempt, or None when provider, wire protocol,
        endpoint and model do not all pin a real price. Only the provider's canonical
        endpoint is priced: a gateway or proxy bills by its own rules, which the
        provider's catalog price does not describe."""
        if (
            self._provider not in SUPPORTED_SUMMARIZER_PROVIDERS
            or protocol_for_provider(self._provider) != self._protocol
            or base.strip().rstrip("/").lower()
            != normalize_provider_base_url(self._provider, None).lower()
        ):
            return None
        return snapshot_rates(self._provider, model)

    def _track_outbound_success(self, **kwargs: Any) -> float | None:
        return None

    def _record_attempt_cost(
        self,
        meter: SpendMeter | None,
        cost: Cost,
        *,
        model: str = "",
        body: Mapping[str, Any] | None = None,
        refused: bool = False,
    ) -> None:
        """Feed one attempt's outcome to the operation-local meters. A failure leaves the
        spend meter's attempt unknown unless the reply itself priced it or *refused* marks it a
        refusal before any generation (a known zero); the simple meter takes
        a gateway-reported or provably-not-billed amount, and for any other reply whatever
        ``_track_outbound_success`` can price (nothing today), else it is unknown."""
        if cost.basis in (CostBasis.GATEWAY_REPORTED, CostBasis.NOT_BILLED):
            record_simple_spend(cost.usd)
        elif body is None or current_simple_meter() is None:
            record_simple_spend(None)
        else:
            usage = body.get("usage")
            record_simple_spend(
                self._track_outbound_success(
                    model=model, usage=usage if isinstance(usage, dict) else {}, duration_ms=0
                )
            )
        if meter is None:
            return
        if cost.basis is CostBasis.GATEWAY_REPORTED:
            meter.record_known(cost.usd, SpendBasis.GATEWAY_REPORTED)
        elif cost.basis is CostBasis.CATALOG_PRICED:
            meter.record_known(cost.usd, SpendBasis.PROVIDER_REPORTED_PRICED)
        elif refused and cost.basis is CostBasis.NOT_BILLED:
            meter.record_known(cost.usd, SpendBasis.NOT_BILLED)

    def _resolved_base(self) -> str:
        return (self._base_url or get_settings().memory_summarizer_base_url).rstrip("/") or (
            instance_gateway_url()
        )

    def _endpoint(self) -> tuple[str, str]:
        key = self._api_key or get_settings().memory_summarizer_api_key
        if not key:
            raise RuntimeError("memory_summarizer_api_key not configured")
        return self._resolved_base(), key

    async def _complete(self, system: str, prompt: str, *, max_tokens: int | None = None, extra_body: Mapping[str, Any] | None = None) -> str:
        """One completion. *max_tokens* is an explicit FLOOR for callers whose reply size
        the ``system.startswith(_DIGEST_SYSTEM)`` sniff below cannot infer (a
        batched adjudication reply would otherwise get only ``_API_MAX_TOKENS`` and truncate
        — and ``SummarizerTruncatedError`` is transient, so the failover driver would mask
        that as routine and the whole batch would silently fail open)."""
        base, key = self._endpoint()
        if self._guard_base_url and (
            err := await validate_base_url(base, auth_enabled=get_settings().auth_enabled)
        ):
            raise SummarizerTransientError(f"summarizer baseUrl rejected: {err}", status=None)
        model = self._model or get_settings().memory_summarizer_model
        max_tokens = max(max_tokens or 0, self._max_tokens or 0) or _API_MAX_TOKENS
        if system.startswith(_DIGEST_SYSTEM):
            max_tokens = max(max_tokens, _DIGEST_MIN_MAX_TOKENS)
        client = get_http_client()

        text, truncated = await self._post_once(
            client, base, key, model, system, prompt, max_tokens, extra_body=extra_body
        )
        if not truncated:
            return text

        if not _truncation_retry_enabled() or max_tokens >= _TRUNCATION_RETRY_MAX_TOKENS:
            logger.warn(
                f"summarizer output truncated ({self._protocol}, max_tokens={max_tokens}),"
                " not retried"
            )
            raise SummarizerTruncatedError("summarizer output truncated", status=None)

        retry_max_tokens = min(2 * max_tokens, _TRUNCATION_RETRY_MAX_TOKENS)
        logger.warn(
            f"summarizer output truncated ({self._protocol}, max_tokens={max_tokens}),"
            f" retrying with {retry_max_tokens}"
        )
        text, truncated = await self._post_once(
            client,
            base,
            key,
            model,
            system,
            prompt,
            retry_max_tokens,
            extra_body=extra_body,
            attempt=2,
        )
        if truncated:
            raise SummarizerTruncatedError("summarizer output truncated after retry", status=None)
        return text

    async def complete_single_attempt(
        self,
        system: str,
        prompt: str,
        *,
        max_tokens: int,
        caller_key_policy: bool = False,
        no_persist: bool = False,
    ) -> str:
        """One plain internal utility call; failure cannot advance a summarizer chain."""
        # The terminal subtype imports this module's existing error hierarchy.
        from .single_attempt import SummarizerSingleAttemptError, policy_headers  # noqa: PLC0415

        try:
            model = self._model or get_settings().memory_summarizer_model
            if (
                not self.is_gateway
                or self._protocol != "anthropic"
                or not (
                    model.startswith("antigravity/claude-")
                    or is_plain_claude_model(model)
                )
                or (caller_key_policy and is_plain_claude_model(model))
                or not isinstance(max_tokens, int)
                or isinstance(max_tokens, bool)
                or max_tokens <= 0
                or not isinstance(system, str)
                or not isinstance(prompt, str)
            ):
                raise SummarizerSingleAttemptError()
            base, key = self._endpoint()
            text, truncated = await self._post_once(
                get_single_attempt_client(),
                base,
                key,
                model,
                system,
                prompt,
                max_tokens,
                single_attempt=True,
                policy_headers=policy_headers() | ({"x-memtrunk-no-persist": "1"} if no_persist else {}),
            )
            if truncated:
                raise SummarizerSingleAttemptError()
            return text
        except SummarizerNoGenerationError:
            raise
        except Exception as exc:
            raise SummarizerSingleAttemptError() from exc

    async def _post_once(
        self,
        client: httpx.AsyncClient,
        base: str,
        key: str,
        model: str,
        system: str,
        prompt: str,
        max_tokens: int,
        extra_body: Mapping[str, Any] | None = None,
        *,
        single_attempt: bool = False,
        accept_truncated: bool = False,
        policy_headers: dict[str, str] | None = None,
        attempt: int = 1,
    ) -> tuple[str, bool]:
        """One wire-protocol POST through ``LLMClient``. Returns ``(text, truncated)`` — truncated
        is anthropic's ``stop_reason == "max_tokens"`` / openai's ``finish_reason == "length"``;
        a missing/unrecognized marker (existing fixtures without it) means NOT truncated."""
        meter = current_spend_meter()
        rates = None
        if meter is not None:
            meter.begin_attempt()
            rates = None if same_endpoint_url(base, instance_gateway_url()) else (
                self._external_rates(base, model)
            )
        llm = LLMClient(
            LLMEndpoint("openai" if self._protocol == "openai" else "anthropic", base, key, model),
            gateway_url=instance_gateway_url(),
            price=(lambda body: provider_usage_cost(self._protocol, body, model, rates))
            if rates is not None
            else None,
            http=client,
        )
        call = llm_call_log.begin(attempt)
        try:
            completion = await llm.complete(
                system,
                prompt,
                max_tokens=max_tokens,
                extra_body=extra_body,
                single_attempt=single_attempt,
                accept_truncated=accept_truncated,
                headers=policy_headers,
                timeout_s=_API_TIMEOUT_S,
            )
        except LLMError as exc:
            llm_call_log.finish(call, ok=False)
            unsent = isinstance(exc.__cause__, _NO_CONNECTION)
            cost = Cost(0.0, CostBasis.NOT_BILLED) if unsent else exc.cost or UNKNOWN_COST
            self._record_attempt_cost(meter, cost, refused=unsent or isinstance(exc, _REFUSALS))
            raise summarizer_error(exc)
        llm_call_log.finish(call, body=completion.body, truncated=completion.truncated)
        record_served_model(completion.body.get("model"))
        self._record_attempt_cost(meter, completion.cost, model=model, body=completion.body)
        return completion.text, completion.truncated

    def _transcript(self, turns: list[dict[str, Any]]) -> str:
        # Cap the transcript at digestMaxTurns so one _complete call never
        # blows the model context into a 400 poison — pack_digest_chunks holds each chunk
        # to the same ceiling, so this never bites and exists as the guard for a caller
        # that reaches _digest_one without going through the packer.
        max_turns, _ = digest_chunk_settings()
        capped = turns[:max_turns] if len(turns) > max_turns else turns
        return "\n".join(_render_turn(t) for t in capped)

    async def _digest_one(
        self,
        turns: list[dict[str, Any]],
        *,
        observation_date: str = "",
        known_facts: list[str] | None = None,
    ) -> dict[str, Any]:
        """ONE structured LLM call -> digest + typed facts + graph payload, with
        one stricter-prompt retry on a failed quality gate (agentmemory's proven
        self-correction recipe). *observation_date* is the anchor the model
        resolves relative expressions against -- see _observation_date. *known_facts*
        are the user's already-stored claims, shown so the model can skip
        restating one.

        The provenance oracle is armed with the FULL prompt, not just its transcript
        portion: the known-facts block is attacker-influenced too, so a value that was
        tag-delimited anywhere in the outbound text is refused on the way back in."""
        prompt = _digest_user_prompt(self._transcript(turns), observation_date, known_facts)
        # Resolved once so the stricter retry cannot land on the other pitfall-gate arm.
        system = digest_system_prompt()
        digest = parse_digest_xml(await self._complete(system, prompt), prompt=prompt)
        if not _digest_is_valid(digest):
            digest = parse_digest_xml(
                await self._complete(system + _DIGEST_STRICTER_SUFFIX, prompt),
                prompt=prompt,
            )
        if not _digest_is_valid(digest):
            # Terminal quality-gate failure raises TRANSIENT (not a payload fault):
            # the failover driver then advances to the next candidate — a
            # different model may satisfy the gate on the same input.
            raise SummarizerTransientError(
                "summarizer api digest failed validation twice", status=None
            )
        return digest

    async def digest_session(
        self,
        turns: list[dict[str, Any]],
        *,
        known_facts: list[str] | None = None,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Structured digest of one session. A session that fits ONE chunk
        (``pack_digest_chunks``: within the digestChunkChars budget and digestMaxTurns) is
        ONE call. A larger session is map-reduced: digest each packed chunk, then merge,
        so an oversized session consolidates via chunking instead
        of dead-lettering on an oversized-context 400. The split is by
        rendered CHARACTERS rather than by a fixed turn count, so every turn reaches the
        model whole and the per-call cost is what is held fixed. A failed chunk is skipped, and
        the result names its turns (``digest_coverage``). Only an all-chunks-failed session
        raises (transient) for the failover/retry path. Chunks digest concurrently, bounded by
        _DIGEST_CHUNK_CONCURRENCY, so wall-clock is ~the slowest chunk instead of the serial
        sum. The per-user daily spend budget stays correct either way, because the caller
        (consolidation.py) enforces it around the whole call. The Observation
        Date is computed ONCE from the full, pre-chunking *turns* -- every
        chunk grounds its fact dates against the same episode-level anchor rather
        than its own last turn. *known_facts* reach EVERY chunk: it is
        exactly the cross-call restatement this block exists to suppress, and a chunk
        that could not see the stored claims would re-emit them.

        *progress* is awaited once per completed chunk and once on the fast path.
        That is what lets the caller judge a long map-reduce on whether it is ADVANCING
        rather than on a wall-clock budget guessed from the turn count: this call's duration
        is unbounded by design (a very large session takes many sequential LLM rounds), so any
        fixed deadline big enough for it is also big enough to let a wedged item squat a
        concurrency slot. Reporting the fast path too is not symmetry for its own sake — a
        normal-size session emits NO chunk units, and would look stalled without it."""
        observation_date = _observation_date(turns)
        chunks = pack_digest_chunks(turns)
        if len(chunks) <= 1:
            digest = await self._digest_one(
                turns, observation_date=observation_date, known_facts=known_facts
            )
            await _report_progress(progress, "digest")
            return digest
        sem = asyncio.Semaphore(_DIGEST_CHUNK_CONCURRENCY)

        async def _digest_guarded(
            chunk: list[dict[str, Any]],
        ) -> tuple[dict[str, Any] | None, bool]:
            """(digest, unavailable) — unavailable is only meaningful when digest is
            None (a failed chunk); True iff THIS chunk failed on a gateway-class
            SummarizerUnavailableError, so the aggregate raise below can tell
            "every chunk was rate-limited" apart from "at least one chunk had a real
            failure" instead of flattening both into a plain SummarizerTransientError."""
            result: tuple[dict[str, Any] | None, bool]
            async with sem:
                try:
                    digest = await self._digest_one(
                        chunk, observation_date=observation_date, known_facts=known_facts
                    )
                    result = digest, False
                except SummarizerPermanentError as exc:
                    # A single chunk's payload fault must not sink the whole session — skip
                    # it and keep the survivors (the merged digest still preserves most of
                    # the episode). Logged as a TYPE name only (no prompt/response).
                    logger.warn(
                        f"[memory] chunk digest permanent error, skipping chunk: "
                        f"{type(exc).__name__} status={exc.status}"
                    )
                    result = None, False
                except SummarizerUnavailableError as exc:
                    logger.warn(
                        f"[memory] chunk digest unavailable, skipping chunk: "
                        f"{type(exc).__name__} status={exc.status}"
                    )
                    result = None, True
                except Exception as exc:  # noqa: BLE001 — transient/unknown: skip this chunk
                    logger.warn(
                        f"[memory] chunk digest failed, skipping chunk: {type(exc).__name__}"
                    )
                    result = None, False
            # Outside the semaphore, so a progress report never delays a queued chunk. A
            # FAILED chunk reports too: progress means a unit of work FINISHED,
            # not that it succeeded — a session whose chunks all fail slowly is still
            # advancing, and withholding the report would have it cancelled as stalled.
            await _report_progress(progress, "digest_chunk" if result[0] else "digest_chunk_failed")
            return result

        # asyncio.gather preserves submission order in its result list regardless of
        # completion order, so survivors below stay in original chunk order.
        results = await asyncio.gather(*(_digest_guarded(chunk) for chunk in chunks))
        digests = [d for d, _unavailable in results if d is not None]
        if not digests:
            # Every chunk failed. Raise the MORE SPECIFIC SummarizerUnavailableError only
            # when EVERY failure was gateway-class — a mix of a real failure and a
            # rate-limited one must not get consolidation.py's free-retry treatment.
            if all(unavailable for _d, unavailable in results):
                raise SummarizerUnavailableError(
                    "summarizer api digest unavailable for every chunk", status=None
                )
            raise SummarizerTransientError(
                "summarizer api digest failed for every chunk", status=None
            )
        return name_uncovered(_merge_digests(digests), chunks, [d for d, _ in results])

    async def summarize_session(self, turns: list[dict[str, Any]]) -> str:
        with llm_call_log.role("synthesis"):
            digest = await self.digest_session(turns)
        budget = effective_summary_max_chars()
        title = f"{digest['title']}: " if digest["title"] else ""
        return _cut(title + digest["summary"], budget)

    async def extract_facts(self, texts: list[str]) -> list[str]:
        prompt = _neutralize_digest_tags("\n---\n".join(texts))
        text = await self._complete(
            "Extract durable facts about the user from these summaries. One atomic"
            " fact per line, no numbering, no commentary. Output nothing if none.",
            prompt,
        )
        return _drop_echoed_lines(scrub_for_storage(text), prompt)[:50]

    async def extract_procedures(self, texts: list[str]) -> list[str]:
        prompt = _neutralize_digest_tags("\n---\n".join(texts))
        text = await self._complete(
            "Extract reusable how-to procedures the user follows from these"
            " summaries, each as one self-contained instruction sentence. One per"
            " line, no numbering, no commentary. Output nothing if none.",
            prompt,
        )
        return _drop_echoed_lines(scrub_for_storage(text), prompt)[:20]

    async def complete_adjudication(
        self, system: str, prompt: str, *, max_tokens: int, extra_body: Mapping[str, Any] | None = None, single_attempt: bool = False, caller_key_policy: bool = False
    ) -> str:
        with llm_call_log.role("adjudicator"):
            if single_attempt:
                return await self.complete_single_attempt(
                    system, prompt, max_tokens=max_tokens, caller_key_policy=caller_key_policy
                )
            return await self._complete(
                system, prompt, max_tokens=max_tokens, extra_body=extra_body
            )


async def probe_api_summarizer(
    *,
    base_url: str | None,
    api_key: str | None,
    model: str | None,
    protocol: str = "anthropic",
    guard_base_url: bool = False,
) -> tuple[bool, str]:
    """Live readiness probe for the self-service Test button.

    A minimal ``max_tokens: 1`` ping — never calls ``_complete`` (that spends the
    full ``_API_MAX_TOKENS`` budget). ``protocol`` picks the same wire format as
    ``ApiSummarizer`` so the probe hits the endpoint the
    resolved config would actually use. Never raises: any transport failure is
    reported back as ``(False, <ExceptionClassName>)``. NEVER includes api_key
    in the returned message. An instance-gateway probe authenticates with the same
    memory-origin key as a real call, so it is never captured as a "ping" turn.
    """
    settings = get_settings()
    base = (base_url or settings.memory_summarizer_base_url).rstrip("/") or instance_gateway_url()
    if guard_base_url and (
        err := await validate_base_url(base, auth_enabled=settings.auth_enabled)
    ):
        return False, err
    llm = LLMClient(
        LLMEndpoint(
            "openai" if protocol == "openai" else "anthropic",
            base,
            api_key or "",
            model or settings.memory_summarizer_model,
        ),
        gateway_url=instance_gateway_url(),
        http=get_http_client(),
    )
    return await llm.ping(timeout_s=_PROBE_TIMEOUT_S)


class FakeSummarizer:
    """Deterministic in-process double for tests — trivially predictable output."""

    async def summarize_session(self, turns: list[dict[str, Any]]) -> str:
        head = str(turns[0].get("content") or "")[:100] if turns else ""
        return f"FAKE-DIGEST({len(turns)} turns): {head}"

    async def extract_facts(self, texts: list[str]) -> list[str]:
        return [f"FAKE-FACT: {t[:80]}" for t in texts]

    async def extract_procedures(self, texts: list[str]) -> list[str]:
        return [f"FAKE-PROC: {t[:80]}" for t in texts]

    async def digest_session(
        self,
        turns: list[dict[str, Any]],
        *,
        known_facts: list[str] | None = None,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        head = str(turns[0].get("content") or "")[:80] if turns else ""
        return {
            "title": f"FAKE-TITLE({len(turns)})",
            "summary": f"FAKE-SUMMARY({len(turns)} turns): {head}".ljust(20, "."),
            # Worded distinctly from the FAKE-FACT text below ON PURPOSE.
            # Both embed {head}; at VECTOR_DIM=384 the FakeEmbedder hashing trick
            # otherwise pushes two prefix-only-different strings over the 0.90
            # semantic-dedup threshold (0.91 vs 0.89 at 1024), collapsing the typed
            # 'decision' + 'preference' facts into one. Fixture artifact only — real
            # embeddings are semantic, and real decisions/preferences read differently.
            "key_decisions": [f"FAKE-DECISION resolved as the chosen approach: {head}"]
            if turns
            else [],
            "facts": [{"text": f"FAKE-FACT: {head}", "type": "preference", "confidence": 0.8}]
            if turns
            else [],
            "entities": [{"name": "FakeEntity", "type": "tool"}] if turns else [],
            "relations": [
                {"source": "FakeEntity", "target": "FakeEntity2", "type": "uses", "weight": 1.0}
            ]
            if turns
            else [],
            "procedures": [f"FAKE-PROC: {head}"] if turns else [],
        }

    async def complete_adjudication(self, system: str, prompt: str, *, max_tokens: int) -> str:
        """One well-formed DISTINCT verdict per pair in *prompt* — the inert answer.

        Shape-correct rather than empty on purpose: an empty reply would exercise the
        parse-failure path on every ingest, hiding the apply path behind a fail-open. A
        test that wants a real verdict monkeypatches this method.
        """
        verdicts = "\n".join(
            f'<verdict pair="{attrs.get("index", "")}" stored="0" decision="DISTINCT"'
            ' confidence="1.0"/>'
            for attrs, _body in _xml_blocks(prompt, "pair")
        )
        return f"<adjudication>\n{verdicts}\n</adjudication>"


Summarizer = ExtractiveSummarizer | ApiSummarizer | FakeSummarizer
# Providers that can answer a batched dedup adjudication. NOT the same
# question as _is_llm_summarizer (which asks "does this spend money", the Deep-memory
# gate): FakeSummarizer answers adjudications deterministically and is a first-class
# test provider, while ExtractiveSummarizer has no completion seam at all — a chain that
# resolves to it alone leaves the adjudicator unavailable and dedup fails open.
AdjudicationCapable = ApiSummarizer | FakeSummarizer


def adjudication_capable(candidates: list[Summarizer]) -> list[AdjudicationCapable]:
    """*candidates*, narrowed to those exposing ``complete_adjudication``, order preserved."""
    return [
        c for c in candidates if isinstance(c, (ApiSummarizer, FakeSummarizer))
    ]


SUPPORTED_SUMMARIZER_PROVIDERS: frozenset[str] = frozenset({"anthropic", "gemini", "openai"})

# Mirrors the host application's anthropic, gemini and openai provider DEFAULT_BASE_URL
# values — duplicated rather than imported so memory/ doesn't pick up a new dependency
# on the host's provider modules.
_PROVIDER_DEFAULT_BASE_URL: dict[str, str] = {
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai": "https://api.openai.com/v1",
}

_summarizer: Summarizer | None = None
_summarizer_loaded = False
_summarizer_degraded = False


def protocol_for_provider(provider: str) -> str:
    """Wire protocol for a summarizer provider: "anthropic"
    speaks its native Messages API; "gemini" (via its ``/openai`` compat layer)
    and "openai" itself both speak the OpenAI-compatible chat/completions
    transport. Public so the gateway's Test-button route can reuse it."""
    return "anthropic" if provider == "anthropic" else "openai"


def normalize_provider_base_url(provider: str, base_url: str | None) -> str:
    """Resolve *base_url* to a concrete endpoint for *provider*: falls back to
    its known default when unset, and appends Gemini's OpenAI-compat ``/openai``
    suffix if not already present (confirmed against
    https://ai.google.dev/gemini-api/docs/openai). Shared by
    ``build_api_summarizer`` and the ``provider-key`` resolver
    (``memory/ingestion/consolidation.py``) so a provider key with no explicit baseUrl
    override still resolves to the real upstream endpoint everywhere — not just
    when routed through ``build_api_summarizer``.
    """
    base = (base_url or _PROVIDER_DEFAULT_BASE_URL.get(provider, "")).rstrip("/")
    if provider == "gemini" and not base.endswith("/openai"):
        base = f"{base}/openai"
    return base


def build_api_summarizer(
    *,
    provider: str,
    base_url: str | None,
    api_key: str,
    model: str,
    max_tokens: int | None = None,
    guard_base_url: bool = False,
    key_id: str = "",
    user_id: str | None = None,
) -> ApiSummarizer:
    """Construct an ``ApiSummarizer`` for *provider*, normalizing its base URL.

    Shared by the ``keySource="raw"`` config path (``build_summarizer_from_config``
    below) and the resolved-key paths (``provider-key``/``inbound-key``, see
    ``memory/ingestion/consolidation.py``) so both build byte-identical
    requests for a given provider.
    """
    return ApiSummarizer(
        base_url=normalize_provider_base_url(provider, base_url),
        api_key=api_key,
        model=model,
        max_tokens=max_tokens,
        protocol=protocol_for_provider(provider),
        guard_base_url=guard_base_url,
        provider=provider,
        key_id=key_id,
        user_id=user_id,
    )


def build_summarizer_from_config(cfg: dict[str, Any], *, user_id: str | None = None) -> Summarizer | None:
    """Build a per-user Summarizer from a stored config row.

    *cfg* is the raw per-candidate dict shape ``summarizer_config.get_chain_raw()``
    returns (``provider``/``baseUrl``/``apiKey``/``model``/``maxTokens`` —
    camelCase, matching the repo and the self-service API request-body
    convention). This is the ``keySource="raw"`` path: a pasted apiKey, with
    protocol derived from provider via ``build_api_summarizer``. The baseUrl is
    optional: an absent one resolves to the provider default through
    ``build_api_summarizer``. A missing apiKey or model, or an unrecognized
    provider, returns None so the caller falls back to the module-wide
    ``get_summarizer()`` singleton.
    """
    if (
        cfg.get("provider") in SUPPORTED_SUMMARIZER_PROVIDERS
        and cfg.get("apiKey")
        and cfg.get("model")
    ):
        return build_api_summarizer(
            provider=cfg["provider"],
            base_url=cfg.get("baseUrl"),
            api_key=cfg["apiKey"],
            model=cfg["model"],
            max_tokens=cfg.get("maxTokens"),
            # raw keySource: baseUrl is member-supplied → re-validate at worker
            # use-time (the provider-key/inbound-key paths in _summarizer_for_cfg
            # build system-constructed bases and stay unguarded).
            guard_base_url=True,
            user_id=user_id,
        )
    return None


def get_summarizer() -> Summarizer | None:
    """Lazy singleton: build the configured summarizer once, fail-open to None.

    An explicit ``memory_summarizer_provider`` is honoured as written. Unset resolves to the
    ``api`` provider when an instance endpoint key is configured (the MemTrunk-proxy endpoint)
    and to ``ExtractiveSummarizer`` marked degraded otherwise, so consolidation keeps
    producing digests instead of stalling on an empty chain, and the state is announced
    (``summarizer_degraded``, one startup warning, ``/healthz``, ``memory_status``)."""
    global _summarizer, _summarizer_loaded, _summarizer_degraded
    if _summarizer_loaded:
        return _summarizer
    _summarizer_loaded = True

    settings = get_settings()
    provider = settings.memory_summarizer_provider
    if not provider and settings.memory_summarizer_api_key:
        provider = "api"
    if provider == "extractive":
        _summarizer = ExtractiveSummarizer()
    elif not provider:
        _summarizer = ExtractiveSummarizer()
        _summarizer_degraded = True
        logger.warn(
            "[memory] no LLM endpoint configured (MEMORY_SUMMARIZER_API_KEY unset): digests fall "
            "back to deterministic extractive summaries with no facts or procedures (degraded)"
        )
    elif provider == "api":
        if settings.memory_summarizer_api_key:
            _summarizer = ApiSummarizer(protocol=settings.memory_summarizer_protocol)
            logger.info("[memory] api-key summarizer enabled")
        else:
            logger.warn(
                "[memory] summarizer provider 'api' configured without "
                "MEMORY_SUMMARIZER_API_KEY — consolidation LLM work disabled"
            )
            _summarizer = None
    elif provider == "fake":
        _summarizer = FakeSummarizer()
    else:
        _summarizer = None
    return _summarizer


def summarizer_degraded() -> bool:
    """True when the instance default resolved to extractive only because nothing was configured."""
    get_summarizer()
    return _summarizer_degraded


def llm_endpoint_configured() -> bool:
    """Whether the instance default is an LLM endpoint (the ``api`` provider with its key)."""
    return isinstance(get_summarizer(), ApiSummarizer)


def effective_summarizer_provider() -> str:
    """The provider name the instance default resolved to ('' when it resolved to none)."""
    match get_summarizer():
        case ApiSummarizer():
            return "api"
        case ExtractiveSummarizer():
            return "extractive"
        case FakeSummarizer():
            return "fake"
        case _:
            return ""


def reset_summarizer_for_testing() -> None:
    """Reset the lazy singleton so the next call rebuilds from current settings."""
    global _summarizer, _summarizer_loaded, _summarizer_degraded
    _summarizer = None
    _summarizer_loaded = False
    _summarizer_degraded = False


__all__ = [
    "ENTITY_TYPES",
    "KNOWLEDGE_TYPES",
    "SUPPORTED_SUMMARIZER_PROVIDERS",
    "ApiSummarizer",
    "ExtractiveSummarizer",
    "FakeSummarizer",
    "Summarizer",
    "build_api_summarizer",
    "build_summarizer_from_config",
    "effective_summarizer_provider",
    "get_summarizer",
    "instance_gateway_url",
    "llm_endpoint_configured",
    "parse_digest_xml",
    "probe_api_summarizer",
    "protocol_for_provider",
    "reset_summarizer_for_testing",
    "summarizer_degraded",
]
