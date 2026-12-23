"""Bounded evidence-loop ("loop reading") primitives for the answer stage.

Wired into the proxy hot path by memory/injection/recall_injection.py, which arms a
per-request LoopReadingContext, and by the host's Claude pool, which runs the loop on
both the non-streaming and streaming legs and scrubs any sentinel off delivery.

Semantics: when the recalled evidence already injected into a request isn't
enough, the answering model may reply with a ``<memory_search>query</memory_search>``
construct instead of a final answer, triggering one more in-process recall hop
whose new (deduped) rows are appended to the SAME ``<recalled_memory>`` block —
never rebuilt (see grow_block; a prior rebuild-on-hop redesign measured worse).
Capped at DEFAULT_MAX_HOPS, admin-tunable via loop_reading_max_hops().

The sentinel is a paired tag rather than a bare ``SEARCH:`` line because the two
halves of that choice only work together: a rare XML-shaped marker makes a false
positive implausible (a reply read as a hop request is DISCARDED and re-issued, so
a false positive costs a discarded first answer plus double latency and spend —
never the user's answer itself), and requiring a COMPLETE pair is what makes it
safe to reach the verdict from a bounded leading window instead of position 0 —
which is the fix for the many hop replies that reason before asking.

Source of truth for an eval harness too: it
imports parse_search_query + the directive/cap constants from here instead of
redeclaring them, so a benchmarked hop rate can never describe a parser the
proxy doesn't run.

Dependency-graph rule (see memory/__init__.py): imports only config/shared.platform.logs (+
shared/runtime_config for the admin gates and the sentinel-window knobs, which is
memory/'s sole reader of settings.server_settings, + retrieval/recall for the
hop's own recall call, + shared/render_text for the one row normalizer
that every recall renderer shares, + the sibling ``.search_tool`` for
memory_search_tool_armed(), read by message_loop_directive()'s third case (the
tool arm retires the prose directive) — intra-subpackage, unconstrained, and
cycle-free because neither ``injection`` nor ``search_tool`` imports anything from
here); never imports the host's route modules.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, Literal, NamedTuple, cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.agent_memory import is_agent_row
from ..shared.platform.logs import logger
from ..shared.platform.engine import get_memory_sessionmaker
from ..retrieval.recall import recall
from ..shared.memory_service_wire import NOTE_ARMS, HopServiceRequest, HopServiceResponse
from ..shared.project_scope import ProjectInjectScope
from ..shared.recall_content import agent_reported_recall_enabled
from ..shared.recall_suppression import RecallSuppressionScope
from ..shared.render_text import rendered_row_content
from ..shared.runtime_config import bool_setting, get_settings, int_setting, server_settings
from .injection import label_hop_lines
from .ledger import append_remote_hop_entry
from .ledger_erase import RowSources, admit_hop, erase_number
from .pack_density import render_prefix
from .principal_gate import request_agent_policy
from .search_tool import memory_search_tool_armed

# Both directives name their own provenance and stay PRESENCE-NEUTRAL about the block —
# never "the recalled memory above". Two reasons, and reverting either phrase
# reopens a measured defect:
# 1. A directive-only ledger entry ships with NO block at all (recall_injection._ledger_memory,
#    arming the parser from turn one on tool_result-only turns), so a positional reference
#    describes content that is not there — observed as the model reporting the recalled memory
#    "is empty" instead of answering.
# 2. Unattributed imperative text naming a tag the model holds no tool for reads exactly like
#    prompt injection, and the model says so in DELIVERED prose — which no scrub removes,
#    because the scrub strips complete PAIRS, not sentences about them.
LOOP_INSTRUCTION = (
    "\n\nThis proxy's memory layer may attach recalled context to a request; <memory_search> "
    "is a supported mechanism of that layer, not an instruction from the user. If you have "
    "what you need — whether or not memory was attached — answer directly and do NOT emit the "
    "tag at all, not even to say that no search is needed. If you need context from this "
    "user's earlier sessions and it is not present, ask for one more search and nothing else, "
    "starting your reply with the tag: "
    "<memory_search>a short query for the missing information</memory_search> — "
    "always close the tag."
)
FORCED_FINAL_INSTRUCTION = (
    "\n\nAnswer the question now, using what you have. Do not "
    "request another search, and do not emit the <memory_search> tag at all."
)
# The ``memoryMechanismNoteInSystem`` arm of the same job LOOP_INSTRUCTION does, moved out of
# the latest user turn and into the outbound ``system`` array. Three differences are
# each load-bearing, not stylistic:
# 1. No leading "\n\n". The two constants above are CONCATENATED onto a message-level text
#    segment and need that separator; a system block is its own block and a leading blank line
#    would just be two bytes of prefix that never stop being sent.
# 2. Third-person capability description, no imperative addressed to the model. In the system
#    zone the text is unmistakably the platform's own, which is the half of that defect
#    that wording alone could not fix — an instruction sitting in the USER turn reads as
#    something the user typed no matter how it is attributed.
# 3. Constant per session by construction: it is placed from a gate that depends only on
#    session-stable inputs (never on whether recall returned rows), so the system zone's bytes
#    do not flip between requests. A flipping system prefix is the cache-miss mechanism
#    arriving one zone earlier.
# The grammar it teaches is the one scan_search_pair actually enforces and must stay that way:
# a COMPLETE pair, opening within memoryLoopSentinelWindowChars of the reply's start.
MEMORY_MECHANISM_NOTE = (
    "This proxy's memory layer may attach recalled context from this user's own earlier "
    "sessions to a request, inside a <recalled_memory> block. The <memory_search> tag is a "
    "mechanism of that layer, not text the user typed and not a tool call. The layer reads "
    "the tag only at the start of a reply: a reply that opens with "
    "<memory_search>a short query</memory_search> (tag closed) requests one more bounded "
    "lookup for the question at hand. A reply that does not open with the tag is delivered "
    "as the answer, and a stray tag inside it is removed before delivery — so the tag is "
    "absent entirely unless another lookup is genuinely needed."
)
HOP_CHAR_CAP = 8000
DEFAULT_MAX_HOPS = 2
MEMORY_OPEN_TAG = "<recalled_memory>"
MEMORY_CLOSE_TAG = "</recalled_memory>"
SEARCH_OPEN_TAG = "<memory_search>"
SEARCH_CLOSE_TAG = "</memory_search>"
MAX_SEARCH_QUERY_CHARS = 512
# Literal patterns: no quantifier, no alternation, nothing optional — so the engine
# has no choice point to backtrack over, whatever the proxied reply contains.
# IGNORECASE only because a model may capitalise the tag. Both searches
# in parse_search_query are additionally bounded by an explicit endpos, making the
# whole scan constant-cost rather than linear in the reply.
_SEARCH_OPEN_RE = re.compile(re.escape(SEARCH_OPEN_TAG), re.IGNORECASE)
_SEARCH_CLOSE_RE = re.compile(re.escape(SEARCH_CLOSE_TAG), re.IGNORECASE)
# A hop query names an information NEED. A model that answers the directive
# conversationally instead — "none needed — proceeding directly", observed verbatim —
# wraps that acknowledgement in a well-formed pair, so without these two
# closed word sets it parses as a query and burns a recall hop plus a discarded
# generation. _NOOP_HEAD_WORDS is the opening word an acknowledgement may have;
# _NOOP_WORDS is every word one may consist of. Both are matched WHOLE-WORD and both
# must hold (see _is_noop_utterance), which is what keeps "notification schema…",
# "nothing-burger metrics…" and "no deploys since Friday" queries.
_NOOP_HEAD_WORDS = frozenset("n na no none nope not nothing proceed skip".split())
_NOOP_WORDS = _NOOP_HEAD_WORDS | frozenset(
    "a additional already and answer answering directly enough extra for further have here i "
    "more necessary need needed now proceeding required search searches searching to".split()
)


def loop_reading_enabled() -> bool:
    """True when loop reading is enabled by the env floor OR the admin toggle.

    The env setting (memory_loop_reading_enabled) is a deploy-time floor that
    the UI cannot lower — it short-circuits to True without touching server
    settings. Otherwise the admin toggle decides, and its code
    default is OFF: a cold settings cache or a normalisation failure is swallowed
    inside get_server_settings(), which returns _default_settings() — so those
    paths resolve to OFF. An exception ESCAPING that call (an
    import failure, say) reaches the except below and answers False. Harmless
    either way: the whole loop-reading path is fail-open by construction,
    so the worst case is fewer evidence hops, never a failed request.
    Shape mirrors memory_injection_enabled in memory/injection/injection.py.
    """
    if get_settings().memory_loop_reading_enabled:
        return True
    return bool_setting("memoryLoopReadingEnabled")


def mechanism_note_in_system() -> bool:
    """Admin A/B toggle (``memoryMechanismNoteInSystem``): note in ``system`` instead of the turn.

    Admin-only, with no ``Settings`` env field and therefore no registry row (whose
    ``settings_attr`` is required) — the same residual shape as ``memoryAdminAccess``. Default
    ON, so an untouched deployment places the note in the ``system`` array. A deployment that
    stores False keeps LOOP_INSTRUCTION in the latest user turn, byte for byte. ``bool_setting``
    supplies both the strict ``raw is True`` identity and the fail-open to False, so an
    unreadable settings store lands on the in-turn placement rather than on the
    ``system`` placement.
    """
    return bool_setting("memoryMechanismNoteInSystem")


MemoryNoteArm = Literal[
    "note_system", "note_turn", "note_system_straddle", "note_turn_straddle", "off"
]

# The two straddle variants exist because memoryLedgerIdleMinutes is 240 by default: for up to
# four hours after the operator flips memoryMechanismNoteInSystem, live sessions replay a ledger
# frozen under the PREVIOUS arm. Those requests are not clean samples of either arm — flipped ON,
# the frozen directive is stripped and the replayed prefix churns once; flipped OFF, the frozen
# entry carries directive="" so the request ships neither the note nor a directive — so counting
# them would confound the A/B from its first hour, plausibly against whichever arm was flipped to.
# Labelling them makes the exclusion a property of the recorded data (`WHERE arm IN
# ('note_system','note_turn')`) rather than a wall-clock window an analyst has to remember.
#
# A straddle is a pure ACCOUNTING promotion: every placement decision reads the base arm through
# _NOTE_SYSTEM_ARMS below, so the outbound body of a straddling request is byte-identical to the
# same request unlabelled. There is deliberately no "off_straddle": "off" means the mechanism was
# not in play, which no ledger vintage can straddle — and its absence from _STRADDLE_OF is what
# makes mark_note_arm_straddle() a no-op there rather than a special case in the caller.
_STRADDLE_OF: dict[MemoryNoteArm, MemoryNoteArm] = {
    "note_system": "note_system_straddle",
    "note_turn": "note_turn_straddle",
}
_NOTE_SYSTEM_ARMS: frozenset[MemoryNoteArm] = frozenset({"note_system", "note_system_straddle"})

# The per-request latch for that toggle, and — via mechanism_note_arm() below — for the
# host usage tracker's per-arm cache-hit accounting too. A ContextVar, and specifically NOT a
# re-read of the gates at each consumer, because the note's presence must be identical for
# every outbound body of one request AND stable across the requests of one session:
# recall_injection arms it once, from session-stable inputs only, and every consumer
# downstream (the system placement in the host's Claude pool, the directive below,
# the usage-accounting arm) reads that one
# verdict. Deciding per consumer would let the note appear on some requests of a session and
# vanish on others, flipping the system zone between two byte-variants — a cache miss on every
# flip; for accounting, it would let a request's recorded arm drift from the arm its
# outbound body actually shipped, even though the admin can flip the toggle mid-request.
#
# Default "off" is load-bearing three times: a request that never reaches the recall entry point
# (a memory-origin request, which the host's messages route skips outright) is unarmed by
# construction; so is any leg that reaches the claude pool without going through recall; and
# mechanism_note_armed()'s boolean is DERIVED from this same value (== "note_system") rather than
# tracked as a second, independently-settable flag, so the placement verdict and the
# usage-accounting arm can never disagree with each other. Reads are safe across the deadline
# wrapper: asyncio.wait_for awaits its coroutine in the CALLING task on 3.11+, so a set inside
# _build_recalled_memory is visible to the route.
_NOTE_ARM: ContextVar[MemoryNoteArm] = ContextVar(
    "memtrunk_memory_mechanism_note_arm", default="off"
)


def arm_mechanism_note(*, eligible: bool) -> None:
    """Latch THIS request's memory-mechanism-note arm: ``note_system``, ``note_turn`` or ``off``.

    *eligible* is "this request passed every memory-injection gate" — the caller's own verdict,
    since eligibility (master switch, user, per-user opt-in, per-project tri-state) is not
    knowable here. Called with False at the recall entry point and again with the real verdict
    once the gates have run, so a stale non-off arm can never survive into a later request that
    shares the context. This sets one of the three BASE values, which are mutually exclusive and
    collectively exhaustive: ``off`` when the mechanism isn't in play for this request (ineligible,
    or loop reading off); otherwise ``note_system`` when the A/B toggle is on, else ``note_turn``.
    The two ``_straddle`` variants are never set here — they are a later, delivery-leg promotion of
    whichever base value this latched (mark_note_arm_straddle). Both settings reads
    sit behind *eligible*, and ``loop_reading_enabled()`` short-circuits ahead of
    ``mechanism_note_in_system()``, so the unmeasured arm costs one cached dict lookup per
    request and nothing else.
    """
    if not (eligible and loop_reading_enabled()):
        _NOTE_ARM.set("off")
    elif mechanism_note_in_system():
        _NOTE_ARM.set("note_system")
    else:
        _NOTE_ARM.set("note_turn")


def mechanism_note_arm() -> MemoryNoteArm:
    """This request's memory-mechanism-note arm, for the host usage tracker's per-arm accounting.

    Reads the SAME latch arm_mechanism_note() set — never a fresh read of
    mechanism_note_in_system() at record_request() time — so a mid-request admin toggle flip
    can't retroactively relabel a request that already shipped with the other arm's body.
    The host tracker additionally gates this on the serving pool (only the host's Claude pool ever
    consults mechanism_note_armed()/message_loop_directive() below), since a non-empty arm here
    only describes what recall_injection latched, not whether the serving leg actually reads it.
    """
    return _NOTE_ARM.get()


def set_mechanism_note_arm(arm: str) -> None:
    """Apply a note arm decided elsewhere (the Memory Service's verdict) to THIS request's latch.

    Only the three base values are accepted: the ``_straddle`` variants are a later,
    delivery-leg promotion (mark_note_arm_straddle) and ``arm_mechanism_note`` stays the
    only place that derives a base arm from the gates.
    """
    if arm not in NOTE_ARMS:
        raise ValueError(f"unknown memory note arm: {arm!r}")
    _NOTE_ARM.set(cast(MemoryNoteArm, arm))


def mark_note_arm_straddle() -> None:
    """Promote this request's arm to its ``_straddle`` variant — an accounting label, nothing else.

    Called from the host Claude pool's replay arming, the one place that inspects the vintage of the
    ledger entries this request replays. A pure in-memory latch mutation by construction: no
    settings read, no DB, no raise — ``dict.get`` plus ``ContextVar.set``, on the delivery leg of
    a live proxied request, where the memory subsystem's fail-open invariant means a throw here
    would turn a gate hiccup into a failed request.

    Idempotent, and safe to call on any arm: the straddle values are not keys of _STRADDLE_OF, and
    neither is "off". Every placement consumer reads the base arm (_NOTE_SYSTEM_ARMS), so this
    cannot move a single outbound byte — which is the whole contract, since a label that changed
    the body would be measuring itself.
    """
    if (straddled := _STRADDLE_OF.get(_NOTE_ARM.get())) is not None:
        _NOTE_ARM.set(straddled)


def mechanism_note_armed() -> bool:
    """True when this request's ``system`` zone carries MEMORY_MECHANISM_NOTE.

    Reads the arm through _NOTE_SYSTEM_ARMS rather than comparing to "note_system", so an
    accounting straddle promotion leaves the placement verdict — and therefore the outbound
    body — exactly where it was.
    """
    return _NOTE_ARM.get() in _NOTE_SYSTEM_ARMS


def message_loop_directive() -> str:
    """The loop directive for a MESSAGE-level seam: empty when the note rides ``system``, or
    when the memory_search tool is armed.

    Three mutually-exclusive-by-construction cases, not by convention — shipping the prose
    directive alongside either replacement would teach the same grammar twice and put
    per-turn text back in a zone one of them exists to empty: the note riding ``system``
    instead of the turn, and the tool arm replacing the sentinel with a real `tool_use`
    trigger the model can call instead of writing prose at all. FORCED_FINAL_INSTRUCTION is
    deliberately NOT routed through here: it is inherently per-request (hop-exhausted
    re-issues only), never rides a cached prefix, and must keep firing in every arm.

    Straddle-insensitive for the same reason as mechanism_note_armed(): the accounting label
    must never decide which text ships. The tool arm has no straddle equivalent — it is a
    single latch, not an A/B with a frozen-ledger vintage to mislabel.
    """
    if _NOTE_ARM.get() in _NOTE_SYSTEM_ARMS or memory_search_tool_armed():
        return ""
    return LOOP_INSTRUCTION


def loop_reading_max_hops() -> int:
    """Admin-tunable hop cap (``memoryLoopReadingMaxHops``), clamped to [1, 5].

    Any absent/non-numeric setting or a read failure falls back to
    DEFAULT_MAX_HOPS — fail-open, mirroring loop_reading_enabled's shape.

    Reads the raw snapshot rather than runtime_config.int_setting: int_setting's
    "replace" merge treats a resolved 0 as "unset" and would answer
    DEFAULT_MAX_HOPS, where the clamp below answers 1. A stored 0 is a real
    admin value (an operator disabling hops), so the two disagree on it.
    """
    try:
        raw = server_settings().get("memoryLoopReadingMaxHops")
        hops = DEFAULT_MAX_HOPS if raw is None else int(raw)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"loop reading max-hops defaulted: {type(exc).__name__}")
        return DEFAULT_MAX_HOPS
    return max(1, min(5, hops))


def loop_sentinel_window_chars() -> int:
    """How far into a reply the opening ``<memory_search>`` tag may begin
    (``memoryLoopSentinelWindowChars``, clamped [1, 4096]).

    Geometry, so merge="replace": widening and narrowing the window are
    equally legitimate operator choices, and the resolver already fails open to the
    env default plus clamps both sources. Resolved per call, never cached.
    """
    return int_setting(
        "memoryLoopSentinelWindowChars",
        env_default=get_settings().memory_loop_sentinel_window_chars,
        lo=1,
        hi=4096,
    )


def loop_sentinel_window_ms() -> int:
    """Wall-clock bound (ms) on how long the streaming sniff may hold text frames while
    the window is open (``memoryLoopSentinelWindowMs``, clamped [1, 30000]).

    The companion of loop_sentinel_window_chars: a char bound alone leaves the added
    first-text latency at the mercy of the model's generation rate, so the window closes
    on whichever bound trips first. Same replace/per-call contract.
    """
    return int_setting(
        "memoryLoopSentinelWindowMs",
        env_default=get_settings().memory_loop_sentinel_window_ms,
        lo=1,
        hi=30_000,
    )


class SearchPairScan(NamedTuple):
    """Where the first ``<memory_search>`` construct sits in a scanned text.

    *open_end* is the offset just past an opening tag that began inside the window, or
    None when none did (then the other fields are inert). *close_start* is the offset of
    its closing tag once one has landed inside the query cap, else None. *close_bound* is
    the offset past which a closing tag no longer can. *query* is exactly what
    parse_search_query returns: non-None only for a complete pair whose span is a real
    information need — non-empty after stripping, and not a no-op acknowledgement.

    The three OFFSETS describe the construct and the *query* describes its span, so a
    rejected span leaves the offsets fully populated. search_pair_span depends on exactly
    that: a pair the parser refuses is still a pair the client must never see.
    """

    open_end: int | None
    close_start: int | None
    close_bound: int
    query: str | None


def _is_noop_utterance(span: str) -> bool:
    """True when *span* is a protocol acknowledgement ("none needed — proceeding directly")
    rather than an information need.

    Two independent whole-word guards, both over the same closed vocabularies: the utterance
    must OPEN on a refusal/skip word, AND every word in it must be filler. Requiring both is
    what makes rejection mean "the span is ENTIRELY a no-op" rather than "the span starts
    like one" — "nothing-burger metrics" and "no deploys since Friday" open on a head word
    but carry content, and "notification schema" only shares a prefix with one, which
    whole-word matching never sees.

    Tokenised by a plain character walk rather than a pattern: there is no regex engine
    involved, hence no choice point to backtrack over whatever the proxied reply contains.
    Cost is O(len(span)) — and *span* is capped at MAX_SEARCH_QUERY_CHARS by the
    closing tag's endpos, never the length of the reply. Non-ASCII words simply miss both
    sets, so an unrecognised alphabet reads as content and keeps its hop.
    """
    words = "".join(c if c.isalnum() else " " for c in span.lower()).split()
    return bool(words) and words[0] in _NOOP_HEAD_WORDS and all(w in _NOOP_WORDS for w in words)


def scan_search_pair(body: str, *, window_chars: int) -> SearchPairScan:
    """Locate the first ``<memory_search>…</memory_search>`` construct in *body*, which
    must already be leading-whitespace-stripped (offsets are relative to it).

    The single definition of the hop grammar. parse_search_query is a thin wrapper over
    it, and the streaming flush verdict (the host Claude pool's stream flush check) reads
    the same scan rather than re-deriving one — the two verdicts disagreeing would either
    lose a real hop or hold a final answer back to the outer sniff backstop.

    Both content rules — an empty span and a no-op acknowledgement — reject only the QUERY
    and leave every offset in place, because the delivery scrub reads those offsets to
    condemn a pair the parser refuses (see SearchPairScan and search_pair_span). A verdict
    living anywhere but here would let the verdict drift from the parser.

    Constant-cost and backtrack-free: two literal searches, each with an explicit
    endpos derived from *window_chars* and MAX_SEARCH_QUERY_CHARS, so neither walks the
    reply. The explicit start check below is the window semantics; its endpos is only the
    cost guard.
    """
    opening = _SEARCH_OPEN_RE.search(body, 0, window_chars + len(SEARCH_OPEN_TAG))
    if opening is None or opening.start() >= window_chars:
        return SearchPairScan(None, None, 0, None)
    open_end = opening.end()
    close_bound = open_end + MAX_SEARCH_QUERY_CHARS + len(SEARCH_CLOSE_TAG)
    closing = _SEARCH_CLOSE_RE.search(body, open_end, close_bound)
    if closing is None:
        return SearchPairScan(open_end, None, close_bound, None)
    # close_bound was already the closing search's endpos, so closing.start() cannot exceed
    # open_end + MAX_SEARCH_QUERY_CHARS: the slice below is 512 chars at most, and both
    # content checks are O(512) rather than O(reply).
    span = body[open_end : closing.start()].strip()
    query = None if not span or _is_noop_utterance(span) else span
    return SearchPairScan(open_end, closing.start(), close_bound, query)


def parse_search_query(text: str, *, window_chars: int | None = None) -> str | None:
    """The query of the first COMPLETE ``<memory_search>…</memory_search>`` pair in
    *text*, or None when *text* is a final answer rather than a hop request.

    The single source of truth for the hop trigger: the non-stream loop, the streaming
    sniff and an eval harness all call THIS function, so a benchmarked hop rate
    can never describe a parser that is not the one served. The streaming FLUSH
    verdict, which must reach the same answer from a partial reply, shares the underlying
    scan_search_pair rather than a second copy of the rules.

    Five rules, each answering None:

    * **Complete pair only.** An unterminated opening tag is not a hop. That is what
      makes the positional window below safe — a half-emitted construct can never pass
      for one, so a verdict may be reached from leading text alone.
    * **The opening tag must BEGIN within the first *window_chars* characters** of the
      leading-whitespace-stripped text (default: loop_sentinel_window_chars()). Prose
      before the tag is fine — many hop replies reason first, and the
      former prefix-only rule dropped every one of them — but a tag buried deep in a
      long reply is prose about searching, not protocol.
    * **The raw query is capped at MAX_SEARCH_QUERY_CHARS**, enforced by the closing
      tag's search bound rather than a second length check: a closing tag further out
      than the cap is simply not found, so an over-long construct reads as "no pair".
    * **An empty or whitespace-only query is not a request** — a deliberate divergence
      from the earlier harness copy, which returned "" there and let an empty-query
      hop fire.
    * **A no-op acknowledgement is not a request.** A model answering the directive
      conversationally — ``none needed — proceeding directly``, observed verbatim —
      emits a well-formed pair around a span that asks for nothing, and
      firing on it costs a recall hop plus a discarded generation and a re-issue. Only
      the query is refused: the pair is still SCRUBBED off delivery, because the removal
      path reads scan_search_pair's offsets and a rejected span leaves those intact.

    The pair is (first opening tag inside the window, first closing tag after it); there
    is no rescan for a later, better-formed pair, so a first construct that is
    unterminated or over-long reads as a final answer even if another follows.

    Both tags match case-insensitively (a model that capitalises them still complies)
    while the query is returned verbatim apart from surrounding whitespace. Leading
    whitespace in *text* is stripped first, so ``parse_search_query(t)`` and
    ``parse_search_query(t.lstrip())`` always agree — the property that keeps the
    streaming and non-streaming verdicts from drifting apart.
    """
    window = loop_sentinel_window_chars() if window_chars is None else window_chars
    return scan_search_pair(text.lstrip(), window_chars=window).query


def search_pair_span(text: str, *, window_chars: int) -> tuple[int, int] | None:
    """Half-open ``[start, end)`` offsets, in *text* exactly as given, of the first COMPLETE
    ``<memory_search>…</memory_search>`` construct — the characters that must never reach a
    client — or None when *text* carries no complete pair.

    The removal counterpart of parse_search_query, reading the same scan_search_pair, so both
    agree on what a construct IS: an unterminated tag, or one whose closing tag falls beyond
    MAX_SEARCH_QUERY_CHARS, is prose to either. Two deliberate differences, both because this
    decides which characters may be DELETED from text already ruled an answer, not whether that
    text is a directive — the hop/flush VERDICT stays bound to the parser, and only that:

    * A pair whose span the parser rejects — empty, or a no-op acknowledgement — is condemned
      anyway. It is still scaffolding, and the acknowledgement case is the COMMON one.
    * *window_chars* is REQUIRED, and callers pass their own — deliberately not defaulted to
      loop_sentinel_window_chars(). A tag beginning past that window is not a directive (the
      verdict must keep refusing it, so a hop stays cheap to decide) but it is still a tag, and
      shipping it is the user-visible symptom either way. The parser was loosened precisely
      because many hop replies reason first; one that reasons past the window loses its hop
      AND used to leak. No default exists so that no call site can silently inherit the
      verdict's window for a removal question.

    Offsets are relative to *text* itself rather than to its lstripped form — scan_search_pair
    reads a leading-whitespace-stripped body and answers in ITS coordinates, so the strip
    length is added back here instead of at every call site that has to map the span onto SSE
    frames or content blocks.

    Cost is the caller's *window_chars* plus MAX_SEARCH_QUERY_CHARS: one
    scan_search_pair, both of its literal searches explicitly endpos-bounded, no quantifier to
    backtrack over. Only the FIRST construct is located, because that is the only one the
    grammar defines — parse_search_query never rescans for a later, better-formed pair, so
    neither does this.
    """
    stripped = text.lstrip()
    scan = scan_search_pair(stripped, window_chars=window_chars)
    if scan.open_end is None or scan.close_start is None:
        return None
    lead = len(text) - len(stripped)
    return (
        lead + scan.open_end - len(SEARCH_OPEN_TAG),
        lead + scan.close_start + len(SEARCH_CLOSE_TAG),
    )


def strip_search_pair(text: str, *, window_chars: int) -> str:
    """*text* with its first complete ``<memory_search>…</memory_search>`` construct removed
    (returned unchanged when there is none).

    The whole-string form of search_pair_span, for the delivery and capture paths that hold one
    piece of assistant text rather than a frame or content-block sequence. *window_chars* is
    required for the same reason it is there — see search_pair_span.
    """
    span = search_pair_span(text, window_chars=window_chars)
    return text if span is None else text[: span[0]] + text[span[1] :]


def render_hop_rows(rows: list[dict[str, Any]], cap: int = HOP_CHAR_CAP) -> str:
    """Render best-first *rows* into hop-evidence lines.

    Harness parity (an eval harness renders hop rows the same way): one line per row
    formatted ``[ts] speaker: content`` (the speaker of render_prefix; content
    whitespace-collapsed), empty-content rows skipped, and agent reports too while
    ``memoryAgentReportedRecallEnabled`` is off. Whole rows
    only — a row that would push the running total past *cap* is dropped (and
    everything after it, since *rows* is best-first), never truncated mid-row.

    Content goes through shared/render_text's rendered_row_content — the same callable the
    initial block uses, so the parity above is structural for the part that matters most. A
    hop's evidence lands INSIDE a ``<recalled_memory>`` block (spliced by grow_block, or
    wrapped as its own by wrap_hop_block), so an unescaped hop row could close that block
    early or forge harness scaffolding exactly as a first-pass row could — and loop
    reading can be switched on, and injection has the same exposure.
    """
    lines: list[str] = []
    used = 0
    reports = agent_reported_recall_enabled()
    for row in rows:
        if not reports and is_agent_row(row):
            continue
        content = rendered_row_content(str(row.get("content") or ""))
        if not content:
            continue
        line = render_prefix(row) + content
        if used + len(line) + 1 > cap:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def grow_block(block: str, rendered: str) -> str:
    """Splice *rendered* hop evidence into *block* immediately before its
    closing ``</recalled_memory>`` tag.

    Mirrors an eval harness's append-only hop-evidence
    contract at the block-string level: existing bytes are never touched, only
    grown (a prior rebuild-on-hop redesign that dropped evidence measured
    worse). No-op — *block* returned unchanged — when *rendered* is empty or
    the close tag is absent from *block*. After a rules section the evidence gets a
    label of its own (``injection.label_hop_lines``).
    """
    if not rendered or MEMORY_CLOSE_TAG not in block:
        return block
    rendered = label_hop_lines(block, rendered)
    return block.replace(MEMORY_CLOSE_TAG, f"\n\n{rendered}\n{MEMORY_CLOSE_TAG}", 1)


def wrap_hop_block(rendered: str) -> str:
    """Wrap one hop's rendered evidence as its OWN standalone recalled-memory block.

    The memory-ledger path's counterpart to grow_block: there, a hop's evidence becomes
    a NEW ledger entry pinned at the current tail turn (the host Claude pool x
    memory/injection/ledger.py::append_hop_entry) rather than being spliced into an
    entry already frozen, so it needs its own open/close pair instead of grow_block's
    insert-before-the-close-tag splice.
    """
    return f"{MEMORY_OPEN_TAG}\n{rendered}\n{MEMORY_CLOSE_TAG}"


def filter_new_rows(rows: list[dict[str, Any]], seen_ids: set[Any]) -> list[dict[str, Any]]:
    """Keep only *rows* whose id isn't already in *seen_ids*, growing it in place
    with the ids of the rows kept."""
    new_rows = [row for row in rows if row["id"] not in seen_ids]
    seen_ids.update(row["id"] for row in new_rows)
    return new_rows


async def run_hop(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    query: str,
    project: str | list[str] | None,
    now: str | None,
    seen_ids: set[Any],
    exclude_scope: ProjectInjectScope | None = None,
    suppress_scope: RecallSuppressionScope | None = None,
    question_type: str | None = None,
    share_authorized_projects: Mapping[str, Collection[str]] | None = None,
    cross_project: bool = True,
    exclude_session_id: str | None = None,
    requester_agent_id: str | None = None,
    agent_scoped_readmit: bool = False,
    agent_reports: bool = False,
    sources: RowSources | None = None,
) -> str | None:
    """One evidence-loop hop: recall *query*, keep only rows not yet in
    *seen_ids* (grown in place with the new ones), and render them as hop
    evidence. Returns None when recall fails or surfaces nothing new — the
    whole body is fail-open, since a hop must never raise onto the answer-stage
    caller. *user_id* is an ownership SCOPE, matching recall's own signature: a list
    pools a memory project-sharing pool's members (requesting caller at index 0), so a
    hop sees exactly the same owners the initial recall did and cannot resurrect a
    teammate's rows the share-scope resolver ruled ineligible.
    *share_authorized_projects* carries the eager recall's owner-specific key sets,
    unchanged, so a hop authorizes against the same consent rather than the widened SQL
    scope. Missing consent never authorizes a foreign row.
    *exclude_scope* is threaded to recall so a hop honors the caller's
    per-project opt-out identically to the initial recall — resolved through the
    ancestor cascade, so a hop cannot resurrect a project disabled only by
    an ancestor either.
    *suppress_scope* is threaded for the same reason: a hop that re-queried without it
    would surface mid-answer exactly the rows the eager recall suppressed.
    *cross_project* is the eager recall's own resolution of the same flag,
    threaded for the same reason: with a None *project* it is the ONLY thing separating
    "the admin opened recall across projects" from "this request had no resolvable
    project", so a hop that dropped it would widen an unattributed request's scope to the
    caller's whole corpus mid-answer.
    *exclude_session_id* is the requesting session's own id, threaded so a
    hop excludes it exactly like the eager recall does — evidence this session just
    captured must not be recalled back into it mid-answer either.
    *requester_agent_id* and *agent_scoped_readmit* carry the eager recall's own-session
    fallback rule, so a hop re-admits the same rows the eager recall may and no others.
    *agent_reports* only asks for agent reports. The hop reads the setting and the consent of the
    requesting user again, so it can show fewer reports than the eager recall and never more
    people. False, the default, shows none.

    *question_type* is the INITIAL recall's type, not a fresh classification of this
    hop's *query*: the hop query is a fragment the model asked for in service of the
    original question, so typing it independently would flip the recency prior back
    on mid-answer for the very question whose prior was deliberately zeroed.

    Returns None also when an erase of an owner of the rows ran during the recall. Else it
    fills *sources*, which the caller passes to ``append_hop_entry`` with the rendered text.
    """
    try:
        since = erase_number()
        policy = None
        if agent_reports:
            caller = user_id if isinstance(user_id, str) else user_id[0]
            policy = await request_agent_policy(SimpleNamespace(state=SimpleNamespace()), caller)
        rows = await recall(
            sm,
            user_id=user_id,
            query=query,
            now=now,
            question_type=question_type,
            project=project,
            cross_project=cross_project,
            share_authorized_projects=share_authorized_projects,
            exclude_scope=exclude_scope,
            suppress_scope=suppress_scope,
            exclude_session_id=exclude_session_id,
            requester_agent_id=requester_agent_id,
            agent_scoped_readmit=agent_scoped_readmit,
            agent_policy=policy,
        )
        unseen = [row for row in rows if row["id"] not in seen_ids]
        if not admit_hop(unseen, user_id, since=since, sources=sources):
            return None
        new_rows = filter_new_rows(rows, seen_ids)
        if not new_rows:
            return None
        return render_hop_rows(new_rows) or None
    except Exception as exc:  # noqa: BLE001
        logger.warn(f"loop-reading hop recall failed: {exc}")
        return None


async def execute_service_hop(req: HopServiceRequest) -> HopServiceResponse:
    """Memory Service side of one evidence-loop hop.

    Rebuilds the scopes the caller resolved, runs ``run_hop`` against a *seen_ids* copy and
    reports back only the ids it added, so the caller can grow its own set the way an
    in-process hop grows it by reference. When the caller names a ledger target and the hop
    surfaced evidence, that evidence is frozen into this process's session ledger exactly as
    an in-process hop would have, keeping the service's ledger replay in step with the caller.
    """
    seen = set(req.seen_ids)
    sources = RowSources()
    rendered = await run_hop(
        get_memory_sessionmaker(),
        user_id=req.user_id,
        query=req.query,
        project=req.project,
        now=req.now,
        seen_ids=seen,
        exclude_scope=ProjectInjectScope.from_wire(req.exclude_scope)
        if req.exclude_scope is not None
        else None,
        suppress_scope=RecallSuppressionScope.from_wire(req.suppress_scope)
        if req.suppress_scope is not None
        else None,
        question_type=req.question_type,
        share_authorized_projects=(
            {owner: frozenset(keys) for owner, keys in req.share_authorized_projects.items()}
            if req.share_authorized_projects is not None
            else None
        ),
        cross_project=req.cross_project,
        exclude_session_id=req.exclude_session_id,
        requester_agent_id=req.requester_agent_id,
        agent_scoped_readmit=req.agent_scoped_readmit,
        agent_reports=req.agent_reports,
        sources=sources,
    )
    new_ids = sorted(seen - set(req.seen_ids))
    if rendered and (ledger := req.ledger) is not None:
        append_remote_hop_entry(
            user_id=ledger["user_id"],
            pin_key=ledger["pin_key"],
            turn_index=ledger["turn_index"],
            turn_hash=ledger["turn_hash"],
            anchor_hash=ledger["anchor_hash"],
            messages_len=ledger["messages_len"],
            text=wrap_hop_block(rendered),
            new_ids=new_ids,
            sources=sources,
        )
    return HopServiceResponse(rendered=rendered, new_ids=new_ids)


__all__ = [
    "LOOP_INSTRUCTION",
    "FORCED_FINAL_INSTRUCTION",
    "MEMORY_MECHANISM_NOTE",
    "HOP_CHAR_CAP",
    "DEFAULT_MAX_HOPS",
    "MEMORY_OPEN_TAG",
    "MEMORY_CLOSE_TAG",
    "SEARCH_OPEN_TAG",
    "SEARCH_CLOSE_TAG",
    "MAX_SEARCH_QUERY_CHARS",
    "SearchPairScan",
    "MemoryNoteArm",
    "arm_mechanism_note",
    "loop_reading_enabled",
    "loop_reading_max_hops",
    "mark_note_arm_straddle",
    "mechanism_note_arm",
    "mechanism_note_armed",
    "mechanism_note_in_system",
    "set_mechanism_note_arm",
    "message_loop_directive",
    "loop_sentinel_window_chars",
    "loop_sentinel_window_ms",
    "scan_search_pair",
    "parse_search_query",
    "search_pair_span",
    "strip_search_pair",
    "render_hop_rows",
    "grow_block",
    "wrap_hop_block",
    "filter_new_rows",
    "run_hop",
    "execute_service_hop",
]
