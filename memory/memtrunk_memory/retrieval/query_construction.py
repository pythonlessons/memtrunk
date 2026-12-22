"""Recall-query construction: harness-noise strip, tail-keeping cap, question typing.

The recall query is the raw text of the request's last user message
(extracted by the host application), and it used to reach four consumers
unchanged: the query embed, the lexical leg's tsquery/FTS5 predicate, the
cross-encoder's query side, and parse_time_window.
None of them capped it, and Claude Code prefixes the real question with kilobytes
of harness plumbing. The concrete cost is silent: the embedder truncates at the
model's own ``model_max_length`` (512 tokens for all-MiniLM-L6-v2) and drops the
TAIL, so a noise PREFIX evicts the question from the encoded window entirely.

Hence the fixed order: strip (the correctness win — a cap alone would keep a
noise-only tail), then cap keeping the TAIL (a user turn ends with its question),
then classify the result.

Pure functions, no I/O — testable without a DB, an embedder, or a request.
"""

from __future__ import annotations

import re

from ..shared.content_filters import strip_injected_context
from ..shared.runtime_config import get_settings, optional_int_setting
from .temporal import has_relative_offset

# memory/shared/content_filters.py::strip_injected_context is the app source-of-truth for the
# two largest injected spans — <system-reminder>…</system-reminder> and the
# "# claudeMd … # currentDate" dump — and is REUSED rather than re-implemented here:
# it is parity-bound to frozen copies inside two backfill migrations,
# so a second copy would be a third thing to keep in step. The shapes below are
# recall-only additions that module does not cover, because content capture never
# needed them. (Its two patterns carry the unguarded/unbounded form of the quadratic
# described at _MAX_MARKER_SPAN; fixing them is a separate, parity-bound change.)

# Every span pattern here is BOUNDED, and every span .sub() below is guarded on its
# CLOSING tag being present, because the plain `<tag>.*?</tag>` form is quadratic: with
# DOTALL the engine rescans to end-of-string from every UNMATCHED opening tag, so a
# pasted transcript full of orphan tags costs seconds. This strip runs synchronously
# inside the recall coroutine, where memoryRecallDeadlineMs — a wait_for
# around an await — cannot preempt it, so the stall is the whole event loop's, not
# one request's. 2000 chars is several times the largest <env> block observed and far
# past any command marker; a span longer than that is simply left in place, the same
# under-strip-rather-than-over-strip failure mode content_filters already takes for an
# unpaired claudeMd dump.
_MAX_MARKER_SPAN = 2000

# Slash-command markers: Claude Code rewrites "/work do the thing" into a
# <command-message>/<command-name>/<command-args> triplet (plus <skill-format> when a
# skill is invoked). The host application's tool telemetry reads the
# command NAME out of that triplet for telemetry; recall drops the three plumbing
# members outright — but UNWRAPS <command-args>, keeping its inner text. For a slash
# command that argument text IS the user's request: "/deep-audit" carrying
# <command-args>focus on the memory recall pipeline</command-args> strips to the
# command template's boilerplate if the args go with it, and recall then embeds the
# template instead of the intent. Only /work and /discover mask that, because their
# templates substitute $ARGUMENTS into the body as well.
_COMMAND_STRIP_TAGS = ("command-message", "command-name", "skill-format")
_COMMAND_STRIP_CLOSERS = tuple(f"</{tag}>" for tag in _COMMAND_STRIP_TAGS)
_COMMAND_MARKER_RE = re.compile(
    rf"<({'|'.join(_COMMAND_STRIP_TAGS)})>.{{0,{_MAX_MARKER_SPAN}}}?</\1>", re.DOTALL
)
# Deleting the two tags and nothing else keeps the argument text with no span match at
# all, so the unwrap stays linear however long — or however unpaired — that text is.
_COMMAND_ARGS_TAG_RE = re.compile(r"</?command-args>")

# The <env> preamble (working directory, platform, git status), with its optional
# lead-in line. Byte-identical on every turn from the same box, so it carries no
# signal recall can rank on — while as a prefix it costs the embed window.
# Project attribution comes from the system prompt
# via the host application's project resolver, never from the recall query, so nothing downstream
# loses the working directory by this strip.
_ENV_BLOCK_RE = re.compile(
    r"(?:Here is useful information about the environment you are running in:\s*)?"
    rf"<env>.{{0,{_MAX_MARKER_SPAN}}}?</env>",
    re.DOTALL,
)

_WHITESPACE_RE = re.compile(r"\s")

TEMPORAL_REASONING = "temporal-reasoning"

_UNIT = r"(?:day|week|month|year)s?"
# An interrogative lead-in, required by the two ordering shapes. MemTrunk proxies a
# CODING assistant, and every ordering literal below is an ordinary imperative there —
# "list the files in chronological order", "sort the log entries earliest to latest",
# "document the order in which we register the routers" — none of them a question
# about when things happened. Demanding the phrase sit inside a question clears all
# three at zero measured cost on the gold set (identical P/R/F1, see below).
_ASKED = r"\b(?:what|which|how|when)\b[^?]{0,80}?"
# Question shapes whose answer hinges on WHEN something happened — elapsed duration
# and event ordering — rather than on what was said. Precision is the target, because
# a false positive zeroes the recency prior for a question that wanted it, and the
# only consumer (time_aware.apply_time_aware) acts on no other label.
#
# Measured against the 470 non-abstention LongMemEval-S gold labels: P=0.989 /
# R=0.740 / F1=0.847 for the temporal-reasoning class (1 false positive). That corpus
# is PERSONAL-LIFE chat with no code in it, so those figures characterise the shapes'
# discrimination on natural temporal phrasing — they are NOT the precision on coding
# turns, which this corpus does not cover (see the coding-domain negative set in
# tests/test_memory_query_construction.py, which pins the distribution that benchmark
# does not cover). The bounded consequence of a miss either way: a false positive
# zeroes memory_recency_weight (0.1) against a min-max-normalised rerank base — one
# tiebreaker, not the ranking.
#
# Deliberately NOT included: "in March" / "last week"-style references on their own.
# The obvious detector `parse_time_window(query, now) is not None` scores P=0.541 on
# the same 470 labels — an explicit date is just as common in multi-session counting
# questions ("how many museums did I visit in March?") as in temporal-reasoning ones.
# The one high-precision piece of that table, "N units ago", is reused via
# temporal.has_relative_offset (P=0.923 on its own) instead of being re-declared.
_TEMPORAL_SHAPE_RES = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        rf"\bhow\s+(?:many|much|long)\s+(?:{_UNIT}\s+)?ago\b",
        # Elapsed duration, but only when ASKED. Bare "<unit> passed/elapsed" is code
        # ABOUT time far more often than a question about it — "refactor this so months
        # elapsed is computed correctly", "write a function that returns whether N days
        # have passed", "explain how the years passed calculation works". The lead-in is
        # "how many|much|long" rather than the broader _ASKED precisely because that
        # third example contains a bare "how".
        rf"\bhow\s+(?:many|much|long)\b[^?]{{0,40}}?\b{_UNIT}\s+"
        rf"(?:have\s+|has\s+|had\s+)?(?:passed|elapsed|gone\s+by|went\s+by)\b",
        _ASKED + r"\b(?:earliest\s+to\s+latest|first\s+to\s+last|latest\s+to\s+earliest"
        r"|chronological\s+order)\b",
        _ASKED + r"\bthe\s+order\s+(?:of|in\s+which)\b[^?]{0,80}?\b(?:I|we)\b",
        r"\b(?:happened|occurred|came)\s+(?:first|last|earlier|later)\b",
        r"\bwhich\b[^?]{0,60}?\b(?:did|had|have|was|were|happened|occurred|came)\b"
        r"[^?]{0,40}?\bfirst\b",
    )
)


# "how long <had|have|has|did> … <when|before|after>" inside one question clause.
_DURATION_LEAD_RE = re.compile(r"\bhow\s+long\s+(?:had|have|has|did)\b", re.I)
_DURATION_TAIL_RE = re.compile(r"\b(?:when|before|after)\b", re.I)


def _asks_duration_around_event(query: str) -> bool:
    """True when one clause of *query* holds the lead-in and, after it, the event word. The first
    lead-in of a clause leaves the most room for the event word."""
    return any(
        (lead := _DURATION_LEAD_RE.search(clause)) is not None
        and _DURATION_TAIL_RE.search(clause, lead.end()) is not None
        for clause in query.split("?")
    )


# Multi-hop-shaped questions, used ONLY to swap the per-session
# diversity cap in recall() — never as a question_type (that string feeds
# apply_time_aware, which knows one label; a question can be both shapes at once, so
# they compose as separate signals rather than competing for one slot).
#
# What the shapes are: SET-VALUED asks whose answer is a list the reader has to
# assemble from turns scattered across the history — "what items has Melanie
# bought?", "which countries has James visited?" — plus explicit event counting.
# LoCoMo's multi-hop questions carry NO other surface signal (most read exactly like
# single-hop ones: "what are Joanna's hobbies?", "who did John go to yoga with?"), so
# this is a partial detector by construction and is tuned for precision.
#
# Measured against the 1,540 non-adversarial LoCoMo questions (the same population
# the retrieval track scores): 77 fire, 72 of them multi-hop — P=0.935, R=0.255
# (5 false positives, all single-hop). As with classify_question_type, read that for
# what it is: LoCoMo is personal-life chat, and on CODING traffic these
# shapes fire on ordinary list-shaped requests ("which files have changed?", "what
# tests have you run?" — pinned as tests). That over-fire is tolerated because the
# consequence is bounded to one knob: the recall's per-session cap, nothing else.
#
# Case-SENSITIVE on the plural, unlike every other pattern in this module. Under
# re.I the `[a-z]+s` class also matches a proper noun ending in s, so
# "What kind of dream did James have recently?" parsed as "<plural> have <word>" and
# fired. Only the leading interrogative is allowed to be capitalised.
_MULTI_HOP_SHAPE_RES = tuple(
    re.compile(pattern)
    for pattern in (
        # "<what|which> … <plural-noun> <has|have> <word>" — present perfect over a
        # plural object, i.e. "everything of this kind, over the whole history".
        # `[^?]` keeps the whole shape inside one question clause (the _ASKED idiom).
        r"\b[Ww]h(?:at|ich)\b[^?]{0,60}?\b[a-z]+s\b\s+(?:has|have)\s+\w+",
        r"\b[Hh]ow many times\b",
    )
)


def strip_recall_noise(text: str) -> str:
    """*text* minus every harness-injected plumbing span, whitespace-trimmed.

    ``<command-args>`` is UNWRAPPED, not stripped — its inner text is the user's own
    request (see _COMMAND_STRIP_TAGS). Idempotent: each pattern removes a fully paired
    span or a bare tag, so a second pass finds nothing left to remove. An all-plumbing
    turn strips to "".

    The containment guards are load-bearing, not micro-optimisation: they are what
    keeps an unmatched opening tag from costing a full end-of-string rescan on the
    inline recall path (see _MAX_MARKER_SPAN).
    """
    stripped = strip_injected_context(text)
    if any(closer in stripped for closer in _COMMAND_STRIP_CLOSERS):
        stripped = _COMMAND_MARKER_RE.sub("", stripped)
    stripped = _COMMAND_ARGS_TAG_RE.sub("", stripped)
    if "</env>" in stripped:
        stripped = _ENV_BLOCK_RE.sub("", stripped)
    return stripped.strip()


def keep_tail(text: str, max_chars: int) -> str:
    """The last *max_chars* characters of *text*; *max_chars* <= 0 disables the cap.

    The TAIL, not the head, and that direction is the whole point: a user turn ends
    with its question, and the embedder already tail-drops on its own — so keeping
    the head would hand the encoder the same window it picks unaided, while keeping
    the tail changes which text gets encoded. When the cut lands inside a word the
    window advances to the next whitespace, so the kept text never opens on a broken
    subword the tokenizer would spend a token on.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    tail = text[-max_chars:]
    if not text[-max_chars - 1].isspace() and (edge := _WHITESPACE_RE.search(tail)) is not None:
        tail = tail[edge.end() :]
    return tail.strip()


def classify_question_type(query: str) -> str | None:
    """``"temporal-reasoning"`` when *query* asks about elapsed time or event order,
    else None — the only label time_aware.apply_time_aware acts on (it forces the
    recency prior to 0, because such an answer usually hinges on an OLDER turn)."""
    if (
        has_relative_offset(query)
        or _asks_duration_around_event(query)
        or any(rx.search(query) for rx in _TEMPORAL_SHAPE_RES)
    ):
        return TEMPORAL_REASONING
    return None


def is_multi_hop_shaped(query: str) -> bool:
    """True when *query* asks for a SET of things assembled from many turns.

    Consulted by ``recall()`` only when ``memory_multihop_max_per_session`` is set
    (default 0 = off), so this costs nothing on the shipped default path. See
    _MULTI_HOP_SHAPE_RES for the measured precision and its scope.
    """
    return any(rx.search(query) for rx in _MULTI_HOP_SHAPE_RES)


def effective_query_max_chars() -> int:
    """Effective recall-query char cap; admin server setting first, env fallback. 0 = off.

    ``optional_int_setting``: 0 means "strip only, no cap" (``keep_tail``'s own
    ``max_chars <= 0`` branch), so ``int_setting``'s ``admin or env_default`` would read a
    deliberate 0 back as "unset" and silently re-impose the 2000-char cap. ``lo=0`` for the
    same reason. ``hi`` is far above the ~512-token window the encoder truncates at, since
    the clamp binds the env default too.
    """
    return optional_int_setting(
        "memoryQueryMaxChars", env_default=get_settings().memory_query_max_chars, lo=0, hi=20_000
    )


def build_recall_query(raw: str) -> tuple[str, str | None]:
    """``(query, question_type)`` for a recall over *raw*, the request's last user text.

    Strip -> cap-keeping-the-tail -> classify, in that order (see the module
    docstring). An all-plumbing turn constructs to ``""``, which the caller treats
    exactly like the empty-query case it already short-circuits on.

    Takes no *now* anchor: the classifier is date-arithmetic-free by measurement (see
    _TEMPORAL_SHAPE_RES), so there is nothing for one to anchor.
    """
    query = keep_tail(strip_recall_noise(raw), effective_query_max_chars())
    return query, classify_question_type(query)


__all__ = [
    "TEMPORAL_REASONING",
    "build_recall_query",
    "classify_question_type",
    "effective_query_max_chars",
    "is_multi_hop_shaped",
    "keep_tail",
    "strip_recall_noise",
]
