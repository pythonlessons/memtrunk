"""Per-memory attribution detector.

Pure functions, no I/O, no DB access: the worker
(``injection_signal_worker.py``) is the only caller and owns all persistence.

``detect_attribution`` — does the reply show textual overlap with one specific
rendered memory's content? This is the per-memory (weak, shared-blame) signal;
``method`` always carries a concrete reason, including the non-match paths,
because the worker writes a signal row for every resolvable rendered id (not
only attributed ones) — the deferred rank-decile analysis needs the
negatives to have a denominator too.

``_clean_reply`` strips a literal echoed ``<recalled_memory>`` block, then
general harness plumbing via ``shared.content_filters.strip_injected_context``,
before matching, on both the reply text and the memory content. This is not
optional: an unstripped echo of the whole injected block would trivially
overlap every rendered id's own content, making every memory in the block look
attributed regardless of what the reply actually says.

A rejection detector (``detect_rejection``, modes ``"distrusted"`` /
``"irrelevant"``) previously shipped alongside attribution in this module, on
the theory that an explicit refusal of the injected block is a second,
independently useful outcome signal. It was cut because many replies it fired on
were not a memory outcome at all: the model was rejecting a fake instruction
embedded in the *user* turn and citing the recalled-memory block as evidence
the same injection had recurred (in some of those the block demonstrably
helped). The ``distrusted`` mode produced every false positive. A narrower
``irrelevant``-only variant was considered and rejected too: it was precise but
rarely fired (unvalidatable) and it still misses a real rejection. Per the
pre-registered consequence: "the label is noise and the worker ships computing
attribution only." Do not rebuild a rejection detector in this module without
re-validating it first — a surface phrase match on
"untrusted" / "ignoring" / "disregard" near the block will re-catch
prompt-injection-defense prose, which is exactly what made the original
design fail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..shared.content_filters import strip_injected_context

__all__ = [
    "METHOD_NGRAM",
    "METHOD_NONE",
    "METHOD_NO_CONTENT",
    "METHOD_TOKEN",
    "METHOD_TOO_SHORT",
    "AttributionResult",
    "clean_reply_length",
    "detect_attribution",
    "is_walk_trigger_reply",
]

# shared.content_filters.strip_injected_context covers general harness plumbing
# (<system-reminder>, the claudeMd dump, background-task notifications) but not the
# <recalled_memory> tag itself — that block is built by memory/injection/injection.py,
# which memory/observability/ may NOT import (observability's intra-package
# allowlist is shared + repositories only). The two literal tag strings are simple
# and stable enough that duplicating them here — unlike strip_injected_context's
# multi-pattern implementation, which IS reused rather than copied — is the right
# call, not drift risk. Without this strip, a reply that quotes the whole injected
# block back would trivially overlap every rendered memory's own content at once,
# making every memory in the block look attributed regardless of what the reply
# actually says.
#
# The opening/closing tag must each sit alone on its own line (mirroring how a real
# echoed block is always rendered) and the span between them is capped — otherwise
# two bare, inline mentions of the tag in ordinary prose (e.g. a reply explaining
# "the `<recalled_memory>` tag marks ... and `</recalled_memory>` marks where it
# ends") would be misread as a real block, and the non-greedy DOTALL match would
# silently delete everything written between the two mentions, including content
# that would otherwise attribute to a rendered memory. Real text does
# exactly this (a reply discussing the tag by name, unpaired, mid-sentence).
_RECALLED_MEMORY_BLOCK_RE = re.compile(
    r"<recalled_memory>[ \t]*\n.{0,50000}?\n[ \t]*</recalled_memory>", re.DOTALL
)


def _clean_reply(reply_text: str) -> str:
    """Strip a literal quoted-back ``<recalled_memory>`` block, then general
    harness plumbing, leaving only the assistant's own real prose to match on."""
    if not reply_text:
        return ""
    without_block = _RECALLED_MEMORY_BLOCK_RE.sub("", reply_text)
    return strip_injected_context(without_block)


def clean_reply_length(reply_text: str) -> int:
    """Length of the reply text the detector would actually compare, after the same
    plumbing strip ``detect_attribution`` applies — the one basis the outcome-instrument-v2
    walk trigger and placebo length-match share, so they cannot drift from the scorer."""
    return len(_clean_reply(reply_text).strip())


# Outcome instrument v2: a correlated reply under this many clean characters is too thin to
# stand for what the model said after the memory was injected (a tool-use preamble is a few
# words), so the scorer extends it with the session's next assistant turns. Separate from
# and much higher than _MIN_COMPARABLE_CHARS, which only decides whether comparing is
# meaningful at all.
_WALK_TRIGGER_MIN_CHARS = 200


def is_walk_trigger_reply(reply_text: str) -> bool:
    """True when *reply_text* is thin enough that the v2 scorer should walk forward."""
    return clean_reply_length(reply_text) < _WALK_TRIGGER_MIN_CHARS


# ─── attribution ──────────────────────────────────────────────────────────────

METHOD_TOKEN = "token"
METHOD_NGRAM = "ngram"
METHOD_NONE = "none"
METHOD_NO_CONTENT = "noContent"
METHOD_TOO_SHORT = "tooShort"


@dataclass(frozen=True, slots=True)
class AttributionResult:
    """Outcome of ``detect_attribution``. ``method`` is always populated (never
    optional) — the worker persists a row for every resolvable rendered id, and
    the deferred rank-decile analysis needs the non-attributed rows to carry a
    reason too, not just a bare False.
    """

    attributed: bool
    method: str


_NOT_ATTRIBUTED_NONE = AttributionResult(attributed=False, method=METHOD_NONE)
_NOT_ATTRIBUTED_NO_CONTENT = AttributionResult(attributed=False, method=METHOD_NO_CONTENT)
_NOT_ATTRIBUTED_TOO_SHORT = AttributionResult(attributed=False, method=METHOD_TOO_SHORT)

# Below this length (post-strip, either side) a comparison is not meaningful either
# way: too little text to extract a distinctive token or a genuine 4-gram from.
_MIN_COMPARABLE_CHARS = 20

_DISTINCTIVE_TOKEN_RE = re.compile(
    r"""
    \bADR-\d+\b
    | \bv?\d+\.\d+\.\d+[\w.\-]*\b
    | \b[0-9a-f]{7,40}\b
    | \b[\w\-]+(?:/[\w\-]+)+(?:\.\w+)?\b
    | \b[\w\-]+\.(?:py|ts|tsx|jsx?|md|json|ya?ml|toml|sql)\b
    | \b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}\b
    | \b[a-z]+(?:[A-Z][a-z0-9]*){1,}\b
    | \b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*){1,}\b
    | \b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b
    """,
    re.VERBOSE,
)
# Common two-word slash idioms that would otherwise register as "distinctive"
# path-like tokens and false-positive on ordinary prose sharing the exact idiom
# (the path alternative above is deliberately greedy about anything with a slash).
_SLASH_IDIOM_BLOCKLIST = frozenset(
    {
        "and/or",
        "his/her",
        "him/her",
        "he/she",
        "yes/no",
        "on/off",
        "true/false",
        "read/write",
        "input/output",
        "before/after",
    }
)
_STOPWORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "at",
        "by",
        "from",
        "has",
        "have",
        "had",
        "not",
        "no",
        "do",
        "does",
        "did",
        "if",
        "so",
        "than",
        "then",
        "there",
        "here",
        "which",
        "who",
        "what",
        "when",
        "where",
        "why",
        "how",
        "you",
        "your",
        "i",
        "we",
        "our",
        "they",
        "their",
        "he",
        "she",
        "his",
        "her",
        "will",
        "would",
        "can",
        "could",
        "should",
    ]
)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_NGRAM_SIZE = 4
_NGRAM_MIN_LEN = 12


def _distinctive_tokens(text: str) -> set[str]:
    """Identifier-shaped, path-shaped, or version/hash-shaped substrings — the
    kind of token a paraphrase would not coincidentally reproduce."""
    tokens = {
        t for t in _DISTINCTIVE_TOKEN_RE.findall(text) if t.lower() not in _SLASH_IDIOM_BLOCKLIST
    }
    # A path's basename is also checked on its own, so a reply that names just the
    # file ("use injection_signals.py") still matches a memory that spells the
    # full path ("memory/observability/injection_signals.py").
    tokens |= {t.rsplit("/", 1)[-1] for t in tokens if "/" in t}
    return tokens


def _word_ngrams(text: str) -> set[str]:
    """4-word phrases with at least two non-stopwords — catches a paraphrase-level
    echo of the memory's content that shares no single distinctive token."""
    words = [w.lower() for w in _WORD_TOKEN_RE.findall(text)]
    grams = {
        " ".join(words[i : i + _NGRAM_SIZE])
        for i in range(len(words) - _NGRAM_SIZE + 1)
        if sum(w not in _STOPWORDS for w in words[i : i + _NGRAM_SIZE]) >= 2
    }
    return {g for g in grams if len(g) >= _NGRAM_MIN_LEN}


def detect_attribution(reply_text: str, memory_content: str) -> AttributionResult:
    """Does ``reply_text`` show textual overlap with this one rendered memory's
    content? ``memory_content`` empty/missing covers the rendered ids
    that no longer resolve in ``session_memory`` by the time the worker runs —
    no content means no attribution, never a guessed one.
    """
    memory = strip_injected_context(memory_content) if memory_content else ""
    if not memory.strip():
        return _NOT_ATTRIBUTED_NO_CONTENT
    reply = _clean_reply(reply_text)
    if len(reply.strip()) < _MIN_COMPARABLE_CHARS or len(memory.strip()) < _MIN_COMPARABLE_CHARS:
        return _NOT_ATTRIBUTED_TOO_SHORT
    if any(tok in reply for tok in _distinctive_tokens(memory)):
        return AttributionResult(attributed=True, method=METHOD_TOKEN)
    if any(g in reply.lower() for g in _word_ngrams(memory)):
        return AttributionResult(attributed=True, method=METHOD_NGRAM)
    return _NOT_ATTRIBUTED_NONE
