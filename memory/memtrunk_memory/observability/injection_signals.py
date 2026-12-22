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
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from itertools import islice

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
_BLOCK_OPEN_RE = re.compile(r"<recalled_memory>[ \t]*\n")
_BLOCK_CLOSE_RE = re.compile(r"\n[ \t]*</recalled_memory>")
_BLOCK_MAX_CHARS = 50_000


def _remove_recalled_blocks(text: str) -> str:
    """*text* without each block whose body holds at most _BLOCK_MAX_CHARS characters.

    Each closing line is found one time and serves every opening line before it."""
    kept: list[str] = []
    pos = search_from = 0
    closing: re.Match[str] | None = None
    while opening := _BLOCK_OPEN_RE.search(text, search_from):
        if closing is None or closing.start() < opening.end():
            if (closing := _BLOCK_CLOSE_RE.search(text, opening.end())) is None:
                break
        if closing.start() - opening.end() <= _BLOCK_MAX_CHARS:
            kept.append(text[pos : opening.start()])
            pos = search_from = closing.end()
        else:
            search_from = opening.start() + 1
    kept.append(text[pos:])
    return "".join(kept)


def _clean_reply(reply_text: str) -> str:
    """Strip a literal quoted-back ``<recalled_memory>`` block, then general
    harness plumbing, leaving only the assistant's own real prose to match on."""
    if not reply_text:
        return ""
    return strip_injected_context(_remove_recalled_blocks(reply_text))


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

# The distinctive token shapes, in priority order: an ADR id, a version, a hex hash, a slash path,
# a file name, then the identifier styles. _BOUNDED_TOKEN_RE holds all shapes but the slash path
# and the file name. _distinctive_matches reads those two from each chain. The "leading" group
# holds the shapes that come before a slash path at the same start.
_BOUNDED_TOKEN_RE = re.compile(
    r"""
    (?P<leading>
        \bADR-\d+\b
      | \bv?\d+\.\d+\.\d+[\w.\-]*\b
      | \b[0-9a-f]{7,40}\b
    )
    | \b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}\b
    | \b[a-z]+(?:[A-Z][a-z0-9]*){1,}\b
    | \b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*){1,}\b
    | \b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b
    """,
    re.VERBOSE,
)
# Segments of word and hyphen characters joined by single slashes.
_CHAIN_RE = re.compile(r"[\w\-]+(?:/[\w\-]+)*")
_TOKEN_START_RE = re.compile(r"\b(?=[\w\-])")
_UP_TO_LAST_WORD_RE = re.compile(r".*\w", re.DOTALL)
_EXTENSION_RE = re.compile(r"\.\w+")
_FILE_SUFFIX_RE = re.compile(r"\.(?:py|ts|tsx|jsx?|md|json|ya?ml|toml|sql)\b")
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

# Small inputs use one substring search for each needle. Above both limits, _scan_once reads the
# haystack one time for each batch of needles.
_FEW_NEEDLES = 256
_SHORT_HAYSTACK = 4_096
_MIN_BATCH_CHARS = 65_536


def _distinctive_matches(text: str) -> Iterator[str]:
    """What one search pattern with every distinctive shape finds in *text*, in linear time."""
    bounded = _BOUNDED_TOKEN_RE.search(text)
    pos = 0
    for chain in _CHAIN_RE.finditer(text):
        first, end = chain.span()
        # A slash path starts before slash_limit and ends at slash_end. A file name starts after
        # last_slash and ends at name_end. Zero means that the chain holds no such token.
        if extension := _EXTENSION_RE.match(text, end):
            word_end, slash_end = end, extension.end()
        else:
            last_word = _UP_TO_LAST_WORD_RE.match(text, first, end)
            word_end = slash_end = last_word.end() if last_word else first
        slash_limit, last_slash = text.rfind("/", first, word_end), text.rfind("/", first, end)
        name = _FILE_SUFFIX_RE.match(text, end)
        name_end = name.end() if name else 0
        while found := _TOKEN_START_RE.search(text, max(pos, first), end):
            start = found.start()
            stop = slash_end if start < slash_limit else name_end if start > last_slash else 0
            if not stop:
                break
            while bounded and (
                bounded.start() < start or (bounded.start() == start and bounded["leading"])
            ):
                yield bounded.group()
                pos = bounded.end()
                bounded = _BOUNDED_TOKEN_RE.search(text, pos)
            if pos > start:
                continue
            yield text[start:stop]
            pos = stop
            if bounded and bounded.start() < pos:
                bounded = _BOUNDED_TOKEN_RE.search(text, pos)
    while bounded:
        yield bounded.group()
        bounded = _BOUNDED_TOKEN_RE.search(text, bounded.end())


def _scan_once(haystack: str, needles: list[str]) -> bool:
    """True when *haystack* holds one of *needles* (Aho-Corasick, no empty needle).

    The trie grows one depth at a time, so the failure link of a new node can follow the finished
    links of the shallower nodes."""
    needles = sorted(needles, key=len, reverse=True)
    edges: list[dict[str, int]] = [{}]
    fail, ends = [0], [False]
    nodes = [0] * len(needles)
    live = len(needles)
    for depth in range(len(needles[0])):
        while len(needles[live - 1]) <= depth:
            live -= 1
        for i in range(live):
            parent, char = nodes[i], needles[i][depth]
            if (child := edges[parent].get(char)) is None:
                back = fail[parent]
                while back and char not in edges[back]:
                    back = fail[back]
                link = edges[back].get(char, 0) if parent else 0
                child = edges[parent][char] = len(edges)
                edges.append({})
                fail.append(link)
                ends.append(ends[link])
            nodes[i] = child
            if len(needles[i]) == depth + 1:
                ends[child] = True
    node = 0
    for char in haystack:
        while node and char not in edges[node]:
            node = fail[node]
        node = edges[node].get(char, 0)
        if ends[node]:
            return True
    return False


def _contains_any(haystack: str, needles: Collection[str]) -> bool:
    """True when *haystack* holds one of *needles*. The run time is linear in both sizes.

    A batch holds about as many needle characters as the haystack, so the sum of the haystack
    passes stays in proportion to the needle characters."""
    if len(needles) <= _FEW_NEEDLES or len(haystack) <= _SHORT_HAYSTACK:
        return any(needle in haystack for needle in needles)
    batch_chars = max(len(haystack), _MIN_BATCH_CHARS)
    remaining = iter(needles)
    while batch := list(islice(remaining, 1)):
        size = len(batch[0])
        for needle in remaining:
            batch.append(needle)
            if (size := size + len(needle)) >= batch_chars:
                break
        if _scan_once(haystack, batch):
            return True
    return False


def _distinctive_tokens(text: str) -> set[str]:
    """Identifier-shaped, path-shaped, or version/hash-shaped substrings — the
    kind of token a paraphrase would not coincidentally reproduce."""
    tokens = {t for t in _distinctive_matches(text) if t.lower() not in _SLASH_IDIOM_BLOCKLIST}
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
    if _contains_any(reply, _distinctive_tokens(memory)):
        return AttributionResult(attributed=True, method=METHOD_TOKEN)
    if _contains_any(reply.lower(), _word_ngrams(memory)):
        return AttributionResult(attributed=True, method=METHOD_NGRAM)
    return _NOT_ATTRIBUTED_NONE
