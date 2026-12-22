"""Deterministic entity extraction + normalization.

This is adapted from the open-source agentmemory project's
recall-time entity extractor (quoted spans + capitalized identifiers minus a
stopword set) and adds file-path detection, so the memory graph exists even
with zero LLM involvement. The LLM pass at
consolidation (summarizer §1 structured digests) later TYPES these entities and
adds relations; this module only finds candidate mentions.

Pure functions, no I/O, deterministic — same content always yields the same
mentions, which keeps enrichment reproducible and testable without a model.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

_QUOTED_RE = re.compile(r'"([^"]{2,80})"')
# Capitalized identifier: leading capital, then word chars incl. dots/dashes/
# underscores — catches "Postgres", "MemTrunk", "LongMemEval-S", "Claude Code"
# tokens individually (multiword joining is the LLM pass's job).
_CAPITALIZED_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_.\-]{2,60}\b")
# File path: at least one slash with a file-ish tail, or a bare dotted filename. _slash_paths reads
# the slash form. _PATH_CHAIN_RE matches from any segment character, so one pass over the text
# finds every chain.
_PATH_CHAIN_RE = re.compile(r"[\w.\-]+(?:/[\w.\-]+)*")
_PATH_TAIL_RE = re.compile(r"[\w.\-]+\.\w{1,8}\b")
_WORD_CHAR_RE = re.compile(r"\w")
_BARE_FILE_RE = re.compile(
    r"\b[\w\-]{2,40}\.(?:py|ts|js|tsx|jsx|md|json|yml|yaml|toml|sql|sh|go|rs|java|rb)\b"
)

# Scratch/transient path markers: tool-result JSON blobs, subagent workflow
# artifacts, dotfile working trees, and temp dirs are graph noise, not code
# entities — a long one collided two enrichment batches racing the same insert.
# Short real filenames like messages.py / README.md must stay eligible.
_SCRATCH_PATH_MARKERS = (
    "/tool-results/",
    "/subagents/workflows/",
    "/.claude/",
    "/tmp/",
    "/var/folders/",
)
_SCRATCH_PATH_MAX_LEN = 64

# Sentence-lead words and common capitalized function words that are not
# entities — agentmemory's recall-time stopword list, extended for prose.
_ENTITY_STOPWORDS = frozenset(
    {
        "the",
        "this",
        "that",
        "these",
        "those",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "did",
        "does",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
        "was",
        "were",
        "are",
        "is",
        "be",
        "been",
        "being",
        "and",
        "but",
        "for",
        "not",
        "with",
        "you",
        "your",
        "yours",
        "our",
        "ours",
        "his",
        "her",
        "hers",
        "its",
        "their",
        "theirs",
        "there",
        "here",
        "then",
        "than",
        "also",
        "just",
        "very",
        "some",
        "any",
        "all",
        "each",
        "every",
        "no",
        "yes",
        "okay",
        "please",
        "thanks",
        "thank",
        "hello",
        "however",
        "because",
        "while",
        "after",
        "before",
        "about",
        "into",
        "over",
        "under",
        "again",
        "once",
        "let",
        "lets",
        "new",
        "now",
        "today",
        "yesterday",
        "tomorrow",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "i",
        "im",
        "ive",
        "id",
    }
)

_MAX_MENTIONS = 16


def _slash_paths(text: str) -> Iterator[tuple[int, int]]:
    """The span of the slash path of each chain of segments, at most one for each chain.

    The path starts at the first word character of the chain. It ends in the last segment that
    ends like a file name. A segment before that one must hold the start."""
    for chain in _PATH_CHAIN_RE.finditer(text):
        start, stop = chain.span()
        while (slash := text.rfind("/", start, stop)) >= 0:
            if tail := _PATH_TAIL_RE.match(text, slash + 1):
                if head := _WORD_CHAR_RE.search(text, start, slash):
                    yield head.start(), tail.end()
                break
            stop = slash


def _path_mentions(text: str) -> Iterator[str]:
    """Slash paths and bare file names, left to right, without overlap."""
    bare = _BARE_FILE_RE.search(text)
    for start, end in _slash_paths(text):
        while bare and bare.start() < start:
            yield bare.group()
            bare = _BARE_FILE_RE.search(text, bare.end())
        yield text[start:end]
        if bare and bare.start() < end:
            bare = _BARE_FILE_RE.search(text, end)
    while bare:
        yield bare.group()
        bare = _BARE_FILE_RE.search(text, bare.end())


def _is_scratch_path(candidate: str) -> bool:
    """True for a transient/tool-output path that _path_mentions can pick up and that
    isn't a real code entity — these flood the graph with noise and, being long
    and content-hashed, are exactly what collided two enrichment batches
    racing the same insert. Short real filenames stay eligible."""
    return len(candidate) > _SCRATCH_PATH_MAX_LEN or any(
        marker in candidate for marker in _SCRATCH_PATH_MARKERS
    )


def normalize_entity(name: str) -> str:
    """Canonical dedupe key for an entity name: casefold, collapse whitespace,
    strip surrounding punctuation. 'PostgreSQL' and 'postgresql' collide (good);
    'postgres' vs 'postgresql' stay distinct (alias merging is a later, smarter
    pass — a normalizer must never guess)."""
    return re.sub(r"\s+", " ", name.strip().strip(".,;:!?'\"()[]{}")).casefold()


def extract_entity_mentions(text: str, *, max_mentions: int = _MAX_MENTIONS) -> list[str]:
    """Candidate entity names mentioned in *text*, first-seen order, deduped by
    their normalized form, capped at *max_mentions*.

    Three detectors, in priority order (earlier detectors claim the slot):
    quoted spans (highest precision), file paths, capitalized identifiers
    (filtered by the stopword list). Returns the ORIGINAL surface form (the
    graph stores presentable names; normalization is only the dedupe key).
    """
    seen: set[str] = set()
    mentions: list[str] = []

    def _add(name: str) -> None:
        name = name.strip()
        key = normalize_entity(name)
        if not key or len(key) < 2 or key in _ENTITY_STOPWORDS or key in seen:
            return
        seen.add(key)
        if len(mentions) < max_mentions:
            mentions.append(name)

    for match in _QUOTED_RE.finditer(text):
        _add(match.group(1))
    for candidate in _path_mentions(text):
        if not _is_scratch_path(candidate):
            _add(candidate)
    for match in _CAPITALIZED_RE.finditer(text):
        _add(match.group(0))
    return mentions


__all__ = ["extract_entity_mentions", "normalize_entity"]
