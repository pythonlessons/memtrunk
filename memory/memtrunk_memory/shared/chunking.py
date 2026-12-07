"""Deterministic per-turn embedding chunk splitter (rows land in the
session_memory_chunk table).

Splits one long SessionMemory row's content into overlapping windows so each sub-turn
slice gets its own dense embedding, improving retrieval granularity for long
conversational turns. No consumer wiring here — the reembed sweep's chunk-write path
(memory/ingestion/enrichment.py) calls this splitter, and recall reads the chunk rows.

Dependency-graph rule (see memory/__init__.py): imports only config (+ sibling
runtime_config for the admin gate, which is memory/'s sole reader of
settings.server_settings); never imports the host application's routes or db layers
(vectors/rows are constructed by the caller, not this module).
"""

from __future__ import annotations

import re

from .runtime_config import bool_setting, get_settings, int_setting

# Sentence boundary: '.', '!' or '?' followed by whitespace — cheap, no
# abbreviation/clause-aware handling.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
# Paragraph boundary: a blank line (2+ newlines, optional whitespace between).
_PARAGRAPH_RE = re.compile(r"\n\s*\n")
# A markdown heading (h1-h3) opens a new knowledge-doc chunk.
_HEADING_RE = re.compile(r"^#{1,3}\s+(.*)$")


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in _PARAGRAPH_RE.split(text) if p.strip()]


def _split_sentences(paragraph: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(paragraph) if s.strip()]


def _hard_split(unit: str, target_chars: int) -> list[str]:
    """Plain char-slice fallback for one unit that alone exceeds target_chars
    (e.g. a code block or an un-punctuated wall of text)."""
    return [unit[i : i + target_chars] for i in range(0, len(unit), target_chars)]


def _fit_unit(unit: str, target_chars: int) -> list[str]:
    """*unit* if it already fits target_chars, else degrade sentence-wise, then
    to a hard char slice — each level only engaged when still oversized."""
    if len(unit) <= target_chars:
        return [unit]
    sentences = _split_sentences(unit)
    if len(sentences) > 1:
        return [piece for sentence in sentences for piece in _fit_unit(sentence, target_chars)]
    return _hard_split(unit, target_chars)


def _atomic_units(text: str, target_chars: int) -> list[str]:
    """Paragraph-level units, each guaranteed to fit within target_chars."""
    return [
        piece
        for paragraph in _split_paragraphs(text)
        for piece in _fit_unit(paragraph, target_chars)
    ]


def _carry_overlap(window: list[str], overlap_chars: int) -> list[str]:
    """Trailing whole units from *window* totalling up to ~overlap_chars, so a
    fact sitting on a chunk boundary survives into the next chunk too."""
    if overlap_chars <= 0:
        return []
    carried: list[str] = []
    total = 0
    for unit in reversed(window):
        if carried and total + len(unit) > overlap_chars:
            break
        carried.insert(0, unit)
        total += len(unit)
    return carried


def split_into_chunks(text: str, *, target_chars: int, overlap_chars: int) -> list[str]:
    """Deterministic, sentence/paragraph-aware windowing of *text*.

    Packs paragraphs (falling back to sentences, then a hard char slice, for any
    single unit that alone exceeds target_chars) up to target_chars per chunk;
    each chunk after the first is seeded with up to overlap_chars of whole
    trailing units from the previous chunk. Returns [] for empty/whitespace-only
    input. The caller decides which memories are "long" enough to chunk.
    """
    stripped = text.strip()
    if not stripped:
        return []

    chunks: list[str] = []
    window: list[str] = []
    for unit in _atomic_units(stripped, target_chars):
        if window and len(" ".join([*window, unit])) > target_chars:
            chunks.append(" ".join(window))
            window = _carry_overlap(window, overlap_chars)
        window.append(unit)
    if window:
        chunks.append(" ".join(window))
    return chunks


def chunk_markdown(text: str, *, max_chars: int) -> list[tuple[str, str]]:
    """Split markdown into (heading, chunk) pairs.

    A new chunk starts at every h1–h3 heading; a chunk exceeding *max_chars* is
    hard-split at paragraph boundaries (falling back to a plain slice for one
    monolithic paragraph). The heading of a continuation chunk is inherited.
    Deterministic and dependency-free.

    *max_chars* below 1 RAISES rather than being clamped: the hard-split
    loop below never shrinks its paragraph at 0, so the function's own termination —
    not just its callers' bounds — depends on this floor. Raising is safe because the
    one caller (``ingestion/doc_sync.py``) isolates each row's exception, so a bad row is
    counted as failed and never reaches the proxy response, whereas clamping to 1 would silently turn a
    misconfigured caller into one knowledge row PER CHARACTER — trading a hang for
    unbounded, silent write amplification.
    """
    if max_chars < 1:
        raise ValueError(f"chunk_markdown: max_chars must be >= 1, got {max_chars}")
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    lines: list[str] = []
    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            if lines and any(ln.strip() for ln in lines):
                sections.append((heading, lines))
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    if lines and any(ln.strip() for ln in lines):
        sections.append((heading, lines))

    chunks: list[tuple[str, str]] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        if len(body) <= max_chars:
            chunks.append((heading, body))
            continue
        piece = ""
        for paragraph in body.split("\n\n"):
            if piece and len(piece) + len(paragraph) + 2 > max_chars:
                chunks.append((heading, piece.strip()))
                piece = ""
            while len(paragraph) > max_chars:  # monolithic paragraph — plain slice
                chunks.append((heading, paragraph[:max_chars].strip()))
                paragraph = paragraph[max_chars:]
            piece = f"{piece}\n\n{paragraph}" if piece else paragraph
        if piece.strip():
            chunks.append((heading, piece.strip()))
    return chunks


def chunking_enabled() -> bool:
    """True when per-turn embedding chunking is enabled by the env floor OR the
    admin toggle. The env setting (memory_chunk_enabled) is a deploy-time floor
    that the UI cannot lower — it short-circuits to True without touching server
    settings. Otherwise fail-open to OFF (the conservative default) if server
    settings cannot be read. Mirrors memory/injection/loop_reading.py::loop_reading_enabled.
    """
    if get_settings().memory_chunk_enabled:
        return True
    return bool_setting("memoryChunkingEnabled")


def effective_knowledge_chunk_chars() -> int:
    """Effective max chars per KNOWLEDGE-tier doc chunk; admin first, env fallback.

    A different geometry from ``split_into_chunks``' ``memory_chunk_target_chars`` above:
    that one windows one session_memory row for per-turn embedding, this one caps the
    markdown sections ``chunk_markdown`` below splits a harvested doc into. Re-exported by
    ``memory.api`` for the Memory settings page.

    ``int_setting`` with ``lo=1``, and that bound is a hang guard rather than a preference:
    ``chunk_markdown``'s ``while len(paragraph) > max_chars: paragraph = paragraph[max_chars:]``
    never shrinks *paragraph* at 0, so the loop appends forever.
    """
    return int_setting(
        "memoryKnowledgeChunkChars",
        env_default=get_settings().memory_knowledge_chunk_chars,
        lo=1,
        hi=100_000,
    )


__all__ = [
    "chunk_markdown",
    "chunking_enabled",
    "effective_knowledge_chunk_chars",
    "split_into_chunks",
]
