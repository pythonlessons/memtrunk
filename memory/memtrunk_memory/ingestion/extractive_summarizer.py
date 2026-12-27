"""The deterministic summarizer behind the ``extractive`` provider.

``summarizer`` imports this module. This module imports ``summarizer`` only for type checks.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from typing import TYPE_CHECKING, Any

from ..shared.runtime_config import get_settings, int_setting
from ..shared.text_scrub import scrub_for_storage
from .concepts import extract_concepts

if TYPE_CHECKING:
    from .summarizer import ProgressCallback

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"\w+")

_MAX_FACT_CHARS = 300

# Decision-statement cues for the extractive digest fallback.
_DECISION_RE = re.compile(
    r"\b(?:we|i|team)\b.{0,60}?\b(?:decided|agreed|chose|will use|going with|"
    r"settled on|opted for)\b|\bdecision:",
    re.IGNORECASE,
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


def _extract_summary(turns: list[dict[str, Any]], budget: int) -> str:
    """The CPU work of ``ExtractiveSummarizer.summarize_session``, for a worker thread."""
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


def _extract_digest(turns: list[dict[str, Any]], budget: int) -> dict[str, Any]:
    """The CPU work of ``ExtractiveSummarizer.digest_session``, for a worker thread."""
    from ..shared.entities import extract_entity_mentions  # noqa: PLC0415

    digest = _empty_digest()
    digest["summary"] = _extract_summary(turns, budget)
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
        # The budget is read on the loop: a read of the knob store can write its memo.
        return await asyncio.to_thread(_extract_summary, turns, effective_summary_max_chars())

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
        provider has no prompt to inject it into. So is *progress*: one worker thread
        runs the whole computation and reports nothing from it, and the caller's own next
        step boundary is the following progress unit.
        """
        # The budget is read on the loop: a read of the knob store can write its memo.
        return await asyncio.to_thread(_extract_digest, turns, effective_summary_max_chars())
