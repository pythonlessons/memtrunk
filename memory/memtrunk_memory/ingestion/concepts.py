"""Deterministic, dependency-free keyphrase extraction.

No LLM, no heavy NLP dependency — a frequency-ranked, stopword-filtered token
extractor. Same input always produces the same output, which is what makes
`memory_concept` rows reproducible and testable without a model.
"""

from __future__ import annotations

import re
from collections import Counter

from ..shared.text_scrub import REDACTED

_WORD_RE = re.compile(r"\w+")
_MIN_TOKEN_LEN = 3

# Small built-in English stopword set — common function words that carry no
# topical signal on their own.
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
        "had", "her", "was", "one", "our", "out", "day", "get", "has", "him",
        "his", "how", "man", "new", "now", "old", "see", "two", "way", "who",
        "boy", "did", "its", "let", "put", "say", "she", "too", "use", "with",
        "that", "this", "have", "from", "they", "will", "would", "there",
        "their", "what", "about", "which", "when", "make", "like", "time",
        "just", "know", "take", "into", "your", "some", "could", "them",
        "other", "than", "then", "these", "want", "been", "much", "such",
        "were", "here", "also", "does", "doing", "because", "while", "should",
        "please", "thanks", "thank", "hello", "yes", "okay",
    }
)


def extract_concepts(text: str, *, max_concepts: int = 10) -> list[str]:
    """Return up to *max_concepts* concept tokens, ranked by frequency.

    Pipeline: lowercase -> tokenize (word chars) -> drop stopwords and tokens
    shorter than `_MIN_TOKEN_LEN` -> rank by frequency (ties broken by first
    occurrence, via `Counter.most_common`'s stable ordering) -> unique top-N.
    """
    tokens = [
        t
        for t in _WORD_RE.findall(text.replace(REDACTED, " ").lower())
        if len(t) >= _MIN_TOKEN_LEN and t not in _STOPWORDS
    ]
    return [token for token, _count in Counter(tokens).most_common(max_concepts)]


__all__ = ["extract_concepts"]
