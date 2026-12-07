"""The terms of one SQLite full-text query: the stop-word rule and the information rule.

The query joins its words with ``OR``, so a common word such as ``the`` matches every row and the
statement ranks the whole table. ``build_fts_query`` drops English function words from the match
string. A hit then stays only when its terms carry enough of the information of the query.

A term weighs ``log(1 + rows / rows that hold it)``, so a rare name weighs more than a common word.
A term that no row holds weighs as a term that one row holds. No hit can hold it, and it still
shows that the query asks for more than a hit gives. A hit stays when the terms that it holds
weigh at least ``KEEP_SHARE`` of the weight of all terms. A hit that matches only common words
falls below that share.

A hit also stays when it holds a term that at most ``RARE_TERM_ROWS`` rows hold. Such a term is an
exact key, such as a ticket number, and many absent words in the same query must not outweigh it.

The row counts cover the rows of the searching owners, never the rows of another user. The
search cuts its hits at the limit before this rule runs, so a query can return fewer hits than
the limit.

Both sides use one tokenization rule, ``tokenize``. It follows the default ``unicode61`` tokenizer of
FTS5: it folds case, removes Latin diacritics, and splits on punctuation and underscore. A few rare
characters differ, for example ``\u00b5`` and ``\u03bc``, and the long ``\u017f``. A hit that holds such a
character may fail the term check although FTS5 matched it.

The stop-word list below is written from common English function words: articles, pronouns,
prepositions, conjunctions, auxiliary verbs and question words. It is not copied from a library.
Other languages keep every word.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

STOP_WORDS: Final = frozenset(
    """
    a about above after again against all am an and any are aren as at be because been before being
    below between both but by can could couldn d did didn do does doesn doing don down during each
    few for from further had hadn has hasn have haven having he her here hers herself him himself
    his how i if in into is isn it its itself ll m me more most must my myself no nor not of off on
    once only or other our ours ourselves out over own re s same shall she should shouldn so some
    such t than that the their theirs them themselves then there these they this those through to
    too under until up us ve very was wasn we were weren what when where which while who whom why will
    with won would wouldn you your yours yourself yourselves
    """.split()
)

KEEP_SHARE: Final = 0.2
RARE_TERM_ROWS: Final = 3

_TOKEN: Final = re.compile(r"[^\W_]+")
_LATIN_DIACRITIC: Final = re.compile(r"(?<=[a-z])[\u0300-\u036f]")


def tokenize(text: str) -> list[str]:
    """The tokens of *text* as the ``unicode61`` tokenizer of FTS5 splits and folds them.

    The tokenizer removes diacritics from Latin letters only, so Cyrillic and Greek marks stay.
    """
    stripped = _LATIN_DIACRITIC.sub("", unicodedata.normalize("NFD", text.lower()))
    return _TOKEN.findall(unicodedata.normalize("NFC", stripped))


def _needle(tokens: list[str]) -> str:
    return f" {' '.join(tokens)} "


@dataclass(frozen=True, slots=True)
class TermStats:
    """The weight of each term and whether the term is rare, in the order of ``FtsQuery.needles``."""

    weights: tuple[float, ...]
    rare: tuple[bool, ...]


def term_stats(rows: int, document_counts: Sequence[int]) -> TermStats:
    """The stats of each term, from the row count and the number of rows that hold the term."""
    return TermStats(
        tuple(math.log1p(rows / max(count, 1)) for count in document_counts),
        tuple(0 < count <= RARE_TERM_ROWS for count in document_counts),
    )


@dataclass(frozen=True, slots=True)
class FtsQuery:
    """An FTS5 ``MATCH`` string and the terms of the query.

    A term is one query word. Its tokens must appear next to each other in the hit, as the quoted
    phrase of the match string requires. ``phrases`` holds the quoted phrase of each term, to
    count the rows that hold it.
    """

    match: str
    needles: tuple[str, ...]
    phrases: tuple[str, ...]

    def keeps(self, content: str, stats: TermStats) -> bool:
        """True when *content* holds a rare term or terms that weigh enough of all terms."""
        tokens = tokenize(content)
        present, haystack = set(tokens), _needle(tokens)
        held = [
            (needle[1:-1] in present) if " " not in needle[1:-1] else needle in haystack
            for needle in self.needles
        ]
        if any(h and rare for h, rare in zip(held, stats.rare, strict=True)):
            return True
        weight = math.fsum(w for h, w in zip(held, stats.weights, strict=True) if h)
        return weight >= KEEP_SHARE * math.fsum(stats.weights)


def build_fts_query(query: str) -> FtsQuery | None:
    """The match string and the terms for *query*, or None when no word holds a token.

    A word is dropped when every one of its tokens is a stop word. A query made only of stop words
    keeps its full word list.
    """
    words = {word: tokenize(word) for word in query.lower().split()}
    words = {word: tokens for word, tokens in words.items() if tokens}
    content = {word: tokens for word, tokens in words.items() if not STOP_WORDS.issuperset(tokens)}
    kept = content or words
    if not kept:
        return None
    quoted = {word: '"' + word.replace('"', '""') + '"' for word in kept}
    terms: dict[str, str] = {}
    for word, tokens in kept.items():
        # Words that differ only in punctuation share one term.
        terms.setdefault(_needle(tokens), quoted[word])
    return FtsQuery(" OR ".join(quoted.values()), tuple(terms), tuple(terms.values()))
