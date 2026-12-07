"""The query-centered excerpt of one long row of the recalled-memory block.

The packer cuts a row at the per-row ceiling. With ``MEMORY_INJECTION_ROW_EXCERPT`` on, the packer
keeps the part of the row that holds the most words of the query instead of the head of the row.
The functions here are pure. The packer decides when a row gets an excerpt.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from typing import Final

_MIN_TERM_CHARS: Final = 3
_MARKER: Final = "..."
_LEAD: Final = 100
_STOP_WORDS: Final = frozenset(
    "the and for are was were you your yours did does how what when where which who whom why with "
    "that this these those have has had from about into than then there their they them can could "
    "would should will been being any all our out off not but his her she him its ago last first "
    "many much some more most other me my i".split()
)


def query_terms(query: str) -> tuple[str, ...]:
    """The distinct words of *query* that can match a row, in order of first use.

    A word is a run of letters and digits. Words of fewer than 3 characters and stop words are left
    out."""
    return tuple(
        dict.fromkeys(
            word
            for word in re.findall(r"\w+", query.lower())
            if len(word) >= _MIN_TERM_CHARS and word not in _STOP_WORDS
        )
    )


def excerpt_row(content: str, cap: int, terms: tuple[str, ...]) -> str | None:
    """The excerpt of *content* of at most *cap* characters.

    The window is *cap* minus the two markers. Each whole-word match of a term starts one candidate
    window. That window begins 100 characters before the match and never runs past the end of the
    content. The best window holds the most different terms, then the most matches, then starts
    first.

    None means that the head cut applies. That happens when the query has no term, the row has no
    match or there is no room for a window. It also happens when the best window holds no term or
    starts at 0. A ceiling under about 120 characters leaves a window that is shorter than the
    lead. A match can then fall outside every window."""
    if not terms or (length := cap - 2 * len(_MARKER)) < 1:
        return None
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")\b", re.IGNORECASE)
    found = [(m.start(), m.end(), m.group(0).lower()) for m in pattern.finditer(content)]
    if not found:
        return None
    starts = [start for start, _, _ in found]
    ends = [end for _, end, _ in found]
    longest = len(content) - length

    def score(window: int) -> tuple[int, int, int]:
        inside = found[bisect_left(starts, window) : bisect_right(ends, window + length)]
        return len({term for _, _, term in inside}), len(inside), -window

    best = max({max(0, min(start - _LEAD, longest)) for start in starts}, key=score)
    if not best or score(best)[0] == 0:
        return None
    tail = _MARKER if best + length < len(content) else ""
    return f"{_MARKER}{content[best : best + length].strip()}{tail}"
