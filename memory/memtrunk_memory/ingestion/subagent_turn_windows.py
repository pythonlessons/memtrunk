"""The turn filter and the window split of the subagent turn facts stage.

Both are lazy, so ``first_windows`` stops the scrub at the last window that the stage keeps. The
work is CPU work with no I/O, and the stage runs it in a worker thread.
"""

import re
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from typing import Any, Final

from ..shared.platform.logs import logger
from ..shared.text_scrub import scrub_for_storage
from .summarizer import _TAG_ALTERNATION

WINDOW_TURNS: Final = 60
WINDOW_CHARS: Final = 100_000
MAX_WINDOWS: Final = 6
# The digest parser and the provenance check are linear in the text. Three bounds are a second
# guard. They keep a window cheap if a parser loses that property and scans to the end of the text
# for each grammar tag that is opened and never closed. A turn keeps at most MAX_TURN_CHARS
# characters. A turn that holds more than MAX_TURN_GRAMMAR_TAGS opening grammar tags is dropped.
# A window closes before a turn that would push its tags times its characters over
# WINDOW_SCAN_BUDGET, and it closes at WINDOW_GRAMMAR_TAGS tags. A quadratic scan costs about 2.6
# nanoseconds for each tag and character in each of the two passes (the stage and the parser). At
# the budget of 20 million that is 0.1 s for the window. A window of ordinary text never reaches a
# bound.
MAX_TURN_CHARS: Final = 65_536
MAX_TURN_GRAMMAR_TAGS: Final = 50
WINDOW_GRAMMAR_TAGS: Final = 200
WINDOW_SCAN_BUDGET: Final = 20_000_000
_GRAMMAR_OPEN_RE: Final = re.compile(
    rf"(?:<|&lt;|&#60;|&#x3c;)(?!/)(?:{_TAG_ALTERNATION})\b", re.IGNORECASE
)
# More than the longest secret form that needs its end to be found, such as a quoted value or a
# private key. The scrub reads this much behind the cut of a turn.
_SCRUB_MARGIN: Final = 8_192
_LABEL = "MemorySubagentTurnFacts"


def _scrubbed_start(text: str) -> str:
    """The first ``MAX_TURN_CHARS`` characters of the storage scrub of *text*. A turn can hold a
    megabyte, so the scrub reads ``_SCRUB_MARGIN`` characters behind the cut and no more."""
    if len(text) <= (read := MAX_TURN_CHARS + _SCRUB_MARGIN):
        return scrub_for_storage(text)[:MAX_TURN_CHARS]
    scrubbed = scrub_for_storage(text[:read])
    # The read can end inside a secret, and redactions can move that part in front of the cut.
    return scrubbed[: min(MAX_TURN_CHARS, max(len(scrubbed) - _SCRUB_MARGIN, 0))]


def assistant_text_turns(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The assistant rows with non-blank text, in order, with the credentials scrubbed from the text.

    A turn keeps its first ``MAX_TURN_CHARS`` characters, because a stored turn can hold a megabyte
    and the cost of a window grows with its characters. The storage scrub runs before this cut, so
    the cut leaves no part of a secret visible. The scrub reads a bounded start of the turn, so a
    turn with many secrets can keep fewer characters. A row that then holds more than
    ``MAX_TURN_GRAMMAR_TAGS`` opening grammar tags is dropped. It is either an attack on the parser
    or text that no digest can use. Each kept turn carries its count of opening grammar tags in
    ``grammarTags``, which ``make_windows`` reads.
    """
    return list(_iter_turns(rows))


def _iter_turns(rows: Sequence[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """The turns of ``assistant_text_turns``, one at a time."""
    for row in rows:
        if row.get("role") != "assistant" or not str(row.get("content") or "").strip():
            continue
        content = _scrubbed_start(str(row["content"]))
        if (tags := len(_GRAMMAR_OPEN_RE.findall(content))) > MAX_TURN_GRAMMAR_TAGS:
            logger.debug(f"[{_LABEL}] turn dropped: {tags} opening grammar tags")
            continue
        yield {**row, "content": content, "grammarTags": tags}


def make_windows(turns: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Cut *turns* in order into windows.

    A window closes at the turn that reaches 60 turns, 100,000 characters or ``WINDOW_GRAMMAR_TAGS``
    opening grammar tags, and keeps that turn. A window also closes before a turn that would push
    the product of its tags and its characters over ``WINDOW_SCAN_BUDGET``. A single turn is
    always inside the budget, because a turn holds at most 50 tags and ``MAX_TURN_CHARS``
    characters.
    """
    return list(_iter_windows(turns))


def first_windows(rows: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The first ``MAX_WINDOWS`` windows of ``make_windows(assistant_text_turns(rows))``.

    It reads no row behind the turn that closes the last of these windows. For a close on the scan
    budget, that is the next kept turn.
    """
    return list(islice(_iter_windows(_iter_turns(rows)), MAX_WINDOWS))


def _iter_windows(turns: Iterable[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    """The windows of ``make_windows``, each one as soon as it closes."""
    current: list[dict[str, Any]] = []
    size = tags = 0
    for turn in turns:
        turn_size = len(str(turn.get("content") or ""))
        turn_tags = int(turn.get("grammarTags") or 0)
        if current and (tags + turn_tags) * (size + turn_size) > WINDOW_SCAN_BUDGET:
            yield current
            current, size, tags = [], 0, 0
        current.append(turn)
        size += turn_size
        tags += turn_tags
        if len(current) >= WINDOW_TURNS or size >= WINDOW_CHARS or tags >= WINDOW_GRAMMAR_TAGS:
            yield current
            current, size, tags = [], 0, 0
    if current:
        yield current
