"""The product render of the QA runner: the block that the product injects, sent as the reader message.

``--render reader`` keeps the benchmark reader prompt. ``--render product`` renders the recalled rows
with the real injection renderer, as the recall tool does, and adds the question and one wrapper
sentence. The reader gets no reader prompt rules and no system prompt. The judge reads the text after the
last ``Answer:`` of the reply.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from memtrunk_memory.hooks_cli import (
    injection_frame_chars,
    local_engine_injection_max_chars,
    render_injection_block,
)

from ._common import Session

RENDER_CHOICES: Final = ("reader", "product")
DEFAULT_RENDER: Final = "reader"
PRODUCT_PROMPT_VERSION: Final = "product"
ANSWER_MARKER: Final = "Answer:"
PRODUCT_WRAPPER: Final = (
    'Think as the block says. Put the final answer on the last line, starting with "Answer:". '
    "Keep the final answer short."
)
_TAIL: Final = "Question: {question}\n" + PRODUCT_WRAPPER
PRODUCT_TEMPLATE: Final = "{block}\n\n" + _TAIL
_DATE_LINE_EXTRA: Final = len("\nThe current date is .")
_ANSWER_LINE: Final = re.compile(
    r"^[ \t>#-]*(?P<emphasis>[*_]*)Answer(?:(?P=emphasis):|:(?P=emphasis))", re.MULTILINE
)
_TS_FORMAT: Final = "%Y-%m-%dT%H:%M:%SZ"


def product_block(
    rows: Sequence[Mapping[str, Any]],
    *,
    now: str | None,
    max_chars: int | None,
    query: str | None = None,
    pack_order: bool = False,
) -> str:
    """The block of the product for *rows*, with *now* as the current date. Empty with no rows.

    *query* is the question that the recall used. The row excerpt setting reads it. With
    *pack_order* the block lists the rows in the order of *rows*, as the recall result of a gate
    with the density packer does."""
    return render_injection_block(
        rows, now=now, max_chars=max_chars, query=query, pack_order=pack_order
    )


def product_prompt(block: str, question: str) -> str:
    """The reader message: the block, a blank line, the question and the wrapper sentence."""
    tail = _TAIL.format(question=question)
    return f"{block}\n\n{tail}" if block else tail


def final_answer(reply: str) -> tuple[str, bool]:
    """The text after the last ``Answer:`` that starts a line, or the whole reply when there is none.

    A line may start with spaces, quote or list marks and emphasis marks before the marker, as in
    ``**Answer:** 42`` or ``**Answer**: 42``. An ``Answer:`` inside a line is part of the text."""
    *_, last = (None, *_ANSWER_LINE.finditer(reply))
    if last is None:
        return reply.strip(), False
    return reply[last.end() :].strip(), True


def ceiling_chars(max_chars: int | None) -> int:
    """The character budget of the rows in the block: the budget of the setting, or --max-chars when lower."""
    budget = local_engine_injection_max_chars()
    return budget if max_chars is None else min(budget, max_chars)


def session_dated(
    rows: Sequence[Mapping[str, Any]],
    sessions: Sequence[Session],
    coverage: Mapping[int, tuple[str, ...]],
) -> list[dict[str, Any]]:
    """The rows with the date of their session as ``ts``, in the order of the rows.

    A store written by the runner gives each row the time of the ingest, but an install stores the
    time of the turn. A row gets the time of its session, or of the latest session that it covers.
    Rows of one session keep their order of storage: the first row gets the session time and each
    next row one second more. A row is never earlier than the row before it in the order of the
    sessions, so a long session cannot pass the next one. A row with no session that has a time
    keeps its own ``ts``."""
    known = {s.id: (s.ts, number) for number, s in enumerate(sessions) if s.ts}
    placed: list[tuple[datetime, int, Mapping[str, Any]]] = []
    for row in rows:
        covered = coverage.get(row["id"]) or ((row["sessionId"],) if row["sessionId"] else ())
        if home := max((s for s in covered if s in known), key=known.__getitem__, default=None):
            stored, number = known[home]
            placed.append((datetime.fromisoformat(str(stored)).astimezone(UTC), number, row))
    placed.sort(key=lambda p: (p[0], p[1], p[2]["id"]))
    stamped: dict[int, str] = {}
    taken: Counter[int] = Counter()
    previous: datetime | None = None
    for moment, number, row in placed:
        at = moment + timedelta(seconds=taken[number])
        taken[number] += 1
        if previous is not None and at <= previous:
            at = previous + timedelta(seconds=1)
        previous = at
        stamped[row["id"]] = at.strftime(_TS_FORMAT)
    return [{**row, "ts": stamped.get(row["id"], row["ts"])} for row in rows]


def template_chars() -> int:
    """The characters of the message that no row, question or date changes, for the estimate."""
    return injection_frame_chars() + len(PRODUCT_TEMPLATE.format(block="", question=""))


def date_chars(date: str | None) -> int:
    """The characters that the current date line of the block adds."""
    return len(date) + _DATE_LINE_EXTRA if date else 0
