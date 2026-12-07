"""Stop a run whose store is empty before it spends money on the reader and the judge.

A run that recalls nothing for every question scores zero, and a paid read stage cannot repair
that. These checks run at the end of the ingest of each case, at the end of the recall stage and at
the start of the read stage.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Final

from ._qa_store import StoreError

FIRST_QUESTIONS: Final = 50
MIN_FIRST_QUESTIONS: Final = 10


class EmptyStore(StoreError):
    """The store of the run holds no memory, so the run cannot give a valid result."""


def recalled_count(row: Mapping[str, Any]) -> int | None:
    """The memories that one recall returned, or None when the row does not say.

    A QA row names them in ``recalled.by_tier``. A row of the retrieval arm has ``deliveredCount``.
    The pool size is the last resort."""
    if isinstance(recalled := row.get("recalled"), Mapping):
        return sum(int(n) for n in (recalled.get("by_tier") or {}).values())
    for key in ("deliveredCount", "poolSize"):
        if isinstance(value := row.get(key), int):
            return value
    return None


def empty_recall_reason(rows: Iterable[Mapping[str, Any]]) -> str | None:
    """A reason when every recall is empty or when more than half of the first 50 are empty.

    The second rule needs at least 10 recalls among the first questions. A run with fewer
    questions is stopped only when every recall is empty, so a tiny valid run goes on."""
    counts = [n for row in rows if (n := recalled_count(row)) is not None]
    if not counts:
        return None
    first = counts[:FIRST_QUESTIONS]
    if all(n == 0 for n in counts):
        scope = f"all {len(counts)} recalls"
    elif len(first) >= MIN_FIRST_QUESTIONS and sum(n == 0 for n in first) * 2 > len(first):
        scope = f"{sum(n == 0 for n in first)} of the first {len(first)} recalls"
    else:
        return None
    return (
        f"invalid run: {scope} returned no memory, so the store of this run is empty or the "
        "recall cannot read it. Nothing was sent to the reader or the judge. Find the cause and "
        "start a new run in a new directory"
    )


def empty_ingest_reason(case: str, turns: int, facts: Mapping[str, Any]) -> str | None:
    """A reason when the store file of the run lacks the rows of a case that has turns.

    The engine counts the rows. The file count comes from the file itself, so an engine that
    writes to another database does not hide an empty store."""
    if not turns:
        return None
    rows = sum(int(n) for n in (facts.get("rowsByTier") or {}).values())
    held = facts.get("fileRows")
    if not facts.get("dbBytes"):
        problem = "left no store file in the run directory"
    elif not rows:
        problem = "stored no memory row"
    elif isinstance(held, int) and held < rows:
        problem = (
            f"counted {rows} rows with the engine, but the store file in the run directory "
            f"holds {held}"
        )
    else:
        return None
    return (
        f"invalid run: the ingest of {case} {problem} for {turns} turns. The memory settings "
        "may point at another database than the run store. Nothing was sent to the reader or "
        "the judge. Find the cause and start a new run in a new directory"
    )
