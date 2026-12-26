"""The check of a digest call that starts before its job is applied (``consolidationLookahead``).

Such a call reads the known facts of its session when it starts. A digest of an earlier session
can correct one of them before the job is applied, so the sequential run would show other facts.
The job reads them again: one time before its later paid calls, and in its store transaction.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories import digest_spend, session_memory
from ..repositories.erase_guard import require_place, require_sources, shown_fact_rows
from ..repositories.restatement import facts_of_session
from ..shared.platform.logs import logger
from ..shared.text_scrub import scrub_derived_text
from .consolidation_memory_gate import require_memory_still_on
from .summarizer import _known_facts_block


@dataclass(slots=True)
class PromptFacts:
    """The known facts of one prompt as (id, text) in prompt order, the rows behind them, and the
    query that ranked them. *vector* is None when the lookup made no query.

    *answered* is False when the lookup failed, or the session has facts and it got no query
    vector. *has_slot* is True when the early call took a slot. *sent* is True when a model call of
    this prompt started."""

    facts: list[tuple[int, str]] = field(default_factory=list)
    shown: list[Mapping[Any, Any]] = field(default_factory=list)
    vector: list[float] | None = None
    model: str | None = None
    answered: bool = False
    has_slot: bool = False
    sent: bool = False


class StaleDigest(Exception):
    """The prompt of an early call is not the prompt that the sequential run would send."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(slots=True)
class EarlyResults:
    """The early digest results of one batch that were stored, and those that were dropped."""

    used: int = 0
    dropped: Counter[str] = field(default_factory=Counter)

    def log(self) -> None:
        if not self.used and not self.dropped:
            return
        reasons = "".join(f" {reason}={count}" for reason, count in sorted(self.dropped.items()))
        logger.info(
            f"[MemoryConsolidation] early digest results: used={self.used} "
            f"dropped={self.dropped.total()}{reasons}"
        )


def _reading(
    sm: async_sessionmaker[AsyncSession], session: AsyncSession | None
) -> AbstractAsyncContextManager[AsyncSession]:
    return sm() if session is None else contextlib.nullcontext(session)


async def ranked_facts(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    session_id: str,
    project: str | None,
    vector: list[float],
    model: str,
    limit: int,
    session: AsyncSession | None = None,
) -> tuple[list[tuple[int, str]], list[Mapping[Any, Any]]]:
    """The facts that a prompt with the query *vector* shows now, and the rows behind them. A fact
    that the character budget cuts, or whose row is gone at this read, is not returned."""
    rows = await session_memory.top_known_facts(
        sm,
        user_id=user_id,
        session_id=session_id,
        project=project,
        query_vector=vector,
        embedding_model=model,
        limit=limit,
        session=session,
    )
    facts = [
        (row["id"], row["content"], text)
        for row in rows
        if (text := scrub_derived_text(row["content"]))
    ]
    # The character budget can cut the list, and an erase of a cut fact must not discard.
    # The neutralizer escapes a closing tag inside a fact, so each tag ends one rendered fact.
    rendered = _known_facts_block([text for _, _, text in facts]).count("</known_fact>")
    if not (facts := facts[:rendered]):
        return [], []
    async with _reading(sm, session) as reader:
        contents = {fact_id: content for fact_id, content, _ in facts}
        shown = await shown_fact_rows(reader, user_id, contents)
    present = {row["id"] for row in shown}
    return [(fact_id, text) for fact_id, _, text in facts if fact_id in present], shown


async def require_same_facts(
    sm: async_sessionmaker[AsyncSession],
    prompt: PromptFacts,
    *,
    user_id: str,
    session_id: str,
    project: str | None,
    limit: int,
    model: str | None,
    session: AsyncSession | None = None,
) -> None:
    """Raise :class:`StaleDigest` unless a prompt of now shows the facts of *prompt*, with the same
    texts in the same order. *limit* and *model* are the fact count and the embedding model of
    now. A failed read raises it too, so the job makes the call again. It makes no embedding
    call."""
    if prompt.vector is not None and prompt.model != model:
        raise StaleDigest("embedding_model_changed")
    facts: list[tuple[int, str]] = []
    appeared = False
    if limit > 0 and model is not None:
        try:
            if prompt.vector is None:
                async with _reading(sm, session) as reader:
                    appeared = bool(await facts_of_session(reader, user_id, project, session_id))
            else:
                facts, _ = await ranked_facts(
                    sm,
                    user_id=user_id,
                    session_id=session_id,
                    project=project,
                    vector=prompt.vector,
                    model=model,
                    limit=limit,
                    session=session,
                )
        except Exception as exc:  # noqa: BLE001 - an unread fact proves nothing. A cancel passes.
            logger.warn(f"[MemoryConsolidation] known-facts check failed: {type(exc).__name__}")
            raise StaleDigest("read_failed") from exc
    if appeared:
        raise StaleDigest("no_query_vector")
    if facts != prompt.facts:
        raise StaleDigest("facts_changed")


async def may_call_again(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    session_id: str,
    project: str | None,
    turns: Sequence[Mapping[str, Any]],
    bucket_day: str,
    spend_cap: float,
) -> bool:
    """Read the consent, the sources and the stored spend again before the second call of a job.

    It raises as the store transaction does when the consent or a source is gone. False means that
    the user is at the daily cap. The stored spend leaves out what the batch reserved for jobs."""
    await require_memory_still_on(sm, user_id, project)
    async with sm() as session:
        await require_sources(session, user_id, [{**t, "sessionId": session_id} for t in turns])
        await require_place(session, user_id, session_id, project, [t["id"] for t in turns])
    spent = await digest_spend.get_daily_cost(sm, user_id=user_id, bucket_day=bucket_day)
    return spent < spend_cap
