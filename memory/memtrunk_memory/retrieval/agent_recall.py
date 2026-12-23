"""Which agent reports a recall returns, and how they rank.

An agent report is the text of a subagent, not of the user. A recall returns one only when the
setting ``memoryAgentReportedRecallEnabled`` is on and the user consents to agent reports. The row
must belong to the user who asks, and never to a teammate of a share pool. In local mode no user
consents, so the setting alone decides.

A row also needs an absolute relevance of at least ``memoryAgentReportedMinScore``. That is the
sigmoid of the rerank score, else the dense score. A row that only the lexical or the concept
search found has no relevance unless the reranker scored it, and a row with no relevance never
passes, also at a minimum of 0. ``memoryAgentReportedRecallWeight`` then multiplies the rank score
of each row that passed.

A report that does not pass takes no place of another row. The reports have searches of their own,
and the helpers here keep them apart from the other rows until the gate has run.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from itertools import chain
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.agent_report import agent_types
from ..shared.agent_memory import is_agent_row
from ..shared.platform.logs import logger
from ..shared.principal import PrincipalView
from ..shared.recall_content import (
    agent_reported_min_score,
    agent_reported_recall_enabled,
    agent_reported_recall_weight,
)
from ..shared.runtime_config import get_settings
from .age_rules import _epoch_seconds


def _relevance(row: Mapping[str, Any]) -> float | None:
    if (logit := row.get("rerank_score")) is not None:
        # The sigmoid. exp(-logit) overflows for a very low logit, tanh does not.
        return 0.5 * (1.0 + math.tanh(logit / 2.0))
    return None if (dense := row.get("denseScore")) is None else float(dense)


Hits = list[tuple[int, float]]


def best_per_id(*hit_lists: Hits) -> Hits:
    """One best-first list over *hit_lists* of (id, score), with the best score of each id."""
    best: dict[int, float] = {}
    for item_id, score in sorted(chain(*hit_lists), key=lambda hit: hit[1], reverse=True):
        best.setdefault(item_id, score)
    return list(best.items())


def place_reports(fused: Hits, ranked: Hits, report_ids: Collection[int]) -> Hits:
    """*fused* with each report at the score that it has in *ranked*, best first. Every other row
    keeps its score and its order."""
    others = [hit for hit in fused if hit[0] not in report_ids]
    reports = [hit for hit in ranked if hit[0] in report_ids]
    return sorted([*others, *reports], key=lambda hit: hit[1], reverse=True)


def pool_head(fused: Hits, report_ids: Collection[int], limit: int) -> Hits:
    """The hits to fetch: the first *limit* hits that are no report, and every report."""
    others = [item_id for item_id, _score in fused if item_id not in report_ids][:limit]
    kept = set(others).union(report_ids)
    return [hit for hit in fused if hit[0] in kept]


def drop_suppressed(
    rows: list[dict[str, Any]], suppressed: Callable[[int], bool]
) -> list[dict[str, Any]]:
    """*rows* without the suppressed ones, unless that drops every row that is no agent report.
    Then each of those rows stays, as in a recall without reports. The result is never empty when
    *rows* is not."""
    kept = [row for row in rows if not suppressed(row["id"])]
    if all(map(is_agent_row, kept)):
        kept = [row for row in rows if not is_agent_row(row) or not suppressed(row["id"])]
    return kept or rows


@dataclass(frozen=True, slots=True)
class AgentRecallPolicy:
    """What one recall does with agent reports.

    ``owner`` is the user who asks. ``since`` is the start of the user's consent, and None sets no
    start. A row from before the start never passes, so a consent that was withdrawn and given
    again does not reach the reports of the earlier period. A report of ``skip_session``, the
    requesting session, never passes.
    """

    include: bool
    weight: float
    min_score: float
    owner: str
    since: str | None = None
    skip_session: str | None = None

    def skipping(self, session_id: str | None) -> AgentRecallPolicy:
        """This policy for a request of *session_id*."""
        return replace(self, skip_session=session_id)

    def eligible(self, row: Mapping[str, Any]) -> bool:
        """The rules that need no score: the report is included, the user who asks owns it, another
        session wrote it and it was written after the start of the consent."""
        if not self.include or row.get("userId") != self.owner:
            return False
        if self.skip_session is not None and row.get("sessionId") == self.skip_session:
            return False
        if self.since is not None:
            start, written = _epoch_seconds(self.since), _epoch_seconds(row.get("ts"))
            if start is None or written is None or written < start:
                return False
        return True

    def admits(self, row: Mapping[str, Any]) -> bool:
        """Whether the agent report *row* takes part in the recall."""
        if not self.eligible(row):
            return False
        return (relevance := _relevance(row)) is not None and relevance >= self.min_score

    def cut(self, rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        """The candidates for the reranker, in their order: up to *limit* other rows and up to
        *limit* eligible reports."""
        left = {False: limit, True: limit}
        kept = []
        for row in rows:
            report = is_agent_row(row)
            if left[report] > 0 and (not report or self.eligible(row)):
                left[report] -= 1
                kept.append(row)
        return kept

    def gate(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """*rows* without the agent reports that this policy does not admit."""
        return [row for row in rows if not is_agent_row(row) or self.admits(row)]

    def weigh(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """*rows* with the weight on the score of each agent report, best first."""
        if self.weight == 1.0 or not any(map(is_agent_row, rows)):
            return rows
        weighed = [
            {**row, "score": row["score"] * self.weight} if is_agent_row(row) else row
            for row in rows
        ]
        return sorted(weighed, key=lambda row: row["score"], reverse=True)

    def fingerprint_suffix(self) -> str:
        """The part of a recall config fingerprint that names these rows, empty without them."""
        return f";agentReports={self.weight},{self.min_score}" if self.include else ""


NO_AGENT_ROWS: Final = AgentRecallPolicy(include=False, weight=1.0, min_score=0.0, owner="")


def resolve_agent_policy(user_id: str, view: PrincipalView | None) -> AgentRecallPolicy:
    """The policy for one recall of *user_id*, whose principal is *view*.

    Every unknown is closed: no view, a closed memory, no consent, a consent with no start time or
    a setting that cannot be read all give ``NO_AGENT_ROWS``.
    """
    try:
        if not agent_reported_recall_enabled():
            return NO_AGENT_ROWS
        since = None
        if get_settings().auth_enabled:
            if view is None or not view.open or not view.agent_allowed or view.agent_since is None:
                return NO_AGENT_ROWS
            since = view.agent_since
        return AgentRecallPolicy(
            include=True,
            weight=agent_reported_recall_weight(),
            min_score=agent_reported_min_score(),
            owner=user_id,
            since=since,
        )
    except Exception as exc:  # noqa: BLE001 - a failed read must never open the gate
        logger.warn(f"[memory] agent report policy read failed: {type(exc).__name__}")
        return NO_AGENT_ROWS


async def label_agent_rows(
    sm: async_sessionmaker[AsyncSession], rows: list[dict[str, Any]], *, owner: str
) -> list[dict[str, Any]]:
    """*rows* with the subagent type of each agent report that has one, read in one query."""
    if not (ids := [row["id"] for row in rows if is_agent_row(row)]):
        return rows
    try:
        async with sm() as session:
            types = await agent_types(session, user_id=owner, memory_ids=ids)
    except Exception as exc:  # noqa: BLE001 - without the type the label still names a subagent
        logger.warn(f"[memory] agent type read failed: {type(exc).__name__}")
        return rows
    return [{**row, "agentType": kind} if (kind := types.get(row["id"])) else row for row in rows]
