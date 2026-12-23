"""Seeding for the tests of agent reports in recall.

The report worker saves a report in two places: a memory of the tier ``agent_reported`` and its
attribution in ``memory_agent_report``. ``add`` does the same.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import count
from typing import Any

import pytest

from memtrunk_memory.clients.embedder_client import get_embedder
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.retrieval.agent_recall import AgentRecallPolicy
from memtrunk_memory.shared.models import MemoryAgentReport
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

OWNER = "owner"
MATE = "mate"
PROJECT = "/home/dev/alpha"
OTHER = "/home/dev/beta"
QUERY = "deploy tunnel"
DAY = "2026-01-{:02d}T10:00:00.000Z"

_ATTEMPTS = count(1)


def policy(**over: Any) -> AgentRecallPolicy:
    fields: dict[str, Any] = {"include": True, "weight": 1.0, "min_score": 0.0, "owner": OWNER}
    return AgentRecallPolicy(**(fields | over))


class _ContentScores:
    """Fake reranker with a chosen logit for each listed text. Any other text gets 0."""

    def __init__(self, logits: Mapping[str, float]) -> None:
        self._logits = logits

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        return [self._logits.get(document, 0.0) for document in documents]


def set_scores(monkeypatch: pytest.MonkeyPatch, logits: Mapping[str, float]) -> None:
    reranker = _ContentScores(logits)
    monkeypatch.setattr(recall_mod, "get_reranker", lambda: reranker)


async def add(
    content: str,
    *,
    tier: str = "episodic",
    user: str = OWNER,
    project: str | None = PROJECT,
    session: str = "earlier",
    ts: str = DAY.format(2),
    kind: str | None = None,
    agent_type: str | None = "explorer",
    embed: bool = True,
) -> int:
    """Insert a single memory and give back its id. A report gets its attribution row as well."""
    report = tier == "agent_reported"
    embedder = get_embedder()
    assert embedder is not None
    row = {
        "userId": user,
        "project": project,
        "sessionId": session,
        "ts": ts,
        "role": "agent_reported" if report else "user",
        "content": content,
        "tier": tier,
        "knowledgeType": kind,
        "embedding": embedder.embed_documents([content])[0] if embed else None,
        "enrichedAt": ts,
    } | ({"originClass": "agent", "sessionKind": "subagent"} if report else {})
    async with get_memory_sessionmaker()() as db:
        (memory_id,) = await insert_memories(db, [row], current_model="fake")
        if report:
            db.add(report_row(memory_id, user=user, session=session, agent_type=agent_type))
        await db.commit()
    return memory_id


def report_row(
    memory_id: int, *, user: str = OWNER, session: str = "earlier", agent_type: str | None
) -> MemoryAgentReport:
    """Build the ``memory_agent_report`` entry that belongs to *memory_id*."""
    attempt = next(_ATTEMPTS)
    return MemoryAgentReport(
        userId=user,
        memoryId=memory_id,
        sessionId=session,
        project=PROJECT,
        agentId=f"agent-{attempt}",
        agentType=agent_type,
        selectionVersion="test",
        promptVersion="test",
        resolvedProvider="test",
        resolvedModel="test",
        candidateId="test",
        consentAt=DAY.format(1),
        attemptFenceId=attempt,
        createdAt=DAY.format(1),
    )
