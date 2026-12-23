"""Put rows into ``session_memory`` and ask the real recall path for its block.

The rows of a seed rank in list order, best first. The models are fakes, and the settings are
written through the real knob store.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from memtrunk_memory.clients.embedder_client import get_embedder, reset_models_for_testing
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.memory_service_wire import RecallServiceRequest
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.agent_recall_support import report_row
from tests.settings_support import reset_settings_caches

PROJECT = "/home/dev/alpha"
USER = "owner"
QUERY = "deploy tunnel"
NOW = "2026-02-01T00:00:00.000Z"

# All that can change which rows show up is pinned here. A new code default then moves no case.
_ENABLED = (
    "memoryInjectionEnabled",
    "memoryAbstainEnabled",
    "memoryEmbedderEnabled",
    "memoryRerankerEnabled",
)
_DISABLED = (
    "memoryLoopReadingEnabled",
    "memoryMechanismNoteInSystem",
    "memoryLedgerEnabled",
    "memorySessionVote",
    "memoryCrossProject",
    "memoryProjectSharingEnabled",
)
_NO_WEIGHT = (
    "memoryRecencyWeight",
    "memoryInblockDedupThreshold",
    "memoryAccessWeight",
    "memoryMmrLambda",
    "memoryComplementarityBeta",
)
BASE_SETTINGS: dict[str, Any] = (
    dict.fromkeys(_ENABLED, True)
    | dict.fromkeys(_DISABLED, False)
    | dict.fromkeys(_NO_WEIGHT, 0.0)
    | dict.fromkeys(("memoryTemporalKBoost", "memoryRecallDeadlineMs"), 0)
    | dict.fromkeys(("memoryRowClassRawWeight", "memoryRowClassDocWeight"), 1.0)
    | {"memoryInjectionMaxChars": 8000, "memoryRerankMaxChars": 1000, "memoryPackerMode": "score"}
    | {"memoryRecallK": 15, "memoryMaxPerSession": 3, "memoryLowConfidenceFloor": 0.001}
)


class _SeedOrderScorer:
    """Stands in for the reranker. The earlier a row is in the seed, the higher its logit."""

    def __init__(self, contents: Sequence[str]) -> None:
        self._places = {text: contents.index(text) for text in contents}

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        return [self._logit(document) for document in documents]

    def _logit(self, document: str) -> float:
        # Recall may cut a long row before it asks for a score, so a prefix has to match.
        places = [place for text, place in self._places.items() if text.startswith(document)]
        return (12 - min(places)) / 2 if places else 0.0


async def store_settings(wanted: dict[str, Any]) -> None:
    """Write *wanted* through the knob store and check what it kept.

    A misspelled key raises nothing there. Only this check shows that a case got its settings.
    """
    stored = await knob_store.set_knobs(wanted)
    lost = sorted(key for key, value in wanted.items() if stored.get(key) != value)
    assert not lost, f"settings not stored: {lost}"


@pytest.fixture
def recall_env(db_engine_concurrent, monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", "off")
    reset_settings_caches()
    reset_models_for_testing()
    return monkeypatch


async def seed(rows: Sequence[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Insert *rows* as memories of ``USER``, ranked as listed, and return their ids.

    Each row gets a separate session. A row of the tier ``agent_reported`` needs attribution, so
    its report row is added too.
    """
    if not rows:
        return []
    embedder = get_embedder()
    assert embedder is not None
    stored = [
        {
            "userId": USER,
            "project": PROJECT,
            "sessionId": f"seed-{number}",
            "ts": row["ts"],
            "role": row["role"],
            "content": row["content"],
            "tier": row["tier"],
            "knowledgeType": row.get("knowledgeType"),
            "embedding": embedder.embed_documents([row["content"]])[0],
            "enrichedAt": "2020-01-01T00:00:00.000Z",
        }
        for number, row in enumerate(rows)
    ]
    reranker = _SeedOrderScorer([row["content"] for row in rows])
    monkeypatch.setattr(recall_mod, "get_reranker", lambda: reranker)
    async with get_memory_sessionmaker()() as db:
        ids = await insert_memories(db, stored, current_model="fake")
        for number, (row, memory_id) in enumerate(zip(rows, ids, strict=True)):
            if row["tier"] == "agent_reported":
                agent_type = row.get("agentType")
                db.add(report_row(memory_id, session=f"seed-{number}", agent_type=agent_type))
        await db.commit()
    return ids


async def recall_block(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any] | None = None, *, now: str = NOW
) -> str | None:
    """Run one recall for ``QUERY``, with *settings* laid over the base ones. Give its block."""
    await store_settings(BASE_SETTINGS | (settings or {}))
    monkeypatch.setattr(recall_injection, "now_iso", lambda: now)
    response = await recall_injection.execute_service_recall(
        RecallServiceRequest(
            user_id=USER,
            project=PROJECT,
            query_text=QUERY,
            attribution_session_id="session-new",
        )
    )
    await recall_injection.drain_pending_writes()
    return response.block
