"""The consolidation digest body is credential-scrubbed once, at assembly, before it is
embedded, stored, mined for concepts, or fed to the synthesis reduce pass.

The canary is synthetic: it matches the ``sk-`` credential shape that the storage scrub
redacts and is not a real credential. No provider, network, or embedding model is used:
the summarizer, embedder, and row insert are stubbed at the ``consolidation`` module seam.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.claim_support import claimed_job
from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.ingestion import consolidation

_TS = "2026-01-01T10:00:00.000Z"
_CANARY_TAIL = "Zq7Xk2Mv9Rt4Lp8Wd3Bn6Hs1"
_CANARY = f"sk-ant-api03-{_CANARY_TAIL}"
_DIGEST_WITH_CANARY = {
    "title": "Credential paste",
    "summary": f"The user pasted {_CANARY} into the chat while debugging the deploy.",
}
_CLEAN_DIGEST = {
    "title": "Storage decision",
    "summary": (
        "The user decided MemTrunk stores state in Postgres; task_runner and risk-score "
        "stay prose, and café — naïve ✅ text survives."
    ),
}
_CLEAN_TEXT = f"{_CLEAN_DIGEST['title']}: {_CLEAN_DIGEST['summary']}"


class _Harness:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.embedded: list[str] = []
        self.synthesized: list[list[tuple[str, str]]] = []


@pytest.fixture(autouse=True)
def _fake_providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    reset_settings_caches()
    yield
    reset_settings_caches()


@pytest.fixture
def harness(monkeypatch, db_engine) -> _Harness:
    h = _Harness()

    async def _embed(embedder, texts, *, log_prefix):
        h.embedded.extend(texts)
        return [[0.1] * 8 for _ in texts]

    async def _insert(sm, row, **_kw):
        h.rows.append(row)
        return 99

    async def _noop(sm, **_kw):
        return 0

    async def _no_plans(sm, **_kw):
        return []

    async def _sources_hold(*_args, **_kwargs):
        return None

    async def _synthesize(sm, candidates, summaries, **_kw):
        h.synthesized.append(list(summaries))
        return ""

    async def _prior(sm, **_kw):
        return [{"id": 1, "ts": _TS, "content": "an earlier window digest"}]

    monkeypatch.setattr(consolidation, "current_embedder_model", lambda: None)
    monkeypatch.setattr(consolidation, "get_embedder", lambda: object())
    monkeypatch.setattr(consolidation, "embed_documents_off_loop", _embed)
    monkeypatch.setattr(consolidation, "_insert_derived_row", _insert)
    monkeypatch.setattr(consolidation, "plan_tiers", _no_plans)
    monkeypatch.setattr(consolidation, "_ingest_graph", _noop)
    monkeypatch.setattr(consolidation, "_synthesize", _synthesize)
    # The turns and the prior digest have no stored row, so the source check is stubbed. No
    # admission runs, so the consent check is stubbed too.
    monkeypatch.setattr(consolidation, "require_sources", _sources_hold)
    monkeypatch.setattr(consolidation, "require_memory_on", _sources_hold)
    monkeypatch.setattr(consolidation, "require_memory_still_on", _sources_hold)
    monkeypatch.setattr(
        "memtrunk_memory.repositories.session_memory.get_standing_session_digests", _prior
    )
    return h


async def _digest_and_store(digest: dict[str, str], **kw: Any):
    class _Summarizer:
        async def digest_session(self, turns, *, known_facts=None, progress=None):
            return digest

    return await consolidation._digest_and_store(
        get_memory_sessionmaker(),
        job=await claimed_job("u1", "s1"),
        turns=[{"id": 1, "ts": _TS, "role": "user", "content": "hello"}],
        project="proj-x",
        candidates=[_Summarizer()],
        **kw,
    )


class TestDigestBodyScrub:
    async def test_canary_is_absent_from_the_stored_content(self, harness):
        await _digest_and_store(_DIGEST_WITH_CANARY)
        assert len(harness.rows) == 1
        content = harness.rows[0]["content"]
        assert _CANARY_TAIL not in content
        assert content.startswith("Credential paste: The user pasted ")

    async def test_canary_is_absent_from_the_embed_input(self, harness):
        await _digest_and_store(_DIGEST_WITH_CANARY)
        assert harness.embedded
        assert all(_CANARY_TAIL not in text for text in harness.embedded)

    async def test_embed_input_and_stored_content_are_the_same_scrubbed_text(self, harness):
        await _digest_and_store(_DIGEST_WITH_CANARY)
        assert harness.embedded == [harness.rows[0]["content"]]

    async def test_canary_is_absent_from_the_concepts(self, harness):
        await _digest_and_store(_DIGEST_WITH_CANARY)
        concepts = harness.rows[0]["concepts"]
        assert concepts
        assert all(_CANARY_TAIL.lower() not in concept for concept in concepts)

    async def test_canary_is_absent_from_the_synthesis_summaries(self, harness):
        await _digest_and_store(_DIGEST_WITH_CANARY, synthesis_candidates=[object()])
        assert len(harness.synthesized) == 1
        assert all(_CANARY_TAIL not in text for _ts, text in harness.synthesized[0])
        assert len(harness.synthesized[0]) == 2

    async def test_scrub_bypassed_lets_the_canary_through(self, harness, monkeypatch):
        """Negative control: with the scrub neutered the same run observes the canary at every
        sink, so the absence assertions above discriminate rather than pass vacuously."""
        monkeypatch.setattr(consolidation, "scrub_derived_text", lambda text: text)
        await _digest_and_store(_DIGEST_WITH_CANARY, synthesis_candidates=[object()])
        assert _CANARY_TAIL in harness.rows[0]["content"]
        assert any(_CANARY_TAIL in text for text in harness.embedded)
        assert any(_CANARY_TAIL.lower() in concept for concept in harness.rows[0]["concepts"])
        assert any(_CANARY_TAIL in text for _ts, text in harness.synthesized[0])

    async def test_clean_digest_is_byte_identical(self, harness):
        await _digest_and_store(_CLEAN_DIGEST)
        content = harness.rows[0]["content"]
        assert content == _CLEAN_TEXT
        assert content.encode("utf-8") == _CLEAN_TEXT.encode("utf-8")
        assert harness.embedded == [_CLEAN_TEXT]
        assert harness.embedded[0].encode("utf-8") == _CLEAN_TEXT.encode("utf-8")

    async def test_raising_scrub_stores_and_embeds_nothing(self, harness, monkeypatch):
        def _boom(text):
            raise RuntimeError("scrub failed")

        monkeypatch.setattr(consolidation, "scrub_derived_text", _boom)
        with pytest.raises(RuntimeError, match="scrub failed"):
            await _digest_and_store(_DIGEST_WITH_CANARY)
        assert harness.rows == []
        assert harness.embedded == []
