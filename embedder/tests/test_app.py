"""Endpoint + auth tests for the standalone embedder service.

The `/embed`,`/rerank`,`/healthz` shape here is the gateway's client contract —
assert it byte-for-byte so a future change to this service can't silently break
the gateway's RemoteEmbedder/RemoteReranker.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from embedder_service import models
from embedder_service.app import create_app
from embedder_service.config import get_settings
from embedder_service.logging_ import logger


def _client() -> TestClient:
    return TestClient(create_app())


class TestServiceEndpoints:
    def test_healthz_reports_models_and_reranker_model(self) -> None:
        with _client() as c:
            r = c.get("/healthz")
            assert r.status_code == 200
            body = r.json()
            assert body["status"] == "ok"
            assert body["embedder"] is True
            assert body["reranker"] is True
            assert body["model"] == get_settings().memory_embedding_model
            assert body["dim"] == get_settings().memory_embedding_dim == 384
            assert "rerankerModel" in body  # fake double -> None, but the key is always present
            assert body["version"]

    def test_embed_returns_one_vector_per_text_at_configured_dim(self) -> None:
        with _client() as c:
            r = c.post("/embed", json={"texts": ["hello world", "foo bar"]})
            assert r.status_code == 200
            body = r.json()
            assert len(body["embeddings"]) == 2
            assert len(body["embeddings"][0]) == body["dim"] == 384
            assert body["model"] == get_settings().memory_embedding_model

    def test_rerank_scores_overlapping_document_higher(self) -> None:
        with _client() as c:
            r = c.post(
                "/rerank",
                json={
                    "query": "quick brown fox",
                    "documents": ["the quick brown fox", "unrelated"],
                },
            )
            assert r.status_code == 200
            scores = r.json()["scores"]
            assert scores[0] > scores[1]

    def test_empty_texts_rejected(self) -> None:
        with _client() as c:
            assert c.post("/embed", json={"texts": []}).status_code == 422


class TestHealthzRerankerModel:
    """`/healthz`'s `rerankerModel` is the provenance signal the gateway's health
    surfaces and the eval runners' tier assertion both read, so it must name the
    model that actually loaded — for the default and for an explicit override alike.
    Construction is stubbed: neither model is downloaded here."""

    def _healthz(self, monkeypatch, model_name: str) -> dict:
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "onnx")
        if model_name:
            monkeypatch.setenv("MEMORY_RERANKER_MODEL", model_name)
        get_settings.cache_clear()
        models.reset_models_for_testing()
        monkeypatch.setattr(models, "_construct_reranker", lambda cache_dir: object())
        with _client() as c:
            return c.get("/healthz").json()

    def test_reports_tinybert_by_default(self, monkeypatch) -> None:
        body = self._healthz(monkeypatch, "")
        assert body["reranker"] is True
        assert body["rerankerModel"] == "cross-encoder/ms-marco-TinyBERT-L2-v2"

    def test_reports_jina_tiny_when_explicitly_selected(self, monkeypatch) -> None:
        body = self._healthz(monkeypatch, "jinaai/jina-reranker-v1-tiny-en")
        assert body["reranker"] is True
        assert body["rerankerModel"] == "jinaai/jina-reranker-v1-tiny-en"

    def test_reports_null_when_the_reranker_fails_to_build(self, monkeypatch) -> None:
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "onnx")
        get_settings.cache_clear()
        models.reset_models_for_testing()

        def _broken(cache_dir: str):
            raise RuntimeError("unavailable")

        monkeypatch.setattr(models, "_construct_reranker", _broken)
        with _client() as c:
            body = c.get("/healthz").json()
        assert body["status"] == "ok"  # the service stays up; only rerank degrades
        assert body["reranker"] is False
        assert body["rerankerModel"] is None

    def test_reports_degraded_when_the_embedder_fails_to_build(self, monkeypatch) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "onnx")
        get_settings.cache_clear()
        models.reset_models_for_testing()

        def _broken_embedder():
            raise RuntimeError("onnx init failed")

        monkeypatch.setattr(models, "FastEmbedEmbedder", _broken_embedder)
        with _client() as c:
            r = c.get("/healthz")
            assert r.status_code == 200
            body = r.json()
        assert body["status"] == "degraded"
        assert body["embedder"] is False
        assert body["reranker"] is True


class _CountingReranker:
    constructed = 0

    def __init__(self) -> None:
        type(self).constructed += 1
        self._model_name = "double-reranker"

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        return [1.0 for _ in documents]


class TestRerankerIsOptIn:
    """The service loads no reranker unless the operator sets the provider to `onnx`."""

    def _use_default(self, monkeypatch) -> None:
        monkeypatch.delenv("MEMORY_RERANKER_PROVIDER")
        monkeypatch.setattr(_CountingReranker, "constructed", 0)
        monkeypatch.setattr(models, "FastEmbedReranker", _CountingReranker)
        get_settings.cache_clear()
        models.reset_models_for_testing()

    def test_default_reranker_provider_is_none(self, monkeypatch) -> None:
        self._use_default(monkeypatch)
        assert get_settings().memory_reranker_provider == "none"

    def test_onnx_reranker_is_opt_in(self, monkeypatch) -> None:
        self._use_default(monkeypatch)
        assert models.get_reranker() is None
        assert _CountingReranker.constructed == 0

        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "onnx")
        get_settings.cache_clear()
        models.reset_models_for_testing()
        assert isinstance(models.get_reranker(), _CountingReranker)
        assert _CountingReranker.constructed == 1

    def test_default_service_embeds_and_answers_rerank_with_503(self, monkeypatch) -> None:
        self._use_default(monkeypatch)
        with _client() as c:
            assert c.post("/embed", json={"texts": ["x"]}).status_code == 200
            body = c.get("/healthz").json()
            rerank = c.post("/rerank", json={"query": "q", "documents": ["d"]})
        assert body["status"] == "ok"
        assert body["embedder"] is True
        assert body["reranker"] is False
        assert body["rerankerModel"] is None
        assert rerank.status_code == 503
        assert rerank.json() == {"detail": "reranker unavailable"}
        assert _CountingReranker.constructed == 0


class TestServiceAuth:
    def test_token_required_when_configured(self, monkeypatch) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "s3cret")
        get_settings.cache_clear()
        with _client() as c:
            assert c.post("/embed", json={"texts": ["x"]}).status_code == 401
            ok = c.post("/embed", json={"texts": ["x"]}, headers={"Authorization": "Bearer s3cret"})
            assert ok.status_code == 200

    def _refused(self, monkeypatch, configured: str, authorization: bytes) -> None:
        """A refused request is a plain 401: no error entry and no traceback in the log.

        `TestClient` re-encodes header bytes as UTF-8. `ASGITransport` sends them unchanged.
        """
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", configured)
        get_settings.cache_clear()

        async def send() -> httpx.Response:
            transport = httpx.ASGITransport(app=create_app())
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                return await c.get("/config", headers={"Authorization": authorization})

        logger.clear()
        r = asyncio.run(send())
        assert r.status_code == 401
        assert r.json() == {"detail": "invalid or missing bearer token"}
        history = logger.get_history()
        assert [entry for entry in history if entry["level"] == "ERROR"] == []
        assert not any("Traceback" in entry["message"] for entry in history)

    def test_wrong_ascii_token_is_refused(self, monkeypatch) -> None:
        self._refused(monkeypatch, "s3cret", b"Bearer wrong")

    @pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
    def test_non_ascii_bearer_value_is_refused(self, monkeypatch, encoding: str) -> None:
        self._refused(monkeypatch, "s3cret", "Bearer s\u00e9cret".encode(encoding))

    @pytest.mark.parametrize(
        "authorization",
        [
            b"Bearer s3cret",
            "Bearer s\u00e9cret".encode(),
            # Starlette reads headers as latin-1, so these bytes become the configured text.
            "Bearer s\u00e9cret".encode("latin-1"),
        ],
        ids=["ascii", "utf-8", "latin-1"],
    )
    def test_non_ascii_configured_token_refuses_every_value(
        self, monkeypatch, authorization: bytes
    ) -> None:
        self._refused(monkeypatch, "s\u00e9cret", authorization)

    def test_configured_token_with_undecodable_env_bytes_is_refused(self, monkeypatch) -> None:
        # os.environ holds a byte that is not UTF-8 as a lone surrogate.
        self._refused(monkeypatch, "s\udce9cret", b"Bearer s3cret")

    def _startup_log(self, monkeypatch, configured: str) -> list[dict]:
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", configured)
        get_settings.cache_clear()
        logger.clear()
        with _client():
            return logger.get_history()

    @pytest.mark.parametrize("configured", ["Qz7\u00e9Xv9", "Qz7\udce9Xv9"])
    def test_a_non_ascii_token_is_reported_once_and_never_written(
        self, monkeypatch, configured: str
    ) -> None:
        history = self._startup_log(monkeypatch, configured)

        warnings = [entry["message"] for entry in history if entry["level"] == "WARN"]
        assert len(warnings) == 1
        assert "MEMORY_EMBEDDER_AUTH_TOKEN" in warnings[0]
        assert "every guarded route refuses every request" in warnings[0]
        for part in ("Qz7", "Xv9", "\u00e9", "\udce9", "\\xe9", "\\udce9"):
            assert not any(part in entry["message"] for entry in history), ascii(part)

    @pytest.mark.parametrize("configured", ["s3cret", ""])
    def test_an_ascii_or_empty_token_brings_no_warning(self, monkeypatch, configured: str) -> None:
        history = self._startup_log(monkeypatch, configured)

        assert history
        assert not [entry for entry in history if entry["level"] == "WARN"]

    def test_healthz_stays_open_for_container_healthchecks(self, monkeypatch) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "s3cret")
        get_settings.cache_clear()
        with _client() as c:
            assert c.get("/healthz").status_code == 200
