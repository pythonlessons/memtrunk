"""`/stats`: self-report contract for a future gateway metrics sampler.

Cumulative counters and current gauges only — the gateway sampler
derives every rate from consecutive samples, not this endpoint.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from embedder_service.app import create_app
from embedder_service.config import get_settings


def _client() -> TestClient:
    return TestClient(create_app())


class TestStatsShape:
    def test_top_level_groups_present(self) -> None:
        with _client() as c:
            body = c.get("/stats").json()
        assert set(body) == {
            "uptimeSec",
            "process",
            "cgroup",
            "workers",
            "inference",
            "config",
            "model",
        }

    def test_process_and_cgroup_leaves_are_number_or_none(self) -> None:
        # Platform-independent: this dev box has neither /proc nor
        # /sys/fs/cgroup, but a CI Linux runner may — assert type, not value.
        with _client() as c:
            body = c.get("/stats").json()
        for group in ("process", "cgroup"):
            for value in body[group].values():
                assert value is None or isinstance(value, (int, float))

    def test_workers_reports_pool_stats(self) -> None:
        with _client() as c:
            body = c.get("/stats").json()
        assert set(body["workers"]) == {"workers", "capacity", "inflight", "rejected"}
        assert body["workers"]["inflight"] == 0
        assert body["workers"]["rejected"] == 0

    def test_inference_always_reports_both_known_ops(self) -> None:
        with _client() as c:
            body = c.get("/stats").json()
        assert set(body["inference"]) == {"embed", "rerank"}
        for op_metrics in body["inference"].values():
            assert set(op_metrics) == {
                "count",
                "queueWaitMsP50",
                "queueWaitMsP95",
                "execMsP50",
                "execMsP95",
                "lastAt",
            }
            assert op_metrics["count"] == 0
            assert op_metrics["lastAt"] is None

    def test_inference_reflects_a_completed_embed_call(self) -> None:
        with _client() as c:
            r = c.post("/embed", json={"texts": ["hello"]})
            assert r.status_code == 200
            body = c.get("/stats").json()
        assert body["inference"]["embed"]["count"] >= 1
        assert body["inference"]["embed"]["lastAt"] is not None
        assert body["inference"]["rerank"]["count"] == 0
        assert body["inference"]["rerank"]["lastAt"] is None

    def test_config_reports_sizing_not_secrets(self) -> None:
        with _client() as c:
            body = c.get("/stats").json()
        settings = get_settings()
        assert body["config"] == {
            "workers": settings.embedder_workers,
            "maxQueue": settings.embedder_max_queue,
            "onnxThreads": settings.memory_onnx_threads,
            "onnxCuda": settings.memory_onnx_cuda,
        }

    def test_model_reports_names_not_paths(self) -> None:
        with _client() as c:
            body = c.get("/stats").json()
        settings = get_settings()
        assert body["model"] == {
            "embedding": settings.memory_embedding_model,
            "embeddingDim": settings.memory_embedding_dim,
            "reranker": None,  # fake reranker double -> loaded_reranker_model() is None
        }


class TestStatsAuth:
    def test_401_without_token_when_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "s3cret")
        get_settings.cache_clear()
        with _client() as c:
            assert c.get("/stats").status_code == 401
            ok = c.get("/stats", headers={"Authorization": "Bearer s3cret"})
            assert ok.status_code == 200

    def test_200_when_no_token_configured(self) -> None:
        with _client() as c:
            assert c.get("/stats").status_code == 200


class TestStatsNoLeak:
    def test_response_never_contains_token_or_filesystem_paths(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "s3cret")
        get_settings.cache_clear()
        with _client() as c:
            r = c.get("/stats", headers={"Authorization": "Bearer s3cret"})
        text = r.text
        assert "s3cret" not in text
        assert "Authorization" not in text
        assert "/proc" not in text
        assert "/sys/fs/cgroup" not in text


def test_healthz_stays_byte_identical() -> None:
    with _client() as c:
        body = c.get("/healthz").json()
    assert body == {
        "status": "ok",
        "embedder": True,
        "embedderState": "loaded",
        "reranker": True,
        "rerankerEnabled": True,
        "model": get_settings().memory_embedding_model,
        "dim": get_settings().memory_embedding_dim,
        "rerankerModel": None,
        "version": "1.13.0",
    }
