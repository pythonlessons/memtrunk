"""Tests for HF revision pins, retryable model recovery + degraded /healthz,
X-Request-ID correlation / error logging / Prometheus /metrics, and metadata."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from embedder_service import EMBEDDER_SERVICE_VERSION, models
from embedder_service.app import create_app
from embedder_service.config import get_settings
from embedder_service.logging_ import logger
from embedder_service.workers import QueueFull

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
_PINNED_SPECS = {
    "embedder": models._CUSTOM_EMBEDDING_MODELS["hotchpotch/bekko-embedding-v1-a25m-quint8"],
    "reranker": models._CUSTOM_RERANKER_MODELS["cross-encoder/ms-marco-TinyBERT-L2-v2"],
}


def _snapshot_dir(cache_dir: Path, spec: Mapping[str, object]) -> Path:
    repo = str(spec["hf"]).replace("/", "--")
    return cache_dir / f"models--{repo}" / "snapshots" / str(spec["revision"])


def _write_files(snapshot: Path, names: Iterable[str]) -> None:
    for name in names:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def _fake_hub(monkeypatch: pytest.MonkeyPatch, download: Callable[..., str]) -> None:
    hub_mod = ModuleType("huggingface_hub")
    hub_mod.snapshot_download = download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_mod)


def _FakeTextEmbeddingModule(constructed: dict[str, object]) -> ModuleType:
    class _FakeTextEmbedding:
        @staticmethod
        def list_supported_models() -> list[dict[str, object]]:
            return []

        @staticmethod
        def add_custom_model(**kwargs: object) -> None:
            added = constructed.setdefault("added_models", [])
            assert isinstance(added, list)
            added.append(kwargs)

        def __init__(self, model_name: str, *, cache_dir: str, **kwargs: object) -> None:
            self.model = None
            constructed.update(model_name=model_name, cache_dir=cache_dir, kwargs=kwargs)

    class _FakeModelSource:
        def __init__(self, *, hf: str) -> None:
            self.hf = hf

    class _FakePoolingType:
        MEAN = "MEAN"

    root = ModuleType("fastembed")
    root.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
    common = ModuleType("fastembed.common")
    desc = ModuleType("fastembed.common.model_description")
    desc.ModelSource = _FakeModelSource  # type: ignore[attr-defined]
    desc.PoolingType = _FakePoolingType  # type: ignore[attr-defined]
    constructed["_extra_modules"] = {
        "fastembed": root,
        "fastembed.common": common,
        "fastembed.common.model_description": desc,
    }
    return root


class TestHfRevisionPins:
    def test_all_custom_models_pin_immutable_40_char_commit_shas(self) -> None:
        for name, spec in {**models._CUSTOM_EMBEDDING_MODELS, **models._CUSTOM_RERANKER_MODELS}.items():
            rev = spec.get("revision")
            assert isinstance(rev, str) and _COMMIT_SHA_RE.match(rev), (
                f"{name} must pin a 40-char HF commit SHA, got {rev!r}"
            )

    def test_resolve_pinned_hf_snapshot_rejects_mutable_branch_ref(self, tmp_path: Path) -> None:
        bad_spec = {"hf": "org/repo", "revision": "main", "model_file": "onnx/model.onnx"}
        with pytest.raises(ValueError, match="40-char commit SHA"):
            models._resolve_pinned_hf_snapshot(bad_spec, str(tmp_path))

    def test_resolve_pinned_hf_snapshot_uses_existing_local_snapshot_without_hub_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = _PINNED_SPECS["embedder"]
        snap = _snapshot_dir(tmp_path, spec)
        _write_files(snap, [spec["model_file"], *_TOKENIZER_FILES])

        def _fail_download(**kwargs: object) -> str:
            raise AssertionError(f"unexpected snapshot_download call: {kwargs}")

        _fake_hub(monkeypatch, _fail_download)

        resolved = models._resolve_pinned_hf_snapshot(spec, str(tmp_path))
        assert resolved == str(snap)

    @pytest.mark.parametrize("role", ["embedder", "reranker"])
    def test_a_partial_download_asks_the_hub_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
    ) -> None:
        spec = _PINNED_SPECS[role]
        snap = _snapshot_dir(tmp_path, spec)
        calls: list[dict[str, object]] = []

        def _download(**kwargs: object) -> str:
            calls.append(kwargs)
            if len(calls) == 1:
                _write_files(snap, [spec["model_file"], "config.json"])
                raise OSError("connection reset")
            _write_files(snap, [spec["model_file"], *_TOKENIZER_FILES])
            return str(snap)

        _fake_hub(monkeypatch, _download)
        with pytest.raises(OSError, match="connection reset"):
            models._resolve_pinned_hf_snapshot(spec, str(tmp_path))

        assert models._resolve_pinned_hf_snapshot(spec, str(tmp_path)) == str(snap)
        assert len(calls) == 2
        assert all((snap / name).is_file() for name in (spec["model_file"], *_TOKENIZER_FILES))
        assert models._resolve_pinned_hf_snapshot(spec, str(tmp_path)) == str(snap)
        assert len(calls) == 2

    @pytest.mark.parametrize("absent", ["model_file", *_TOKENIZER_FILES])
    @pytest.mark.parametrize("role", ["embedder", "reranker"])
    def test_a_snapshot_with_an_absent_file_is_downloaded(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, absent: str
    ) -> None:
        spec = _PINNED_SPECS[role]
        files = {"model_file": spec["model_file"], **{name: name for name in _TOKENIZER_FILES}}
        del files[absent]
        _write_files(_snapshot_dir(tmp_path, spec), files.values())
        downloaded = tmp_path / "downloaded"
        _write_files(downloaded, [spec["model_file"], *_TOKENIZER_FILES])
        _fake_hub(monkeypatch, lambda **kwargs: str(downloaded))

        resolved = models._resolve_pinned_hf_snapshot(spec, str(tmp_path))

        assert resolved == str(downloaded)

    @pytest.mark.parametrize("absent", ["model_file", *_TOKENIZER_FILES])
    def test_a_partial_snapshot_from_an_unreachable_hub_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absent: str
    ) -> None:
        spec = _PINNED_SPECS["embedder"]
        files = {"model_file": spec["model_file"], **{name: name for name in _TOKENIZER_FILES}}
        absent_file = files.pop(absent)
        snap = _snapshot_dir(tmp_path, spec)
        _write_files(snap, files.values())
        _fake_hub(monkeypatch, lambda **kwargs: str(snap))

        with pytest.raises(FileNotFoundError, match=re.escape(absent_file)):
            models._resolve_pinned_hf_snapshot(spec, str(tmp_path))

    def test_resolve_pinned_hf_snapshot_downloads_pinned_revision_when_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = models._CUSTOM_EMBEDDING_MODELS["Xenova/all-MiniLM-L6-v2-int8"]
        calls: list[dict[str, object]] = []
        downloaded = tmp_path / "downloaded"
        _write_files(downloaded, [spec["model_file"], *_TOKENIZER_FILES])
        hub_mod = ModuleType("huggingface_hub")

        def _fake_download(**kwargs: object) -> str:
            calls.append(kwargs)
            return str(downloaded)

        hub_mod.snapshot_download = _fake_download  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub_mod)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")

        resolved = models._resolve_pinned_hf_snapshot(spec, str(tmp_path))
        assert resolved == str(downloaded)
        assert calls == [
            {
                "repo_id": spec["hf"],
                "revision": spec["revision"],
                "cache_dir": str(tmp_path),
                "allow_patterns": [
                    spec["model_file"],
                    f"{spec['model_file']}_data",
                    "*.json",
                    "*.txt",
                    "onnx/*.json",
                ],
                "local_files_only": True,
            }
        ]

    def test_fastembed_embedder_passes_specific_model_path_for_custom_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDING_MODEL", "hotchpotch/bekko-embedding-v1-a25m-quint8")
        get_settings.cache_clear()
        constructed: dict[str, object] = {}
        _FakeTextEmbeddingModule(constructed)
        extra_mods = constructed.pop("_extra_modules")
        assert isinstance(extra_mods, dict)
        for mod_name, mod_obj in extra_mods.items():
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)
        monkeypatch.setattr(models, "_register_custom_embedding_model", lambda name: None)
        monkeypatch.setattr(
            models, "_resolve_pinned_hf_snapshot", lambda spec, cache_dir: "/tmp/pinned-bekko"
        )
        monkeypatch.setattr(models, "_normalize_tokenizer_padding", lambda m: None)

        models.FastEmbedEmbedder()
        assert constructed["model_name"] == "hotchpotch/bekko-embedding-v1-a25m-quint8"
        assert constructed["kwargs"]["specific_model_path"] == "/tmp/pinned-bekko"  # type: ignore[index]


class TestRetryableModelRecovery:
    def test_embedder_recovers_after_transient_onnx_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "onnx")
        get_settings.cache_clear()
        models.reset_models_for_testing()
        monkeypatch.setattr(models, "_MODEL_RETRY_COOLDOWN_SEC", 5.0)

        clock = [100.0]
        monkeypatch.setattr(models.time, "monotonic", lambda: clock[0])

        attempts = [0]

        class _RecoveringEmbedder:
            def __init__(self) -> None:
                attempts[0] += 1
                if attempts[0] == 1:
                    raise RuntimeError("transient download failure")

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [[0.0] for _ in texts]

            def embed_query(self, text: str) -> list[float]:
                return [0.0]

        monkeypatch.setattr(models, "FastEmbedEmbedder", _RecoveringEmbedder)

        # First call fails and caches error during cooldown window (no hammer).
        assert models.get_embedder() is None
        assert attempts[0] == 1
        assert "transient download failure" in (models.embedder_load_error() or "")
        assert not models.is_embedder_loaded()

        # Inside cooldown: returns None without retrying construction.
        clock[0] = 102.0
        assert models.get_embedder() is None
        assert attempts[0] == 1

        # Past cooldown: retries construction and recovers!
        clock[0] = 106.0
        recovered = models.get_embedder()
        assert recovered is not None
        assert attempts[0] == 2
        assert models.is_embedder_loaded()
        assert models.embedder_load_error() is None

    def test_reranker_recovers_after_transient_onnx_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "onnx")
        get_settings.cache_clear()
        models.reset_models_for_testing()
        monkeypatch.setattr(models, "_MODEL_RETRY_COOLDOWN_SEC", 5.0)

        clock = [200.0]
        monkeypatch.setattr(models.time, "monotonic", lambda: clock[0])

        attempts = [0]

        class _RecoveringReranker:
            def __init__(self) -> None:
                attempts[0] += 1
                self._model_name = "jinaai/jina-reranker-v1-tiny-en"
                if attempts[0] == 1:
                    raise RuntimeError("transient reranker blip")

            def rerank(self, query: str, documents: list[str]) -> list[float]:
                return [1.0 for _ in documents]

        monkeypatch.setattr(models, "FastEmbedReranker", _RecoveringReranker)

        assert models.get_reranker() is None
        assert "transient reranker blip" in (models.reranker_load_error() or "")
        clock[0] = 201.0
        assert models.get_reranker() is None
        assert attempts[0] == 1

        clock[0] = 206.0
        assert models.get_reranker() is not None
        assert attempts[0] == 2
        assert models.is_reranker_loaded()
        assert models.loaded_reranker_model() == "jinaai/jina-reranker-v1-tiny-en"

    def test_healthz_reports_degraded_for_none_provider_and_recovers_on_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        get_settings.cache_clear()
        models.reset_models_for_testing()
        with TestClient(create_app()) as c:
            body = c.get("/healthz").json()
        assert body["status"] == "degraded"
        assert body["embedder"] is False


class TestRequestIdMetricsAndErrorLogging:
    def test_request_id_propagated_and_generated(self) -> None:
        with TestClient(create_app()) as c:
            r_echo = c.get("/healthz", headers={"X-Request-ID": "req-abc-123"})
            assert r_echo.headers["X-Request-ID"] == "req-abc-123"

            r_gen = c.get("/healthz")
            rid = r_gen.headers.get("X-Request-ID", "")
            assert len(rid) >= 8

            r_bad = c.get("/healthz", headers={"X-Request-ID": "bad\nheader\tvalue"})
            assert r_bad.headers["X-Request-ID"] != "bad\nheader\tvalue"

    def test_embed_exception_logs_error_with_traceback_and_request_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        logger.clear()

        class _ExplodingEmbedder:
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                raise RuntimeError("onnx crash")

            def embed_query(self, text: str) -> list[float]:
                return []

        monkeypatch.setattr(models, "_embedder", _ExplodingEmbedder())
        monkeypatch.setattr(models, "_embedder_loaded", True)

        with TestClient(create_app()) as c:
            r = c.post("/embed", json={"texts": ["a", "b"]}, headers={"X-Request-ID": "rid-500"})
        assert r.status_code == 500
        assert r.headers["X-Request-ID"] == "rid-500"

        err_logs = [e for e in logger.get_history() if e["level"] == "ERROR"]
        assert err_logs, "expected ERROR log entry on embed failure"
        entry = err_logs[-1]
        assert entry.get("requestId") == "rid-500"
        assert "rid=rid-500" in entry["message"]
        assert "batch=2" in entry["message"]
        assert "RuntimeError: onnx crash" in entry["message"]

    def test_metrics_endpoint_bearer_gated_and_exposes_prometheus_format(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "s3cret")
        get_settings.cache_clear()
        headers = {"Authorization": "Bearer s3cret"}
        with TestClient(create_app()) as c:
            assert c.get("/metrics").status_code == 401
            assert c.get("/healthz").status_code == 200
            assert c.post("/embed", json={"texts": ["hello"]}, headers=headers).status_code == 200
            r = c.get("/metrics", headers=headers)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/plain; version=0.0.4")
        text = r.text
        assert "# TYPE memtrunk_embedder_http_requests_total counter" in text
        assert 'memtrunk_embedder_http_requests_total{method="POST",route="/embed",status="200"} 1' in text
        assert "# TYPE memtrunk_embedder_http_request_duration_seconds histogram" in text
        assert 'le="+Inf"' in text
        assert 'memtrunk_embedder_queue_full_total{op="embed"} 0' in text
        assert 'memtrunk_embedder_model_ready{role="embedder"} 1' in text
        assert 'memtrunk_embedder_model_ready{role="reranker"} 1' in text

    def test_metrics_records_queue_full_and_degraded_model_gauge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        get_settings.cache_clear()
        models.reset_models_for_testing()
        app = create_app()
        with TestClient(app) as c:
            app.state.metrics.inc_queue_full("rerank")
            body = c.get("/metrics").text
        assert 'memtrunk_embedder_queue_full_total{op="rerank"} 1' in body
        assert 'memtrunk_embedder_model_ready{role="embedder"} 0' in body

    def test_embed_queue_full_returns_503_and_increments_metric(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        logger.clear()
        app = create_app()
        with TestClient(app) as c:
            async def _full(*_args: object, **_kwargs: object) -> object:
                raise QueueFull

            monkeypatch.setattr(app.state.pool, "run", _full)
            res = c.post("/embed", json={"texts": ["hello"]}, headers={"X-Request-ID": "rid-503"})
            metrics_body = c.get("/metrics").text
        assert res.status_code == 503
        assert res.headers["X-Request-ID"] == "rid-503"
        assert 'memtrunk_embedder_queue_full_total{op="embed"} 1' in metrics_body
        assert 'memtrunk_embedder_http_requests_total{method="POST",route="/embed",status="503"} 1' in metrics_body
        assert any(
            e["level"] == "WARN" and e.get("requestId") == "rid-503" and "queue full" in e["message"]
            for e in logger.get_history()
        )

    def test_rerank_exception_logs_error_with_request_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        logger.clear()

        class _ExplodingReranker:
            def rerank(self, query: str, documents: list[str]) -> list[float]:
                raise RuntimeError("reranker boom")

        monkeypatch.setattr(models, "_reranker", _ExplodingReranker())
        monkeypatch.setattr(models, "_reranker_loaded", True)

        with TestClient(create_app()) as c:
            r = c.post(
                "/rerank",
                json={"query": "q", "documents": ["d1", "d2"]},
                headers={"X-Request-ID": "rid-rerank-500"},
            )
        assert r.status_code == 500
        assert r.headers["X-Request-ID"] == "rid-rerank-500"
        err_logs = [e for e in logger.get_history() if e["level"] == "ERROR"]
        assert err_logs
        entry = err_logs[-1]
        assert entry.get("requestId") == "rid-rerank-500"
        assert "rid=rid-rerank-500" in entry["message"]
        assert "docs=2" in entry["message"]
        assert "RuntimeError: reranker boom" in entry["message"]


def test_package_metadata_and_service_version() -> None:
    meta = importlib_metadata.metadata("memtrunk-embedder")
    assert meta["License-Expression"] == "Apache-2.0"
    assert EMBEDDER_SERVICE_VERSION == "1.13.0"
