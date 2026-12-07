"""Model-construction tests: reranker model selection + the int8 custom-model seam.
All offline — every construction is either provider=fake or stubs the construction
helpers, so the real fastembed package is never imported (no model download either,
only the SELECTION of a model is tested)."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from embedder_service import models
from embedder_service.config import get_settings

TINY = "jinaai/jina-reranker-v1-tiny-en"
TINYBERT = "cross-encoder/ms-marco-TinyBERT-L2-v2"
BEKKO_QUINT8 = "hotchpotch/bekko-embedding-v1-a25m-quint8"


def _FakeCrossEncoderModule(constructed: dict[str, object]) -> ModuleType:
    """Stand-in for `fastembed.rerank.cross_encoder`, injected via `sys.modules` so
    `_construct_reranker`'s function-local import resolves to it. Records what the
    constructor was asked for; loads nothing and never imports real fastembed (its
    parent packages are never touched, since the fully-qualified key short-circuits
    the import machinery)."""

    class _FakeTextCrossEncoder:
        def __init__(self, *, model_name: str, cache_dir: str, **kwargs: object) -> None:
            constructed.update(model_name=model_name, cache_dir=cache_dir, kwargs=kwargs)

    module = ModuleType("fastembed.rerank.cross_encoder")
    module.TextCrossEncoder = _FakeTextCrossEncoder  # type: ignore[attr-defined]
    return module


class TestRerankerModelSelection:
    def test_default_is_tinybert_with_no_env_set(self, monkeypatch) -> None:
        """The shipped default must BE the model production runs — no flag, no tier."""
        monkeypatch.delenv("MEMORY_RERANKER_MODEL", raising=False)
        get_settings.cache_clear()
        assert get_settings().memory_reranker_model == TINYBERT

    def test_builds_and_reports_the_configured_default(self, monkeypatch) -> None:
        sentinel = object()
        monkeypatch.setattr(models, "_construct_reranker", lambda cache_dir: sentinel)
        reranker = models.FastEmbedReranker()
        assert reranker._model is sentinel
        assert reranker._model_name == TINYBERT

    def test_jina_tiny_stays_reachable_when_named_explicitly(self, monkeypatch) -> None:
        monkeypatch.setenv("MEMORY_RERANKER_MODEL", TINY)
        get_settings.cache_clear()
        sentinel = object()
        monkeypatch.setattr(models, "_construct_reranker", lambda cache_dir: sentinel)
        reranker = models.FastEmbedReranker()
        assert reranker._model is sentinel
        assert reranker._model_name == TINY

    def test_tinybert_is_registered_as_a_custom_model_before_construction(
        self, monkeypatch
    ) -> None:
        """TinyBERT is not in fastembed's native registry, so selecting it must still go
        through `add_custom_model` — sourced from the upstream repository's ONNX export."""
        monkeypatch.setenv("MEMORY_RERANKER_MODEL", TINYBERT)
        get_settings.cache_clear()
        registered: list[str] = []
        pinned: list[str] = []
        monkeypatch.setattr(models, "_register_custom_reranker_model", registered.append)
        def _stub_resolve(spec: dict[str, str], _cache_dir: str) -> str:
            pinned.append(spec["revision"])
            return "/tmp/pinned-tinybert"

        monkeypatch.setattr(models, "_resolve_pinned_hf_snapshot", _stub_resolve)
        monkeypatch.setattr(models, "_sanity_check_reranker", lambda model: None)
        constructed: dict[str, object] = {}
        monkeypatch.setitem(
            sys.modules,
            "fastembed.rerank.cross_encoder",
            _FakeCrossEncoderModule(constructed),
        )
        models._construct_reranker("/tmp/cache")
        assert registered == [TINYBERT]
        assert pinned == [models._CUSTOM_RERANKER_MODELS[TINYBERT]["revision"]]
        assert constructed["model_name"] == TINYBERT
        assert constructed["kwargs"]["specific_model_path"] == "/tmp/pinned-tinybert"  # type: ignore[index]

    def test_natively_supported_model_skips_custom_registration(self, monkeypatch) -> None:
        monkeypatch.setenv("MEMORY_RERANKER_MODEL", TINY)
        get_settings.cache_clear()
        registered: list[str] = []
        monkeypatch.setattr(models, "_register_custom_reranker_model", registered.append)
        monkeypatch.setattr(models, "_sanity_check_reranker", lambda model: None)
        constructed: dict[str, object] = {}
        monkeypatch.setitem(
            sys.modules,
            "fastembed.rerank.cross_encoder",
            _FakeCrossEncoderModule(constructed),
        )
        models._construct_reranker("/tmp/cache")
        assert registered == []
        assert constructed["model_name"] == TINY

    def test_tinybert_spec_shape(self) -> None:
        spec = models._CUSTOM_RERANKER_MODELS[TINYBERT]
        assert spec["hf"] == "cross-encoder/ms-marco-TinyBERT-L2-v2"
        assert spec["revision"] == "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"
        assert spec["model_file"] == "onnx/model.onnx"


class TestRerankerFailOpen:
    @pytest.mark.parametrize("model_name", [TINY, TINYBERT])
    def test_get_reranker_returns_none_when_construction_fails(
        self, monkeypatch, model_name: str
    ) -> None:
        """A build failure must degrade the rerank stage, never crash the service and
        never silently substitute another model."""
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "onnx")
        monkeypatch.setenv("MEMORY_RERANKER_MODEL", model_name)
        get_settings.cache_clear()
        models.reset_models_for_testing()

        def _broken(cache_dir: str):
            raise RuntimeError("unavailable")

        monkeypatch.setattr(models, "_construct_reranker", _broken)
        assert models.get_reranker() is None
        assert models.loaded_reranker_model() is None

    def test_warm_models_survives_a_failed_reranker(self, monkeypatch) -> None:
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "onnx")
        get_settings.cache_clear()
        models.reset_models_for_testing()

        def _broken(cache_dir: str):
            raise RuntimeError("unavailable")

        monkeypatch.setattr(models, "_construct_reranker", _broken)
        models.warm_models()  # must not raise
        assert models.get_reranker() is None


class TestCustomEmbeddingModels:
    def test_int8_minilm_spec_shape(self) -> None:
        spec = models._CUSTOM_EMBEDDING_MODELS["Xenova/all-MiniLM-L6-v2-int8"]
        assert spec["dim"] == 384
        assert spec["model_file"].endswith("model_quantized.onnx")
        assert spec["pooling"] == "MEAN" and spec["normalization"] is True

    def test_default_is_bekko_quint8_with_no_env_set(self, monkeypatch) -> None:
        """The shipped default must BE the model production runs."""
        monkeypatch.delenv("MEMORY_EMBEDDING_MODEL", raising=False)
        get_settings.cache_clear()
        settings = get_settings()
        assert settings.memory_embedding_model == BEKKO_QUINT8
        assert BEKKO_QUINT8 in models._CUSTOM_EMBEDDING_MODELS
        spec = models._CUSTOM_EMBEDDING_MODELS[BEKKO_QUINT8]
        assert spec["dim"] == settings.memory_embedding_dim == 384


def test_suite_never_imports_the_real_fastembed_dependency() -> None:
    """Every construction in the suite forces provider=fake or stubs the helpers,
    so the heavy fastembed package must never be imported as a result."""
    assert "fastembed" not in sys.modules
