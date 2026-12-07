"""License gate tests: every model the service can download has a declared license.

All offline. The table `models.ALLOWED_MODELS` is the single source of truth, so these
tests tie it to the registries and to the startup check. The license values come from
the Hugging Face model card API and are recorded in the table itself."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from embedder_service import models
from embedder_service.app import create_app
from embedder_service.config import get_settings
from embedder_service.logging_ import logger

ROLES = ["embedding", "reranker"]
DENIED_LICENSES = {"", "unknown", "other"}
SETTING_BY_ROLE = {"embedding": "MEMORY_EMBEDDING_MODEL", "reranker": "MEMORY_RERANKER_MODEL"}
UNLISTED_EMBEDDING = "BAAI/bge-small-en-v1.5"
UNLISTED_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
REMOVED_RERANKERS = ["BAAI/bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3-int8"]


def _is_denied(license_id: str) -> bool:
    lowered = license_id.strip().lower()
    return lowered in DENIED_LICENSES or "-nc" in lowered


def _rows(role: str) -> list[models.AllowedModel]:
    return [row for row in models.ALLOWED_MODELS if row.role == role]


def _custom_registry(role: str) -> dict[str, dict]:
    return {
        "embedding": models._CUSTOM_EMBEDDING_MODELS,
        "reranker": models._CUSTOM_RERANKER_MODELS,
    }[role]


def _use_onnx(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "onnx")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "onnx")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    models.reset_models_for_testing()
    logger.clear()


class TestLicenseTable:
    @pytest.mark.parametrize("role", ROLES)
    def test_custom_registry_entries_and_license_rows_agree(self, role: str) -> None:
        rows = {row.name for row in _rows(role) if not row.native}
        assert rows == set(_custom_registry(role))

    @pytest.mark.parametrize("role", ROLES)
    def test_native_rows_are_not_custom_registry_keys(self, role: str) -> None:
        assert not {row.name for row in _rows(role) if row.native} & set(_custom_registry(role))

    @pytest.mark.parametrize("role", ROLES)
    def test_row_repository_matches_the_registry_download_source(self, role: str) -> None:
        registry = _custom_registry(role)
        for row in _rows(role):
            if not row.native:
                assert row.repo == registry[row.name]["hf"]

    def test_names_are_unique_within_a_role(self) -> None:
        keys = [(row.role, row.name) for row in models.ALLOWED_MODELS]
        assert len(keys) == len(set(keys))

    @pytest.mark.parametrize("row", models.ALLOWED_MODELS, ids=lambda row: row.name)
    def test_every_row_declares_a_license_and_a_hugging_face_source(
        self, row: models.AllowedModel
    ) -> None:
        assert row.license.strip()
        assert row.license_url.startswith("https://huggingface.co/")
        assert row.license_url.endswith(row.repo)

    @pytest.mark.parametrize("row", models.ALLOWED_MODELS, ids=lambda row: row.name)
    def test_no_license_is_in_the_deny_set(self, row: models.AllowedModel) -> None:
        assert not _is_denied(row.license)

    @pytest.mark.parametrize(
        "license_id", ["cc-by-nc-4.0", "CC-BY-NC-SA-4.0", "", "  ", "unknown", "other"]
    )
    def test_deny_check_flags_known_bad_values(self, license_id: str) -> None:
        assert _is_denied(license_id)

    @pytest.mark.parametrize("license_id", ["mit", "apache-2.0"])
    def test_deny_check_passes_permissive_values(self, license_id: str) -> None:
        assert not _is_denied(license_id)

    @pytest.mark.parametrize("role", ROLES)
    def test_shipped_defaults_are_allowed(self, role: str, monkeypatch) -> None:
        monkeypatch.delenv("MEMORY_EMBEDDING_MODEL", raising=False)
        monkeypatch.delenv("MEMORY_RERANKER_MODEL", raising=False)
        get_settings.cache_clear()
        settings = get_settings()
        default = {
            "embedding": settings.memory_embedding_model,
            "reranker": settings.memory_reranker_model,
        }[role]
        assert default in models.allowed_model_names(role)

    def test_tinybert_entry_names_the_upstream_repository_and_pinned_revision(self) -> None:
        spec = models._CUSTOM_RERANKER_MODELS["cross-encoder/ms-marco-TinyBERT-L2-v2"]
        assert spec == {
            "hf": "cross-encoder/ms-marco-TinyBERT-L2-v2",
            "revision": "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc",
            "model_file": "onnx/model.onnx",
        }

    def test_removed_reranker_has_no_registry_entry_and_no_row(self) -> None:
        assert "BAAI/bge-reranker-v2-m3" not in models._CUSTOM_RERANKER_MODELS
        assert "BAAI/bge-reranker-v2-m3" not in models.allowed_model_names("reranker")


class TestUnlistedModelRefusal:
    def test_unlisted_reranker_fails_without_opt_in_and_never_degrades_to_none(
        self, monkeypatch
    ) -> None:
        _use_onnx(monkeypatch, MEMORY_RERANKER_MODEL=UNLISTED_RERANKER)
        for _ in range(2):
            with pytest.raises(models.ModelConfigError) as excinfo:
                models.get_reranker()
        message = str(excinfo.value)
        assert "MEMORY_RERANKER_MODEL" in message
        assert UNLISTED_RERANKER in message
        assert "MEMORY_ALLOW_UNLISTED_MODELS" in message
        assert all(name in message for name in models.allowed_model_names("reranker"))
        assert not any(name in message for name in models.allowed_model_names("embedding"))

    def test_unlisted_embedder_fails_without_opt_in(self, monkeypatch) -> None:
        _use_onnx(monkeypatch, MEMORY_EMBEDDING_MODEL=UNLISTED_EMBEDDING)
        with pytest.raises(models.ModelConfigError) as excinfo:
            models.get_embedder()
        message = str(excinfo.value)
        assert "MEMORY_EMBEDDING_MODEL" in message
        assert UNLISTED_EMBEDDING in message
        assert all(name in message for name in models.allowed_model_names("embedding"))

    def test_unlisted_reranker_loads_the_native_path_with_opt_in_and_warns(
        self, monkeypatch
    ) -> None:
        _use_onnx(
            monkeypatch,
            MEMORY_RERANKER_MODEL=UNLISTED_RERANKER,
            MEMORY_ALLOW_UNLISTED_MODELS="true",
        )
        registered: list[str] = []
        monkeypatch.setattr(models, "_register_custom_reranker_model", registered.append)
        monkeypatch.setattr(models, "_sanity_check_reranker", lambda model: None)
        constructed: dict[str, object] = {}

        class _FakeTextCrossEncoder:
            def __init__(self, *, model_name: str, cache_dir: str, **kwargs: object) -> None:
                constructed.update(model_name=model_name, kwargs=kwargs)

        module = ModuleType("fastembed.rerank.cross_encoder")
        module.TextCrossEncoder = _FakeTextCrossEncoder  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", module)

        assert models.get_reranker() is not None
        assert registered == []
        assert constructed["model_name"] == UNLISTED_RERANKER
        assert "specific_model_path" not in constructed["kwargs"]  # type: ignore[operator]
        warnings = [e["message"] for e in logger.get_history() if e["level"] == "WARN"]
        assert len(warnings) == 1
        assert UNLISTED_RERANKER in warnings[0]
        assert "license" in warnings[0]
        assert "responsibility" in warnings[0]

    def test_unlisted_embedder_loads_the_native_path_with_opt_in_and_warns(
        self, monkeypatch
    ) -> None:
        _use_onnx(
            monkeypatch,
            MEMORY_EMBEDDING_MODEL=UNLISTED_EMBEDDING,
            MEMORY_ALLOW_UNLISTED_MODELS="true",
        )
        registered: list[str] = []
        monkeypatch.setattr(models, "_register_custom_embedding_model", registered.append)
        monkeypatch.setattr(models, "_normalize_tokenizer_padding", lambda model: None)
        constructed: dict[str, object] = {}

        class _FakeTextEmbedding:
            def __init__(self, model_name: str, **kwargs: object) -> None:
                constructed.update(model_name=model_name, kwargs=kwargs)

        module = ModuleType("fastembed")
        module.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fastembed", module)

        assert models.get_embedder() is not None
        assert registered == []
        assert constructed["model_name"] == UNLISTED_EMBEDDING
        warnings = [e["message"] for e in logger.get_history() if e["level"] == "WARN"]
        assert len(warnings) == 1
        assert UNLISTED_EMBEDDING in warnings[0]

    @pytest.mark.parametrize("opt_in", ["false", "true"])
    @pytest.mark.parametrize("name", REMOVED_RERANKERS)
    def test_removed_reranker_fails_with_its_specific_message(
        self, monkeypatch, name: str, opt_in: str
    ) -> None:
        _use_onnx(monkeypatch, MEMORY_RERANKER_MODEL=name, MEMORY_ALLOW_UNLISTED_MODELS=opt_in)
        with pytest.raises(models.ModelConfigError, match="no licensed ONNX source") as excinfo:
            models.get_reranker()
        assert name in str(excinfo.value)
        assert "MEMORY_RERANKER_MODEL" in str(excinfo.value)

    def test_listed_models_load_without_opt_in_and_without_a_warning(self, monkeypatch) -> None:
        _use_onnx(monkeypatch)
        monkeypatch.setattr(models, "_construct_reranker", lambda cache_dir: object())
        monkeypatch.setattr(models, "FastEmbedEmbedder", lambda: object())
        assert models.get_reranker() is not None
        assert models.get_embedder() is not None
        assert not [e for e in logger.get_history() if e["level"] == "WARN"]

    def test_fake_and_none_providers_skip_the_check(self, monkeypatch) -> None:
        _use_onnx(monkeypatch, MEMORY_RERANKER_MODEL=UNLISTED_RERANKER)
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
        monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        get_settings.cache_clear()
        assert isinstance(models.get_reranker(), models.FakeReranker)
        assert models.get_embedder() is None

    def test_warm_models_does_not_swallow_a_config_error(self, monkeypatch) -> None:
        _use_onnx(monkeypatch, MEMORY_RERANKER_MODEL=UNLISTED_RERANKER)
        monkeypatch.setattr(models, "FastEmbedEmbedder", lambda: object())
        with pytest.raises(models.ModelConfigError):
            models.warm_models()

    def test_service_startup_fails_for_an_unlisted_reranker(self, monkeypatch) -> None:
        _use_onnx(monkeypatch, MEMORY_RERANKER_MODEL=UNLISTED_RERANKER)
        monkeypatch.setattr(models, "FastEmbedEmbedder", lambda: object())
        with pytest.raises(models.ModelConfigError, match="MEMORY_RERANKER_MODEL"):
            with TestClient(create_app()):
                pass

    def test_service_startup_fails_for_a_removed_reranker(self, monkeypatch) -> None:
        _use_onnx(monkeypatch, MEMORY_RERANKER_MODEL="BAAI/bge-reranker-v2-m3")
        monkeypatch.setattr(models, "FastEmbedEmbedder", lambda: object())
        with pytest.raises(models.ModelConfigError, match="no licensed ONNX source"):
            with TestClient(create_app()):
                pass


@pytest.fixture
def fake_fastembed(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Fake fastembed at its import boundary, so a name that passes the gate is
    recorded instead of downloaded."""
    constructed: dict[str, list[str]] = {"embedding": [], "reranker": []}

    class _FakeTextEmbedding:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            constructed["embedding"].append(model_name)

    class _FakeTextCrossEncoder:
        def __init__(self, *, model_name: str, cache_dir: str, **kwargs: object) -> None:
            constructed["reranker"].append(model_name)

    fastembed = ModuleType("fastembed")
    fastembed.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
    cross_encoder = ModuleType("fastembed.rerank.cross_encoder")
    cross_encoder.TextCrossEncoder = _FakeTextCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fastembed)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", cross_encoder)
    monkeypatch.setattr(models, "_normalize_tokenizer_padding", lambda model: None)
    monkeypatch.setattr(models, "_sanity_check_reranker", lambda model: None)
    return constructed


def _load(role: str) -> object:
    return models.get_embedder() if role == "embedding" else models.get_reranker()


def _spellings(name: str) -> list[str]:
    variants = [name.lower(), name.upper(), f"  {name}  ", f"\t{name.lower()}\n"]
    return [variant for variant in variants if variant != name]


LISTED_SPELLINGS = [
    pytest.param(row.role, variant, id=f"{row.role}-{variant!r}")
    for row in models.ALLOWED_MODELS
    for variant in _spellings(row.name)
]
BLOCKED_SPELLINGS = [
    pytest.param(role, variant, id=f"{role}-{variant!r}")
    for role in ROLES
    for variant in [
        "baai/bge-reranker-v2-m3",
        "BAAI/bge-reranker-v2-m3-INT8",
        "  BAAI/bge-reranker-v2-m3  ",
        "\tbaai/bge-reranker-v2-m3-int8\n",
    ]
]


class TestNameNormalization:
    """fastembed matches model names with `.lower()`. The gate compares a name after
    `strip()` and `lower()`, so a spelling variant cannot reach fastembed."""

    @pytest.mark.parametrize("opt_in", ["false", "true"])
    @pytest.mark.parametrize(("role", "name"), BLOCKED_SPELLINGS)
    def test_blocked_name_is_refused_in_any_spelling(
        self, monkeypatch, fake_fastembed, role: str, name: str, opt_in: str
    ) -> None:
        _use_onnx(monkeypatch, MEMORY_ALLOW_UNLISTED_MODELS=opt_in)
        monkeypatch.setenv(SETTING_BY_ROLE[role], name)
        get_settings.cache_clear()
        with pytest.raises(models.ModelConfigError, match="no licensed ONNX source"):
            _load(role)
        assert fake_fastembed == {"embedding": [], "reranker": []}

    @pytest.mark.parametrize("opt_in", ["false", "true"])
    @pytest.mark.parametrize(("role", "name"), LISTED_SPELLINGS)
    def test_listed_name_in_another_spelling_is_refused_with_the_exact_name(
        self, monkeypatch, fake_fastembed, role: str, name: str, opt_in: str
    ) -> None:
        _use_onnx(monkeypatch, MEMORY_ALLOW_UNLISTED_MODELS=opt_in)
        monkeypatch.setenv(SETTING_BY_ROLE[role], name)
        get_settings.cache_clear()
        exact = next(row.name for row in _rows(role) if row.name.lower() == name.strip().lower())
        with pytest.raises(models.ModelConfigError, match="exact") as excinfo:
            _load(role)
        assert exact in str(excinfo.value)
        assert fake_fastembed == {"embedding": [], "reranker": []}

    def test_direct_embedder_construction_passes_the_gate(
        self, monkeypatch, fake_fastembed
    ) -> None:
        _use_onnx(monkeypatch, MEMORY_EMBEDDING_MODEL=UNLISTED_EMBEDDING)
        with pytest.raises(models.ModelConfigError):
            models.FastEmbedEmbedder()
        assert fake_fastembed["embedding"] == []

    def test_direct_reranker_construction_passes_the_gate(
        self, monkeypatch, fake_fastembed
    ) -> None:
        _use_onnx(monkeypatch, MEMORY_RERANKER_MODEL=UNLISTED_RERANKER)
        with pytest.raises(models.ModelConfigError):
            models._construct_reranker("/tmp/cache")
        assert fake_fastembed["reranker"] == []
