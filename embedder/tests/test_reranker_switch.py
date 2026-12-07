"""The reranker runtime switch: `rerankerEnabled` on `POST /config` loads or releases
the model with no restart. Real models are never built. A counting double replaces
`FastEmbedReranker`, so every test can assert how many loads happened."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from embedder_service import models, runtime_overrides
from embedder_service.app import create_app
from embedder_service.config import get_settings


def _use_provider(monkeypatch: pytest.MonkeyPatch, provider: str | None) -> None:
    if provider is None:
        monkeypatch.delenv("MEMORY_RERANKER_PROVIDER")
    else:
        monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", provider)
    get_settings.cache_clear()
    models.reset_models_for_testing()


@pytest.fixture
def counting_reranker(monkeypatch: pytest.MonkeyPatch) -> type:
    class _CountingReranker:
        constructed = 0

        def __init__(self) -> None:
            type(self).constructed += 1
            self._model_name = "double-reranker"

        def rerank(self, query: str, documents: list[str]) -> list[float]:
            return [1.0 for _ in documents]

    monkeypatch.setattr(models, "FastEmbedReranker", _CountingReranker)
    return _CountingReranker


def _client() -> TestClient:
    return TestClient(create_app())


class TestEffectiveProvider:
    @pytest.mark.parametrize(
        ("env_provider", "override", "expected"),
        [
            ("none", None, "none"),
            ("none", True, "onnx"),
            ("none", False, "none"),
            ("onnx", None, "onnx"),
            ("onnx", True, "onnx"),
            ("onnx", False, "none"),
            ("fake", None, "fake"),
            ("fake", True, "fake"),
            ("fake", False, "none"),
        ],
    )
    def test_override_wins_over_env_and_keeps_a_real_env_provider(
        self,
        monkeypatch: pytest.MonkeyPatch,
        env_provider: str,
        override: bool | None,
        expected: str,
    ) -> None:
        _use_provider(monkeypatch, env_provider)
        runtime_overrides.set_reranker_override(override)
        assert runtime_overrides.effective_reranker_provider() == expected
        assert runtime_overrides.reranker_enabled() is (expected != "none")

    def test_reset_overrides_clears_the_reranker_switch(self) -> None:
        runtime_overrides.set_reranker_override(False)
        runtime_overrides.reset_overrides()
        assert runtime_overrides.reranker_override() is None


class TestConfigBody:
    def test_each_field_alone_and_both_together_are_accepted(self) -> None:
        with _client() as c:
            only_reranker = c.post("/config", json={"rerankerEnabled": False})
            assert only_reranker.status_code == 200
            assert only_reranker.json()["rerankerOverride"] is False
            assert only_reranker.json()["source"] == "env"

            only_batch = c.post("/config", json={"embedderOnnxBatchSize": 3})
            assert only_batch.status_code == 200
            assert only_batch.json()["embedderOnnxBatchSize"] == 3
            assert only_batch.json()["rerankerOverride"] is False

            both = c.post("/config", json={"embedderOnnxBatchSize": 5, "rerankerEnabled": True})
            assert both.status_code == 200
            assert both.json()["embedderOnnxBatchSize"] == 5
            assert both.json()["rerankerOverride"] is True

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"embedderOnnxBatchSize": None},
            {"rerankerEnabled": "yes"},
            {"rerankerEnabled": 1},
            {"rerankerEnabled": "true"},
            {"embedderOnnxBatchSize": "many"},
            {"embedderOnnxBatchSize": 3, "rerankerEnabled": "maybe"},
        ],
    )
    def test_empty_or_badly_typed_bodies_are_422_and_change_nothing(self, body: dict) -> None:
        with _client() as c:
            assert c.post("/config", json=body).status_code == 422
            state = c.get("/config").json()
        assert state["source"] == "env"
        assert state["rerankerOverride"] is None

    def test_post_requires_the_bearer_token_when_one_is_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "s3cret")
        get_settings.cache_clear()
        with _client() as c:
            assert c.post("/config", json={"rerankerEnabled": False}).status_code == 401
            assert runtime_overrides.reranker_override() is None
            ok = c.post(
                "/config",
                json={"rerankerEnabled": False},
                headers={"Authorization": "Bearer s3cret"},
            )
            assert ok.status_code == 200


class TestEnableAndDisable:
    def test_enable_loads_the_model_and_disable_releases_it(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        collected: list[int] = []
        real_collect = models.gc.collect
        monkeypatch.setattr(models.gc, "collect", lambda: collected.append(1) or real_collect())
        with _client() as c:
            before = c.get("/config").json()
            assert (before["rerankerEnabled"], before["rerankerLoaded"]) == (False, False)
            assert counting_reranker.constructed == 0

            enabled = c.post("/config", json={"rerankerEnabled": True}).json()
            assert enabled["rerankerEnabled"] is True
            assert enabled["rerankerOverride"] is True
            assert enabled["rerankerLoaded"] is True
            assert counting_reranker.constructed == 1
            assert isinstance(models._reranker, counting_reranker)
            assert models._reranker_loaded is True
            health = c.get("/healthz").json()
            assert (health["reranker"], health["rerankerEnabled"]) == (True, True)
            assert health["rerankerModel"] == "double-reranker"
            assert c.post("/rerank", json={"query": "q", "documents": ["d"]}).json() == {
                "scores": [1.0]
            }

            disabled = c.post("/config", json={"rerankerEnabled": False}).json()
            assert disabled["rerankerEnabled"] is False
            assert disabled["rerankerOverride"] is False
            assert disabled["rerankerLoaded"] is False
            assert models._reranker is None
            assert models._reranker_loaded is False
            assert collected == [1]
            health = c.get("/healthz").json()
            assert (health["reranker"], health["rerankerEnabled"]) == (False, False)
            assert health["rerankerModel"] is None
            rerank = c.post("/rerank", json={"query": "q", "documents": ["d"]})
            assert (rerank.status_code, rerank.json()) == (503, {"detail": "reranker unavailable"})

    def test_enabling_a_loaded_model_is_a_no_op(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, "onnx")
        with _client() as c:
            assert counting_reranker.constructed == 1
            assert c.post("/config", json={"rerankerEnabled": True}).json()["rerankerLoaded"]
            assert c.post("/config", json={"rerankerEnabled": True}).json()["rerankerLoaded"]
        assert counting_reranker.constructed == 1

    def test_enable_after_disable_loads_again_without_a_stale_latch(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            assert not c.post("/config", json={"rerankerEnabled": False}).json()["rerankerLoaded"]
            assert c.post("/config", json={"rerankerEnabled": True}).json()["rerankerLoaded"]
            assert not c.post("/config", json={"rerankerEnabled": False}).json()["rerankerLoaded"]
            assert c.post("/config", json={"rerankerEnabled": True}).json()["rerankerLoaded"]
        assert counting_reranker.constructed == 2

    def test_enable_keeps_a_real_env_provider_and_disable_selects_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_provider(monkeypatch, "fake")
        with _client() as c:
            assert isinstance(models._reranker, models.FakeReranker)
            assert not c.post("/config", json={"rerankerEnabled": False}).json()["rerankerLoaded"]
            assert c.post("/config", json={"rerankerEnabled": True}).json()["rerankerLoaded"]
        assert isinstance(models._reranker, models.FakeReranker)

    def test_a_refused_model_name_is_a_422_and_the_override_is_not_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_provider(monkeypatch, None)
        monkeypatch.setenv("MEMORY_RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
        get_settings.cache_clear()
        with _client() as c:
            refused = c.post("/config", json={"rerankerEnabled": True})
            assert refused.status_code == 422
            assert "MEMORY_RERANKER_MODEL" in refused.json()["detail"]
            state = c.get("/config").json()
        assert (state["rerankerOverride"], state["rerankerEnabled"]) == (None, False)

    def test_a_422_on_a_combined_body_changes_neither_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_provider(monkeypatch, None)
        monkeypatch.setenv("MEMORY_RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
        get_settings.cache_clear()
        with _client() as c:
            assert c.post("/config", json={"embedderOnnxBatchSize": 3}).status_code == 200
            refused = c.post("/config", json={"embedderOnnxBatchSize": 5, "rerankerEnabled": True})
            assert refused.status_code == 422
            out_of_range = c.post(
                "/config", json={"embedderOnnxBatchSize": 99, "rerankerEnabled": True}
            )
            assert out_of_range.status_code == 422
            state = c.get("/config").json()
        assert state["embedderOnnxBatchSize"] == 3
        assert state["rerankerOverride"] is None
        assert runtime_overrides.onnx_batch_size_override() == 3
        assert runtime_overrides.reranker_override() is None

    def test_release_does_nothing_while_the_provider_is_not_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_provider(monkeypatch, "fake")
        assert models.get_reranker() is not None
        models.release_reranker()
        assert models.is_reranker_loaded()


class TestFailOpenLoad:
    def test_a_failed_load_is_a_200_and_the_cooldown_blocks_a_quick_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_provider(monkeypatch, None)
        attempts = [0]

        class _FlakyReranker:
            def __init__(self) -> None:
                attempts[0] += 1
                if attempts[0] == 1:
                    raise RuntimeError("download blip")
                self._model_name = "recovered"

            def rerank(self, query: str, documents: list[str]) -> list[float]:
                return [1.0 for _ in documents]

        monkeypatch.setattr(models, "FastEmbedReranker", _FlakyReranker)
        with _client() as c:
            failed = c.post("/config", json={"rerankerEnabled": True})
            assert failed.status_code == 200
            assert failed.json()["rerankerEnabled"] is True
            assert failed.json()["rerankerLoaded"] is False
            assert "download blip" in (models.reranker_load_error() or "")
            assert c.post("/rerank", json={"query": "q", "documents": ["d"]}).status_code == 503

            again = c.post("/config", json={"rerankerEnabled": True})
            assert again.json()["rerankerLoaded"] is False
            assert attempts[0] == 1

            monkeypatch.setattr(models, "_reranker_retry_after", 0.0)
            recovered = c.post("/config", json={"rerankerEnabled": True})
            assert recovered.json()["rerankerLoaded"] is True
            assert attempts[0] == 2
            assert c.get("/healthz").json()["rerankerModel"] == "recovered"

    def test_disable_clears_the_error_and_the_cooldown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_provider(monkeypatch, None)

        def _broken() -> None:
            raise RuntimeError("download blip")

        monkeypatch.setattr(models, "FastEmbedReranker", _broken)
        with _client() as c:
            c.post("/config", json={"rerankerEnabled": True})
            assert models.reranker_load_error() is not None
            c.post("/config", json={"rerankerEnabled": False})
        assert models.reranker_load_error() is None
        assert models._reranker_retry_after == 0.0


class TestDeleteConfig:
    def test_delete_clears_both_overrides_and_follows_the_env_provider(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            posted = c.post(
                "/config", json={"embedderOnnxBatchSize": 2, "rerankerEnabled": True}
            ).json()
            assert (posted["source"], posted["rerankerLoaded"]) == ("override", True)

            cleared = c.delete("/config").json()
            assert cleared["source"] == "env"
            assert cleared["rerankerOverride"] is None
            assert cleared["rerankerEnabled"] is False
            assert cleared["rerankerLoaded"] is False
            assert models._reranker is None
        assert counting_reranker.constructed == 1

    def test_delete_reloads_a_reranker_that_an_override_disabled(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, "onnx")
        with _client() as c:
            assert not c.post("/config", json={"rerankerEnabled": False}).json()["rerankerLoaded"]
            cleared = c.delete("/config").json()
            assert (cleared["rerankerEnabled"], cleared["rerankerLoaded"]) == (True, True)
        assert counting_reranker.constructed == 2


class TestNullClear:
    def test_null_clears_an_enabling_override_and_releases_the_model_for_a_none_env(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            assert c.post("/config", json={"rerankerEnabled": True}).json()["rerankerLoaded"]

            cleared = c.post("/config", json={"rerankerEnabled": None})
            assert cleared.status_code == 200
            body = cleared.json()
            assert body["rerankerOverride"] is None
            assert body["rerankerEnabled"] is False
            assert body["rerankerLoaded"] is False
            assert models._reranker is None
            assert c.get("/healthz").json()["reranker"] is False
        assert counting_reranker.constructed == 1

    def test_null_clears_a_disabling_override_and_loads_the_model_for_a_real_env(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, "onnx")
        with _client() as c:
            assert not c.post("/config", json={"rerankerEnabled": False}).json()["rerankerLoaded"]

            body = c.post("/config", json={"rerankerEnabled": None}).json()
            assert body["rerankerOverride"] is None
            assert body["rerankerEnabled"] is True
            assert body["rerankerLoaded"] is True
            assert isinstance(models._reranker, counting_reranker)
            assert c.post("/rerank", json={"query": "q", "documents": ["d"]}).json() == {
                "scores": [1.0]
            }
        assert counting_reranker.constructed == 2

    def test_null_keeps_the_batch_size_override(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            c.post("/config", json={"embedderOnnxBatchSize": 3, "rerankerEnabled": True})

            body = c.post("/config", json={"rerankerEnabled": None}).json()
            assert body["rerankerOverride"] is None
            assert (body["embedderOnnxBatchSize"], body["source"]) == (3, "override")
        assert runtime_overrides.onnx_batch_size_override() == 3

    def test_null_with_no_override_is_a_200_no_op(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, "onnx")
        with _client() as c:
            before = c.get("/config").json()
            after = c.post("/config", json={"rerankerEnabled": None})
            assert after.status_code == 200
            assert after.json() == before
        assert counting_reranker.constructed == 1

    def test_null_plus_a_batch_size_applies_both(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            c.post("/config", json={"rerankerEnabled": True})

            body = c.post("/config", json={"rerankerEnabled": None, "embedderOnnxBatchSize": 4})
            assert body.status_code == 200
            assert body.json()["rerankerOverride"] is None
            assert body.json()["rerankerLoaded"] is False
            assert (body.json()["embedderOnnxBatchSize"], body.json()["source"]) == (
                4,
                "override",
            )

    def test_a_null_batch_size_beside_a_null_reranker_clears_only_the_reranker(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            c.post("/config", json={"rerankerEnabled": True, "embedderOnnxBatchSize": 2})

            body = c.post("/config", json={"rerankerEnabled": None, "embedderOnnxBatchSize": None})
            assert body.status_code == 200
            assert body.json()["rerankerOverride"] is None
            assert body.json()["embedderOnnxBatchSize"] == 2

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"embedderOnnxBatchSize": None},
            {"rerankerEnabled": "yes"},
            {"rerankerEnabled": 1},
            {"rerankerEnabled": "true"},
            {"rerankerEnabled": 0},
        ],
    )
    def test_a_body_without_a_valid_field_is_a_422_and_keeps_both_overrides(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type, body: dict
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            c.post("/config", json={"rerankerEnabled": True, "embedderOnnxBatchSize": 3})

            assert c.post("/config", json=body).status_code == 422
            state = c.get("/config").json()
        assert (state["rerankerOverride"], state["rerankerLoaded"]) == (True, True)
        assert state["embedderOnnxBatchSize"] == 3

    def test_a_422_on_a_null_plus_a_bad_batch_size_changes_neither_override(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            c.post("/config", json={"rerankerEnabled": True, "embedderOnnxBatchSize": 3})

            bad = c.post("/config", json={"rerankerEnabled": None, "embedderOnnxBatchSize": 99})
            assert bad.status_code == 422
            state = c.get("/config").json()
        assert (state["rerankerOverride"], state["rerankerLoaded"]) == (True, True)
        assert runtime_overrides.reranker_override() is True
        assert runtime_overrides.onnx_batch_size_override() == 3

    def test_a_refused_env_model_is_a_422_and_the_override_is_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_provider(monkeypatch, "onnx")
        monkeypatch.setenv("MEMORY_RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
        get_settings.cache_clear()
        runtime_overrides.set_reranker_override(False)
        with _client() as c:
            refused = c.post("/config", json={"rerankerEnabled": None, "embedderOnnxBatchSize": 5})
            assert refused.status_code == 422
            assert "MEMORY_RERANKER_MODEL" in refused.json()["detail"]
        assert runtime_overrides.reranker_override() is False
        assert runtime_overrides.onnx_batch_size_override() is None


class TestReadOnlyRoutesNeverLoad:
    def test_healthz_config_metrics_and_model_name_make_no_loader_call(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, "onnx")
        loader_calls: list[int] = []
        real_get = models.get_reranker
        monkeypatch.setattr(models, "get_reranker", lambda: loader_calls.append(1) or real_get())
        # No `with`: the lifespan does not run, so nothing has loaded the model yet.
        client = _client()
        health = client.get("/healthz").json()
        assert health["reranker"] is False
        assert health["rerankerEnabled"] is True
        assert health["rerankerModel"] is None
        config = client.get("/config").json()
        assert (config["rerankerEnabled"], config["rerankerLoaded"]) == (True, False)
        assert 'role="reranker"} 0' in client.get("/metrics").text
        assert models.loaded_reranker_model() is None
        assert loader_calls == []
        assert counting_reranker.constructed == 0


class TestStartup:
    def test_startup_loads_nothing_while_the_effective_provider_is_none(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, None)
        with _client() as c:
            assert c.get("/config").json()["rerankerLoaded"] is False
        assert counting_reranker.constructed == 0

    def test_startup_loads_nothing_when_an_override_disables_a_real_env_provider(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, "onnx")
        runtime_overrides.set_reranker_override(False)
        with _client() as c:
            assert c.get("/config").json()["rerankerLoaded"] is False
        assert counting_reranker.constructed == 0

    def test_startup_loads_the_model_for_a_real_env_provider(
        self, monkeypatch: pytest.MonkeyPatch, counting_reranker: type
    ) -> None:
        _use_provider(monkeypatch, "onnx")
        with _client() as c:
            assert c.get("/config").json()["rerankerLoaded"] is True
        assert counting_reranker.constructed == 1


class TestConcurrentSwitching:
    def test_racing_enables_and_disables_end_with_the_loaded_state_matching_the_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_provider(monkeypatch, None)

        class _SlowReranker:
            def __init__(self) -> None:
                time.sleep(0.002)
                self._model_name = "slow"

            def rerank(self, query: str, documents: list[str]) -> list[float]:
                return [1.0 for _ in documents]

        monkeypatch.setattr(models, "FastEmbedReranker", _SlowReranker)

        def _flip(enabled: bool | None) -> None:
            for _ in range(25):
                models.apply_reranker_override(enabled)

        switches = (True, False, None, True, False, None, True, False)
        threads = [threading.Thread(target=_flip, args=(enabled,)) for enabled in switches]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert models.is_reranker_loaded() is runtime_overrides.reranker_enabled()
        assert (models._reranker is not None) is models._reranker_loaded
