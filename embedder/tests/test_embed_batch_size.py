"""Tests for the internal ONNX sub-batch lever (`embedder_onnx_batch_size`)
that bounds the peak transient embed tensor to
`internal_batch x seq` regardless of the /embed request size.

Three independent layers:
  - a structural unit test that `FastEmbedEmbedder.embed_documents` threads the
    CONFIGURED batch size into the underlying model's `.embed` — offline, never
    imports fastembed (constructs the instance via `__new__` with a spy model).
  - HTTP-level tests of `/config`, the lever's control plane: a posted value must
    reach the very next `/embed` with no restart, a DELETE must take the process back
    to the env-derived default, and the `[1, 8]` ceiling must hold against
    every input path — the env var, the endpoint, and the setter itself — because the
    gateway pushing values here is a separate app whose config discipline
    this service cannot assume.
  - a real-model subprocess characterization of what `batch_size` does to the
    OUTPUT. The output is deterministic
    per batch size (a fixed deployment always yields the same vector for a text)
    but is NOT batch-size-invariant — this int8 MiniLM's mean pooling is
    pad-sensitive, so a text's vector shifts by up to ~0.019 max-abs (cosine
    still >= 0.99) depending on the sub-batch's longest member. Subprocessed so
    the real fastembed import never lands in this process's `sys.modules`
    (guards `test_suite_never_imports_the_real_fastembed_dependency`), and
    skips (with a stated reason) rather than downloading when the model isn't
    already cached.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from embedder_service import models, runtime_overrides
from embedder_service.app import create_app
from embedder_service.config import ONNX_BATCH_SIZE_MAX, ONNX_BATCH_SIZE_MIN, Settings, get_settings
from embedder_service.models import FastEmbedEmbedder


class _Vec:
    """Stand-in for a fastembed output row — only `.tolist()` is exercised."""

    def tolist(self) -> list[float]:
        return [0.1, 0.2, 0.3]


class _SpyEmbedModel:
    """Records the args/kwargs `embed_documents` forwards to `TextEmbedding.embed`."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def embed(self, texts: list[str], **kwargs: object) -> list[_Vec]:
        self.calls.append({"texts": list(texts), "kwargs": kwargs})
        return [_Vec() for _ in texts]


class TestEmbedDocumentsThreadsBatchSize:
    def test_forwards_configured_onnx_batch_size_to_model_embed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`embed_documents` must pass `batch_size=<setting>` to the model's
        `.embed`. A distinctive env value (5, not the 8 default) proves the value
        is read from the setting at call time, not hardcoded.

        Non-vacuity: with the `batch_size=` kwarg removed from `embed_documents`,
        `calls[0]["kwargs"]` is `{}` and both batch-size assertions fail.
        """
        monkeypatch.setenv("EMBEDDER_ONNX_BATCH_SIZE", "5")
        get_settings.cache_clear()
        emb = FastEmbedEmbedder.__new__(FastEmbedEmbedder)  # skip __init__: no fastembed import
        spy = _SpyEmbedModel()
        emb._model = spy  # type: ignore[assignment]  # deliberate spy for the real TextEmbedding

        out = emb.embed_documents(["a", "b", "c"])

        assert len(spy.calls) == 1
        assert spy.calls[0]["kwargs"] == {"batch_size": 5}
        assert spy.calls[0]["kwargs"]["batch_size"] == get_settings().embedder_onnx_batch_size
        assert spy.calls[0]["texts"] == ["a", "b", "c"]
        assert out == [[0.1, 0.2, 0.3]] * 3  # the `.tolist()` conversion is preserved


class TestConfigEndpoint:
    """`/config` moves this lever live, with no env edit and no container recreate. A batch
    above the measured-safe size can drive the sidecar to high CPU and a host OOM kill. These
    tests pin the endpoint and pin that it can never widen the tensor past that size."""

    def _spied_client(self, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, _SpyEmbedModel]:
        """A real `FastEmbedEmbedder` (built via `__new__`, so fastembed is never
        imported) wrapping a spy model, installed as the module singleton — so `/embed`
        exercises the production `embed_documents` read site through the route and the
        worker pool, not the batch-size-blind `FakeEmbedder` the suite otherwise runs.
        """
        emb = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
        spy = _SpyEmbedModel()
        emb._model = spy  # type: ignore[assignment]  # deliberate spy for TextEmbedding
        monkeypatch.setattr(models, "_embedder", emb)
        monkeypatch.setattr(models, "_embedder_loaded", True)
        return TestClient(create_app()), spy

    def _forwarded_batch_sizes(self, spy: _SpyEmbedModel) -> list[object]:
        return [call["kwargs"]["batch_size"] for call in spy.calls]  # type: ignore[index]

    def test_posted_value_applies_to_the_next_embed_without_a_restart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, spy = self._spied_client(monkeypatch)
        with client as c:
            assert c.post("/embed", json={"texts": ["before"]}).status_code == 200
            r = c.post("/config", json={"embedderOnnxBatchSize": 4})
            assert r.status_code == 200
            assert r.json()["embedderOnnxBatchSize"] == 4
            assert r.json()["source"] == "override"
            assert c.post("/embed", json={"texts": ["after"]}).status_code == 200
        # Same process, same model instance, no restart between the two calls.
        assert self._forwarded_batch_sizes(spy) == [8, 4]

    def test_embed_uses_the_env_value_while_no_override_is_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Today's behavior is unchanged when nothing is posted: a distinctive env
        value (6, not the 8 default) still reaches `.embed`."""
        monkeypatch.setenv("EMBEDDER_ONNX_BATCH_SIZE", "6")
        get_settings.cache_clear()
        client, spy = self._spied_client(monkeypatch)
        with client as c:
            assert c.post("/embed", json={"texts": ["x"]}).status_code == 200
            body = c.get("/config").json()
        assert self._forwarded_batch_sizes(spy) == [6]
        assert body["embedderOnnxBatchSize"] == 6
        assert body["source"] == "env"

    @pytest.mark.parametrize("value", [ONNX_BATCH_SIZE_MAX + 1, 9, 12, 24, 64, 256, 0, -1])
    def test_out_of_range_value_is_rejected_and_leaves_the_effective_value_untouched(
        self, monkeypatch: pytest.MonkeyPatch, value: int
    ) -> None:
        """422 with a stated bound, and the installed override survives the rejection —
        a bad push must never silently widen (or reset) the tensor."""
        client, spy = self._spied_client(monkeypatch)
        with client as c:
            assert c.post("/config", json={"embedderOnnxBatchSize": 4}).status_code == 200
            r = c.post("/config", json={"embedderOnnxBatchSize": value})
            assert r.status_code == 422
            assert str(ONNX_BATCH_SIZE_MAX) in r.json()["detail"]
            assert c.get("/config").json()["embedderOnnxBatchSize"] == 4
            assert c.post("/embed", json={"texts": ["x"]}).status_code == 200
        assert self._forwarded_batch_sizes(spy) == [4]

    def test_the_ceiling_is_the_largest_reachable_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The boundary itself: MAX is accepted, MAX + 1 is not, so no request can push
        the internal batch above the only size measured under the memory budget."""
        client, spy = self._spied_client(monkeypatch)
        with client as c:
            ok = c.post("/config", json={"embedderOnnxBatchSize": ONNX_BATCH_SIZE_MAX})
            assert ok.status_code == 200
            assert ok.json()["embedderOnnxBatchSize"] == ONNX_BATCH_SIZE_MAX
            over = c.post("/config", json={"embedderOnnxBatchSize": ONNX_BATCH_SIZE_MAX + 1})
            assert over.status_code == 422
            assert c.post("/embed", json={"texts": ["x"]}).status_code == 200
        assert self._forwarded_batch_sizes(spy) == [ONNX_BATCH_SIZE_MAX]

    def test_non_integer_and_missing_values_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with self._spied_client(monkeypatch)[0] as c:
            assert c.post("/config", json={}).status_code == 422
            assert c.post("/config", json={"embedderOnnxBatchSize": "many"}).status_code == 422
            assert c.post("/config", json={"embedderOnnxBatchSize": 4.5}).status_code == 422
            assert c.get("/config").json()["source"] == "env"

    def test_get_reports_the_effective_value_its_source_and_the_bounds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with self._spied_client(monkeypatch)[0] as c:
            assert c.get("/config").json() == {
                "embedderOnnxBatchSize": get_settings().embedder_onnx_batch_size,
                "source": "env",
                "embedderOnnxBatchSizeMin": ONNX_BATCH_SIZE_MIN,
                "embedderOnnxBatchSizeMax": ONNX_BATCH_SIZE_MAX,
                "rerankerEnabled": True,
                "rerankerOverride": None,
                "rerankerLoaded": True,
            }
            assert c.post("/config", json={"embedderOnnxBatchSize": 2}).status_code == 200
            assert c.get("/config").json() == {
                "embedderOnnxBatchSize": 2,
                "source": "override",
                "embedderOnnxBatchSizeMin": ONNX_BATCH_SIZE_MIN,
                "embedderOnnxBatchSizeMax": ONNX_BATCH_SIZE_MAX,
                "rerankerEnabled": True,
                "rerankerOverride": None,
                "rerankerLoaded": True,
            }

    def test_delete_clears_the_override_and_the_next_embed_uses_the_env_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The way back to the deployed default. A caller cannot achieve this by posting
        the env value instead — it does not know this container's
        EMBEDDER_ONNX_BATCH_SIZE, and a wrong guess would silently replace it.
        """
        monkeypatch.setenv("EMBEDDER_ONNX_BATCH_SIZE", "6")
        get_settings.cache_clear()
        client, spy = self._spied_client(monkeypatch)
        with client as c:
            assert c.post("/config", json={"embedderOnnxBatchSize": 2}).status_code == 200
            assert c.post("/embed", json={"texts": ["overridden"]}).status_code == 200
            cleared = c.delete("/config")
            assert cleared.status_code == 200
            assert cleared.json() == {
                "embedderOnnxBatchSize": 6,
                "source": "env",
                "embedderOnnxBatchSizeMin": ONNX_BATCH_SIZE_MIN,
                "embedderOnnxBatchSizeMax": ONNX_BATCH_SIZE_MAX,
                "rerankerEnabled": True,
                "rerankerOverride": None,
                "rerankerLoaded": True,
            }
            assert c.post("/embed", json={"texts": ["cleared"]}).status_code == 200
        assert self._forwarded_batch_sizes(spy) == [2, 6]

    def test_delete_is_an_idempotent_200_when_nothing_is_overridden(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ "Already on the env value" is the requested state, so it is success, not a
        404 — and a second clear changes nothing."""
        with self._spied_client(monkeypatch)[0] as c:
            first = c.delete("/config")
            assert first.status_code == 200
            assert first.json()["source"] == "env"
            assert c.delete("/config").json() == first.json() == c.get("/config").json()

    def test_config_is_bearer_gated_like_stats_and_logs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MEMORY_EMBEDDER_AUTH_TOKEN", "s3cret")
        get_settings.cache_clear()
        headers = {"Authorization": "Bearer s3cret"}
        with TestClient(create_app()) as c:
            assert c.get("/config").status_code == 401
            assert c.post("/config", json={"embedderOnnxBatchSize": 2}).status_code == 401
            assert c.delete("/config").status_code == 401
            assert c.get("/config").json()["detail"] == c.get("/stats").json()["detail"]
            assert c.get("/config", headers=headers).status_code == 200
            posted = c.post("/config", json={"embedderOnnxBatchSize": 2}, headers=headers)
            assert posted.status_code == 200
            assert c.delete("/config", headers=headers).status_code == 200
            assert c.get("/config", headers=headers).json()["source"] == "env"

    def test_setter_enforces_the_ceiling_independent_of_any_route(self) -> None:
        """The bound lives in the setter, not in the request model or the caller: the
        one choke point every input path (env, endpoint, future caller) goes through."""
        runtime_overrides.set_onnx_batch_size(ONNX_BATCH_SIZE_MAX)
        with pytest.raises(ValueError, match=str(ONNX_BATCH_SIZE_MAX)):
            runtime_overrides.set_onnx_batch_size(ONNX_BATCH_SIZE_MAX + 1)
        with pytest.raises(ValueError):
            runtime_overrides.set_onnx_batch_size(ONNX_BATCH_SIZE_MIN - 1)
        assert runtime_overrides.onnx_batch_size() == ONNX_BATCH_SIZE_MAX

    def test_env_value_past_the_ceiling_fails_settings_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The env path is bounded too — the 24 that failed the memory gate can no
        longer be configured into a running container at all."""
        monkeypatch.setenv("EMBEDDER_ONNX_BATCH_SIZE", "24")
        with pytest.raises(ValidationError):
            Settings()
        monkeypatch.setenv("EMBEDDER_ONNX_BATCH_SIZE", str(ONNX_BATCH_SIZE_MAX))
        assert Settings().embedder_onnx_batch_size == ONNX_BATCH_SIZE_MAX


_INT8_MINILM = "Xenova/all-MiniLM-L6-v2-int8"


def _model_snapshot_dir() -> Path:
    """Where the int8 MiniLM's HF source snapshot lives under the CONFIGURED
    fastembed cache dir (`FASTEMBED_CACHE_PATH`)."""
    from embedder_service.models import _CUSTOM_EMBEDDING_MODELS

    spec = _CUSTOM_EMBEDDING_MODELS[_INT8_MINILM]
    return Path(Settings().fastembed_cache_path) / ("models--" + spec["hf"].replace("/", "--"))


_BATCH_SIZE_PROBE = textwrap.dedent(
    """\
    import json
    import numpy as np
    from embedder_service.models import FastEmbedEmbedder

    # index 0 is a >256-token doc (truncated to the 256 clamp); the rest vary from
    # a handful of tokens up to ~90, so batch=8's sub-batches pad to DIFFERENT
    # widths than the single batch=256 pass (later sub-batches carry no long doc).
    long_doc = "word " * 400
    corpus = [long_doc] + ["token " * ((i * 7) % 88 + 3) for i in range(23)]

    emb = FastEmbedEmbedder()
    v8a = np.array(list(emb._model.embed(corpus, batch_size=8)))
    v8b = np.array(list(emb._model.embed(corpus, batch_size=8)))    # same size, twice
    v256 = np.array(list(emb._model.embed(corpus, batch_size=256))) # current prod default
    norms_ok = np.allclose(np.linalg.norm(v8a, axis=1), 1.0, atol=1e-3) and np.allclose(
        np.linalg.norm(v256, axis=1), 1.0, atol=1e-3
    )
    print(json.dumps({
        "shape": list(v8a.shape),
        "det_same_batch_size": float(np.max(np.abs(v8a - v8b))),
        "cross_batch_max_abs": float(np.max(np.abs(v8a - v256))),
        "self_cos_min": float(np.min(np.sum(v8a * v256, axis=1))),
        "norms_unit": bool(norms_ok),
    }))
    """
)


@pytest.mark.skipif(
    not _model_snapshot_dir().is_dir(),
    reason=(
        f"no {_INT8_MINILM} snapshot at {_model_snapshot_dir()} — runs only when "
        "FASTEMBED_CACHE_PATH points at a cache dir that ALREADY holds the model; "
        "never downloads, so it is expected to skip on CI"
    ),
)
def test_embed_batch_size_is_deterministic_but_not_output_invariant() -> None:
    """The measured `batch_size` output contract, on the real model:

    - deterministic PER batch size (the same size twice is bit-identical), so a
      fixed deployment always yields the same vector for a given text;
    - 384-dim + unit-normalized under both sizes (orthogonal to
      the sub-batch size);
    - NOT batch-size-invariant across sizes: this int8 MiniLM's mean pooling is
      pad-sensitive, so batch=8 vs batch=256 (fastembed's own default) diverge by
      up to ~0.019 max-abs — small (cosine of the same text stays > 0.99) but
      real, and concentrated in short texts. This is why the lever is safe to
      ship (bounded, retrieval-preserving) yet it must NOT claim byte- or
      float-level batch invariance.

    Runs with MEMORY_ONNX_THREADS=1 so the determinism assertion is exact.
    """
    result = subprocess.run(
        [sys.executable, "-c", _BATCH_SIZE_PROBE],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ, "MEMORY_ONNX_THREADS": "1", "EMBEDDER_MAX_SEQ_LEN": "256"},
    )
    assert result.returncode == 0, f"stderr={result.stderr}\nstdout={result.stdout}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])

    assert payload["shape"] == [24, 384]  # dim unchanged, orthogonal to sub-batch size
    assert payload["norms_unit"]
    assert payload["det_same_batch_size"] <= 1e-9  # exact per-batch-size determinism
    # pad-sensitive: measurably NOT invariant across batch sizes (measured ~0.0191)
    assert 0.005 < payload["cross_batch_max_abs"] < 0.05
    # yet retrieval-safe: a text's vector stays cos > 0.99 to itself (measured 0.993)
    assert payload["self_cos_min"] > 0.99
