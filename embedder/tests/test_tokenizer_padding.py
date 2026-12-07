"""Regression tests for the tokenizer fixed-length-padding defect that crashed
`FastEmbedEmbedder.embed_documents` on any batch mixing >128-token and
<=128-token texts (the custom-registered Xenova/all-MiniLM-L6-v2-int8 ships
`tokenizer.json` with `padding: {"strategy": {"Fixed": 128}}`, which survives
fastembed's `load_tokenizer` unchanged).

Two independent tests:
  - a fake-tokenizer-double unit test of `_normalize_tokenizer_padding` itself
    (guard + fail-open try/except) — always runs, never imports fastembed.
  - a real-model integration test proving the actual production batch now
    embeds. It shells out to a subprocess so importing the real fastembed
    package here can never poison `test_suite_never_imports_the_real_
    fastembed_dependency` in test_models.py, and skips (with a stated reason)
    rather than hitting the network when the model isn't already cached.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from embedder_service import models
from embedder_service.config import Settings


class _FakeTokenizer:
    """Minimal double for the `tokenizers.Tokenizer` surface `_normalize_
    tokenizer_padding` touches: mutable `.padding` / `.truncation` dicts +
    `.enable_padding` / `.enable_truncation`."""

    def __init__(self, padding: dict[str, object] | None) -> None:
        self.padding = padding
        self.truncation: dict[str, object] | None = None
        self.enable_padding_calls: list[dict[str, object]] = []
        self.enable_truncation_calls: list[dict[str, object]] = []

    def enable_padding(self, **kwargs: object) -> None:
        self.enable_padding_calls.append(kwargs)
        self.padding = {**(self.padding or {}), **kwargs, "length": None}

    def enable_truncation(self, **kwargs: object) -> None:
        self.enable_truncation_calls.append(kwargs)
        self.truncation = {**(self.truncation or {}), **kwargs}


def _fake_model(tokenizer: _FakeTokenizer) -> SimpleNamespace:
    return SimpleNamespace(model=SimpleNamespace(tokenizer=tokenizer))


class TestNormalizeTokenizerPadding:
    def test_rewrites_fixed_length_padding_to_batch_longest(self) -> None:
        """Only the length strategy changes: every other field the shipped config
        sets is carried through, since `enable_padding` resets what it isn't given."""
        tok = _FakeTokenizer(
            {
                "length": 128,
                "pad_id": 3,
                "pad_token": "<pad>",
                "direction": "left",
                "pad_type_id": 1,
            }
        )
        models._normalize_tokenizer_padding(_fake_model(tok))
        assert tok.enable_padding_calls == [
            {"pad_id": 3, "pad_token": "<pad>", "direction": "left", "pad_type_id": 1}
        ]
        assert (
            tok.padding is not None and tok.padding["length"] is None
        )  # reverse-direction invariant
        assert tok.enable_truncation_calls == [{"max_length": Settings().embedder_max_seq_len}]

    def test_falls_back_to_defaults_when_config_omits_padding_fields(self) -> None:
        tok = _FakeTokenizer({"length": 64})
        models._normalize_tokenizer_padding(_fake_model(tok))
        assert tok.enable_padding_calls == [
            {"pad_id": 0, "pad_token": "[PAD]", "direction": "right", "pad_type_id": 0}
        ]
        assert tok.enable_truncation_calls == [{"max_length": Settings().embedder_max_seq_len}]

    def test_leaves_batch_longest_padding_untouched_but_still_clamps_truncation(self) -> None:
        """A model already shipping BatchLongest padding keeps it — but the
        truncation clamp still fires (the clamp precedes the padding early-return
        so every model's sequence width is bounded, not just fixed-padding ones)."""
        tok = _FakeTokenizer({"length": None, "pad_id": 0, "pad_token": "[PAD]"})
        models._normalize_tokenizer_padding(_fake_model(tok))
        assert tok.enable_padding_calls == []
        assert tok.enable_truncation_calls == [{"max_length": Settings().embedder_max_seq_len}]

    def test_leaves_no_padding_untouched_but_still_clamps_truncation(self) -> None:
        tok = _FakeTokenizer(None)
        models._normalize_tokenizer_padding(_fake_model(tok))
        assert tok.enable_padding_calls == []
        assert tok.enable_truncation_calls == [{"max_length": Settings().embedder_max_seq_len}]

    def test_fails_open_when_tokenizer_attribute_chain_is_missing(self) -> None:
        models.logger.clear()
        models._normalize_tokenizer_padding(object())  # no .model attribute at all
        assert any(e["level"] == "WARN" for e in models.logger.get_history())


_INT8_MINILM = "Xenova/all-MiniLM-L6-v2-int8"


def _model_snapshot_dir() -> Path:
    """Where the int8 MiniLM's HF source snapshot would live under the CONFIGURED
    fastembed cache dir (`FASTEMBED_CACHE_PATH`, default `embedder/.cache/fastembed`)."""
    spec = models._CUSTOM_EMBEDDING_MODELS[_INT8_MINILM]
    return Path(Settings().fastembed_cache_path) / ("models--" + spec["hf"].replace("/", "--"))


_REAL_MODEL_PROBE = textwrap.dedent(
    """\
    import json
    from embedder_service.models import FastEmbedEmbedder

    embedder = FastEmbedEmbedder()
    padding_after_construction = embedder._model.model.tokenizer.padding
    long_text = "word " * 400         # 402 tokens - past the shipped fixed(128) width
    short_text = "hello world " * 40  # 82 tokens
    vectors = embedder.embed_documents([long_text, short_text])
    print(json.dumps({
        "padding_length": padding_after_construction.get("length"),
        "dims": [len(v) for v in vectors],
        "norms": [sum(x * x for x in v) ** 0.5 for v in vectors],
    }))
    """
)


@pytest.mark.skipif(
    not _model_snapshot_dir().is_dir(),
    reason=(
        f"no {_INT8_MINILM} snapshot at {_model_snapshot_dir()} — this test runs only "
        "when FASTEMBED_CACHE_PATH points at a cache dir that ALREADY holds the model "
        "(e.g. FASTEMBED_CACHE_PATH=embedder/.cache/fastembed locally). It "
        "never downloads: CI installs fastembed and onnxruntime from "
        "requirements-dev.lock but holds no model snapshot, so it is expected to "
        "skip there"
    ),
)
def test_embed_documents_mixed_token_length_batch_against_real_model() -> None:
    """The exact production failure: one >128-token text and one <=128-token
    text in a single `embed_documents` call used to raise "setting an array
    element with a sequence" before the padding fix."""
    result = subprocess.run(
        [sys.executable, "-c", _REAL_MODEL_PROBE],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"stderr={result.stderr}\nstdout={result.stdout}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["padding_length"] is None  # reverse-direction invariant
    assert payload["dims"] == [384, 384]
    assert all(abs(norm - 1.0) < 1e-3 for norm in payload["norms"])


_TRUNCATION_PROBE = textwrap.dedent(
    """\
    import json
    from embedder_service.config import get_settings
    from embedder_service.models import FastEmbedEmbedder

    embedder = FastEmbedEmbedder()
    truncation = embedder._model.model.tokenizer.truncation
    long_text = "word " * 400         # ~402 tokens - past every clamp under test
    short_text = "hello world " * 20  # ~42 tokens - under every clamp under test
    vectors = embedder.embed_documents([long_text, short_text])
    print(json.dumps({
        "configured_max_seq_len": get_settings().embedder_max_seq_len,
        "truncation_max_length": (truncation or {}).get("max_length"),
        "dims": [len(v) for v in vectors],
        "norms": [sum(x * x for x in v) ** 0.5 for v in vectors],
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
@pytest.mark.parametrize("max_seq_len_override", [None, 200])
def test_embedder_tokenizer_truncation_clamped_to_configured_max_seq_len(
    max_seq_len_override: int | None,
) -> None:
    """The constructed embedder's tokenizer truncation is clamped to
    `embedder_max_seq_len` — the default 256, or the EMBEDDER_MAX_SEQ_LEN
    override — NOT fastembed's 512 loader default. The override case proves the
    clamp is wired to the setting, not a hardcoded constant.

    Non-vacuity: pre-change the embedder inherited fastembed's truncation of
    512, so `truncation_max_length` would be 512 and both the `== expected` and
    `!= 512` assertions would fail. The mixed >N/<N batch also guards against a
    ragged-array regression and confirms the 384-d output is unchanged, because the
    input sequence width is orthogonal to the embedding dim.
    """
    env = {**os.environ}
    env.pop("EMBEDDER_MAX_SEQ_LEN", None)
    expected = 256
    if max_seq_len_override is not None:
        env["EMBEDDER_MAX_SEQ_LEN"] = str(max_seq_len_override)
        expected = max_seq_len_override
    result = subprocess.run(
        [sys.executable, "-c", _TRUNCATION_PROBE],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, f"stderr={result.stderr}\nstdout={result.stdout}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["configured_max_seq_len"] == expected
    assert payload["truncation_max_length"] == expected
    assert payload["truncation_max_length"] != 512  # NOT the fastembed loader default
    assert payload["dims"] == [384, 384]  # dim unchanged; orthogonal to seq width
    assert all(abs(norm - 1.0) < 1e-3 for norm in payload["norms"])
