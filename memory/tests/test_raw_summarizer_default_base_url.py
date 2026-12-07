"""A raw summarizer row with no base URL builds with the provider default URL."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from memtrunk_memory.ingestion.summarizer import ApiSummarizer, build_summarizer_from_config
from memtrunk_memory.ingestion.summarizer_resolution import (
    _summarizer_for_cfg,
    resolve_summarizer_key_source,
)
from memtrunk_memory.shared.platform.net_guard import validate_base_url

DEFAULT_ENDPOINT = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}
NO_URL_FORMS = {"none": {"baseUrl": None}, "missing": {}, "empty": {"baseUrl": ""}}
PROVIDERS = list(DEFAULT_ENDPOINT)


def _raw(provider: str = "anthropic", **fields: Any) -> dict[str, Any]:
    return {"keySource": "raw", "provider": provider, "apiKey": "k", "model": "m"} | fields


def _base_of(summarizer: object) -> str:
    assert isinstance(summarizer, ApiSummarizer)
    return summarizer._endpoint()[0]


@pytest.mark.parametrize("form", NO_URL_FORMS)
@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_raw_row_with_no_base_url_builds_with_the_provider_default(provider, form):
    built = build_summarizer_from_config(_raw(provider, **NO_URL_FORMS[form]))
    assert _base_of(built) == DEFAULT_ENDPOINT[provider]


@pytest.mark.parametrize("missing", ["apiKey", "model"])
def test_a_raw_row_without_a_key_or_model_still_builds_nothing(missing):
    assert build_summarizer_from_config(_raw() | {missing: ""}) is None
    assert build_summarizer_from_config({k: v for k, v in _raw().items() if k != missing}) is None


def test_a_raw_row_with_an_unsupported_provider_still_builds_nothing():
    assert build_summarizer_from_config(_raw("mistral")) is None


@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_explicit_base_url_is_kept(provider):
    built = build_summarizer_from_config(_raw(provider, baseUrl="https://proxy.example.test/api/"))
    assert _base_of(built) == (
        "https://proxy.example.test/api/openai"
        if provider == "gemini"
        else "https://proxy.example.test/api"
    )


async def test_the_candidate_builder_accepts_a_raw_row_with_no_base_url():
    built, issue = await _summarizer_for_cfg(MagicMock(), "user-1", _raw())
    assert issue is None
    assert _base_of(built) == DEFAULT_ENDPOINT["anthropic"]


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_the_test_probe_and_the_built_summarizer_resolve_the_same_base_url(provider):
    cfg = _raw(provider)
    resolved = await resolve_summarizer_key_source(MagicMock(), "user-1", cfg)
    assert resolved is not None
    assert resolved[1] == _base_of(build_summarizer_from_config(cfg)) == DEFAULT_ENDPOINT[provider]


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_the_default_base_url_stays_behind_the_ssrf_guard(provider):
    built = build_summarizer_from_config(_raw(provider))
    assert isinstance(built, ApiSummarizer)
    assert built._guard_base_url is True
    assert await validate_base_url(_base_of(built), auth_enabled=False) is None
