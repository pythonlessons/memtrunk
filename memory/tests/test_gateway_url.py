"""The instance gateway URL memory's summarizer calls reach: loopback by default, ``MEMORY_GATEWAY_URL``
when memory runs apart from the gateway, and still never an exemption from the raw-endpoint SSRF guard."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from memtrunk_memory.clients.llm_client import LLMClient, LLMEndpoint
from memtrunk_memory.ingestion.summarizer import (
    ApiSummarizer,
    SummarizerTransientError,
    build_summarizer_from_config,
    instance_gateway_url,
    reset_summarizer_for_testing,
)
from memtrunk_memory.ingestion.summarizer_resolution import resolve_summarizer_for_user
from memtrunk_memory.repositories import summarizer_config
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import MemorySettings
from tests.settings_support import reset_settings_caches

RELAY = "http://relay.internal.test:8090"
MODEL = "claude-haiku-4-5"


def _env(monkeypatch: pytest.MonkeyPatch, **values: str) -> None:
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    reset_settings_caches()
    reset_summarizer_for_testing()


@pytest.fixture(autouse=True)
def _fresh_instance_summarizer():
    reset_summarizer_for_testing()
    yield
    reset_summarizer_for_testing()


@pytest.fixture
def relay(monkeypatch):
    _env(monkeypatch, MEMORY_GATEWAY_URL=f"{RELAY}/")


def _llms(chain: list[Any]) -> list[ApiSummarizer]:
    return [c for c in chain if isinstance(c, ApiSummarizer)]


def test_unset_gateway_url_is_the_loopback_of_this_process(monkeypatch):
    monkeypatch.delenv("MEMORY_GATEWAY_URL", raising=False)
    _env(monkeypatch, PORT="8123")
    assert instance_gateway_url() == "http://127.0.0.1:8123"


def test_a_blank_gateway_url_is_unset(monkeypatch):
    _env(monkeypatch, MEMORY_GATEWAY_URL="  ", PORT="8123")
    assert instance_gateway_url() == "http://127.0.0.1:8123"


def test_a_configured_gateway_url_replaces_the_loopback_and_loses_its_trailing_slash(monkeypatch):
    _env(monkeypatch, MEMORY_GATEWAY_URL=f" {RELAY}// ", PORT="8123")
    assert instance_gateway_url() == RELAY


@pytest.mark.parametrize(
    "bad",
    [
        "ftp://relay.test",
        "relay.test:8090",
        "//relay.test",
        "http://",
        "https:///v1",
        "http://:8090",
        "http://u:p@h:8090",
        "http://u@h:8090",
        "http://h:abc",
        "http://h:99999",
        "http://h:0",
        "http://h:8090?x=1",
        "http://h:8090#f",
        "http://h /x",
        "http://h\t:8090",
    ],
)
def test_a_gateway_url_that_is_not_a_plain_http_base_is_refused(bad):
    with pytest.raises(ValidationError):
        MemorySettings(memory_gateway_url=bad)


def test_the_gateway_url_is_normalised_on_the_settings_object():
    assert MemorySettings(memory_gateway_url=f"  {RELAY}/ ").memory_gateway_url == RELAY
    assert MemorySettings(memory_gateway_url="").memory_gateway_url == ""
    mixed = MemorySettings(memory_gateway_url="HTTPS://Relay.test:8090/base/")
    assert mixed.memory_gateway_url == "HTTPS://Relay.test:8090/base"


def test_the_configured_gateway_is_the_trusted_one(relay):
    gateway = instance_gateway_url()
    assert LLMClient(
        LLMEndpoint("anthropic", RELAY, "k", MODEL), gateway_url=gateway
    ).trusted_gateway
    assert not LLMClient(
        LLMEndpoint("anthropic", "http://127.0.0.1:8081", "k", MODEL), gateway_url=gateway
    ).trusted_gateway


async def test_an_inbound_key_candidate_resolves_to_the_configured_gateway(db_engine, relay):
    cfg = {
        "keySource": "inbound-key",
        "provider": "anthropic",
        "model": MODEL,
        "maxTokens": 256,
        "apiKey": "INBOUND-KEY",
    }
    async with get_memory_sessionmaker()() as session, session.begin():
        await summarizer_config.upsert_chain(session, "u1", "digest", [cfg])
    (served,) = _llms(await resolve_summarizer_for_user(get_memory_sessionmaker(), "u1", "digest"))
    assert served._resolved_base() == RELAY
    assert served.is_gateway


async def test_the_env_seed_resolves_to_the_configured_gateway(db_engine, monkeypatch, relay):
    _env(monkeypatch, MEMORY_SUMMARIZER_API_KEY="SEED-KEY")
    (served,) = _llms(await resolve_summarizer_for_user(get_memory_sessionmaker(), "u1", "digest"))
    assert served._resolved_base() == RELAY
    assert served.is_gateway


def _anthropic_reply(request: httpx.Request, seen: list[httpx.Request]) -> httpx.Response:
    seen.append(request)
    return httpx.Response(
        200,
        json={
            "id": "msg-test",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "answer"}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


async def test_a_single_attempt_call_posts_to_the_gateway_without_a_double_slash(relay):
    seen: list[httpx.Request] = []
    summarizer = ApiSummarizer(base_url=None, api_key="k", model=MODEL)
    assert summarizer.is_gateway
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: _anthropic_reply(request, seen))
    ) as client:
        with patch(
            "memtrunk_memory.ingestion.summarizer.get_single_attempt_client", return_value=client
        ):
            assert (
                await summarizer.complete_single_attempt("system", "prompt", max_tokens=17)
                == "answer"
            )
    assert [str(request.url) for request in seen] == [f"{RELAY}/v1/messages"]


@pytest.mark.parametrize(
    "private", ["http://10.0.0.5:8090", "http://192.168.1.9", "http://169.254.169.254"]
)
async def test_a_raw_endpoint_is_still_refused_on_a_private_address_when_a_gateway_is_configured(
    monkeypatch, private
):
    _env(monkeypatch, MEMORY_GATEWAY_URL=private)
    raw = build_summarizer_from_config(
        {
            "keySource": "raw",
            "provider": "anthropic",
            "model": MODEL,
            "apiKey": "k",
            "baseUrl": private,
        }
    )
    assert isinstance(raw, ApiSummarizer)
    with patch(
        "memtrunk_memory.ingestion.summarizer.get_http_client",
        side_effect=AssertionError("no request"),
    ):
        with pytest.raises(SummarizerTransientError, match="baseUrl rejected"):
            await raw._complete("system", "prompt")
