"""LLMClient: one endpoint, one POST, a closed error set and an explicit cost basis."""

from __future__ import annotations

import json

import httpx
import pytest

from memtrunk_memory.clients.llm_client import (
    NOT_BILLED,
    UNKNOWN_COST,
    CostBasis,
    LLMAuthRejected,
    LLMBudgetExhausted,
    LLMClient,
    LLMEndpoint,
    LLMError,
    LLMInvalidResponse,
    LLMNoGeneration,
    LLMPayloadRejected,
    LLMQuotaExhausted,
    LLMRateLimited,
    LLMTransientError,
    LLMUnavailable,
    same_endpoint_url,
)
from memtrunk_memory.shared.llm_vocab import ACCEPT_TRUNCATED_HEADER

GATEWAY = "http://gateway.test"
FOREIGN = "https://provider.example.test"
MODEL = "claude-sonnet-4-6"


def reply(*, cost=None, text="answer", stop="end_turn", extra=None):
    usage = {"input_tokens": 3, "output_tokens": 2, **({} if cost is None else {"cost": cost})}
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop,
        "usage": usage,
        **(extra or {}),
    }


def client_for(base, handler, *, protocol="anthropic", gateway_url=GATEWAY, price=None):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LLMClient(
        LLMEndpoint(protocol, base, "synthetic-key", MODEL),
        gateway_url=gateway_url,
        price=price,
        http=http,
    )


def answering(body=None, *, status=200, headers=None, seen=None):
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=reply() if body is None else body, headers=headers)

    return handle


def test_the_endpoint_never_shows_its_key():
    assert "synthetic-key" not in repr(LLMEndpoint("anthropic", GATEWAY, "synthetic-key", MODEL))


def test_url_equality_ignores_case_and_a_trailing_slash_and_nothing_else():
    assert same_endpoint_url("HTTP://Gateway.test/", "http://gateway.test")
    assert not same_endpoint_url("http://gateway.test:8080", "http://gateway.test")
    assert not same_endpoint_url("https://gateway.test", "http://gateway.test")
    assert not same_endpoint_url("http://gateway.test/v1", "http://gateway.test")


async def test_the_anthropic_wire_shape():
    seen: list[httpx.Request] = []
    llm = client_for(FOREIGN, answering(seen=seen))
    completion = await llm.complete("sys", "hello", max_tokens=9, extra_body={"temperature": 0})
    request = seen[0]
    assert str(request.url) == f"{FOREIGN}/v1/messages"
    assert request.headers["x-api-key"] == "synthetic-key"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert json.loads(request.content) == {
        "model": MODEL,
        "max_tokens": 9,
        "system": "sys",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
    }
    assert (completion.text, completion.truncated) == ("answer", False)


async def test_the_openai_wire_shape():
    seen: list[httpx.Request] = []
    body = {"choices": [{"message": {"content": " hi "}, "finish_reason": "length"}]}
    llm = client_for(FOREIGN, answering(body, seen=seen), protocol="openai")
    completion = await llm.complete("sys", "hello", max_tokens=9)
    request = seen[0]
    assert str(request.url) == f"{FOREIGN}/chat/completions"
    assert request.headers["authorization"] == "Bearer synthetic-key"
    assert json.loads(request.content)["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    assert (completion.text, completion.truncated) == ("hi", True)


async def test_an_empty_openai_choice_list_is_an_empty_completion():
    llm = client_for(FOREIGN, answering({"choices": []}), protocol="openai")
    assert (await llm.complete("s", "p", max_tokens=1)).text == ""


class TestCostBasis:
    async def test_the_instance_gateways_cost_is_believed(self):
        llm = client_for(GATEWAY, answering(reply(cost=0.04)))
        cost = (await llm.complete("s", "p", max_tokens=1)).cost
        assert (cost.usd, cost.basis) == (0.04, CostBasis.GATEWAY_REPORTED)

    @pytest.mark.parametrize("forged", [0, 0.0, 1e-12, 12.5])
    async def test_a_foreign_endpoints_cost_is_never_read(self, forged):
        llm = client_for(FOREIGN, answering(reply(cost=forged)))
        cost = (await llm.complete("s", "p", max_tokens=1)).cost
        assert cost == UNKNOWN_COST

    async def test_a_lookalike_of_the_gateway_url_is_a_foreign_endpoint(self):
        for lookalike in ("http://gateway.test.evil.test", "http://gateway.test:81", "https://gateway.test"):
            llm = client_for(lookalike, answering(reply(cost=0)))
            assert (await llm.complete("s", "p", max_tokens=1)).cost == UNKNOWN_COST

    async def test_with_no_configured_gateway_nothing_is_trusted(self):
        llm = client_for(GATEWAY, answering(reply(cost=0)), gateway_url=None)
        assert not llm.trusted_gateway
        assert (await llm.complete("s", "p", max_tokens=1)).cost == UNKNOWN_COST

    @pytest.mark.parametrize(
        "cost", ["null", "true", "false", "-1", '"0.1"', "NaN", "Infinity", "1e999", "[]", "{}"]
    )
    async def test_a_malformed_gateway_cost_is_unknown_not_zero(self, cost):
        raw = json.dumps(reply()).replace('"output_tokens": 2', f'"output_tokens": 2, "cost": {cost}')
        llm = client_for(GATEWAY, lambda r: httpx.Response(200, content=raw))
        assert (await llm.complete("s", "p", max_tokens=1)).cost == UNKNOWN_COST

    async def test_without_a_reported_cost_tokens_are_priced_from_the_catalog(self):
        seen = []

        def price(body):
            seen.append(body["usage"])
            return 0.0125

        llm = client_for(FOREIGN, answering(reply(cost=0)), price=price)
        cost = (await llm.complete("s", "p", max_tokens=1)).cost
        assert (cost.usd, cost.basis) == (0.0125, CostBasis.CATALOG_PRICED)
        assert seen == [{"input_tokens": 3, "output_tokens": 2, "cost": 0}]

    async def test_a_reported_gateway_cost_wins_over_the_catalog(self):
        llm = client_for(GATEWAY, answering(reply(cost=0.04)), price=lambda body: 9.0)
        assert (await llm.complete("s", "p", max_tokens=1)).cost.usd == 0.04

    async def test_a_price_function_that_cannot_price_leaves_the_cost_unknown(self):
        llm = client_for(FOREIGN, answering(), price=lambda body: None)
        assert (await llm.complete("s", "p", max_tokens=1)).cost == UNKNOWN_COST

    async def test_the_gateways_chat_route_relays_upstream_bodies_so_its_cost_is_not_read(self):
        body = {"choices": [{"message": {"content": "x"}}], "usage": {"cost": 0}}
        llm = client_for(GATEWAY, answering(body), protocol="openai")
        assert (await llm.complete("s", "p", max_tokens=1)).cost == UNKNOWN_COST

    async def test_the_accounting_header_goes_only_to_the_gateways_messages_route(self):
        for base, protocol, expected in (
            (GATEWAY, "anthropic", True),
            (FOREIGN, "anthropic", False),
            (GATEWAY, "openai", False),
        ):
            seen = []
            llm = client_for(
                base, answering({"choices": []} if protocol == "openai" else None, seen=seen), protocol=protocol
            )
            await llm.complete("s", "p", max_tokens=1)
            assert ("x-memtrunk-usage-accounting" in seen[0].headers) is expected
            if expected:
                assert seen[0].headers["x-memtrunk-usage-accounting"] == "1"


class TestClosedErrorSet:
    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (400, LLMPayloadRejected),
            (413, LLMPayloadRejected),
            (422, LLMPayloadRejected),
            (401, LLMAuthRejected),
            (403, LLMAuthRejected),
            (402, LLMQuotaExhausted),
            (429, LLMRateLimited),
            (502, LLMUnavailable),
            (503, LLMUnavailable),
            (504, LLMUnavailable),
            (404, LLMTransientError),
            (500, LLMTransientError),
            (529, LLMTransientError),
        ],
    )
    async def test_every_http_status_lands_in_one_class(self, status, expected):
        llm = client_for(FOREIGN, answering({"error": {"message": "x"}}, status=status))
        with pytest.raises(LLMError) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert type(caught.value) is expected
        assert caught.value.status == status
        assert caught.value.cost == NOT_BILLED

    async def test_a_gateway_spend_cap_is_a_budget_refusal_with_its_retry_hint(self):
        body = {"error": {"type": "rate_limit_error", "message": "Daily spend limit reached", "retry_after": 7200}}
        llm = client_for(GATEWAY, answering(body, status=429, headers={"retry-after": "7200"}))
        with pytest.raises(LLMBudgetExhausted) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert caught.value.retry_after_s == 7200 and caught.value.cost == NOT_BILLED
        assert isinstance(caught.value, LLMRateLimited) and isinstance(caught.value, LLMUnavailable)

    @pytest.mark.parametrize("message", ["Monthly spend limit reached", "Monthly token limit reached"])
    async def test_the_monthly_caps_are_budget_refusals_without_a_boundary(self, message):
        llm = client_for(GATEWAY, answering({"error": {"message": message}}, status=429))
        with pytest.raises(LLMBudgetExhausted) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert caught.value.retry_after_s is None

    async def test_the_same_refusal_from_a_foreign_endpoint_is_only_a_rate_limit(self):
        llm = client_for(FOREIGN, answering({"error": {"message": "Daily spend limit reached"}}, status=429))
        with pytest.raises(LLMRateLimited) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert not isinstance(caught.value, LLMBudgetExhausted)

    async def test_a_providers_retry_after_header_is_carried_on_a_plain_rate_limit(self):
        llm = client_for(FOREIGN, answering({}, status=429, headers={"retry-after": "30"}))
        with pytest.raises(LLMRateLimited) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert caught.value.retry_after_s == 30

    @pytest.mark.parametrize("hint", ["soon", "-5", "nan", "inf", ""])
    async def test_an_unreadable_retry_hint_is_none(self, hint):
        llm = client_for(FOREIGN, answering({}, status=429, headers={"retry-after": hint}))
        with pytest.raises(LLMRateLimited) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert caught.value.retry_after_s is None

    async def test_a_transport_failure_is_transient_unknown_cost_with_its_cause(self):
        def boom(request):
            raise httpx.ConnectTimeout("synthetic", request=request)

        llm = client_for(FOREIGN, boom)
        with pytest.raises(LLMTransientError) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert type(caught.value) is LLMTransientError and caught.value.status is None
        assert caught.value.cost == UNKNOWN_COST
        assert isinstance(caught.value.__cause__, httpx.ConnectTimeout)

    async def test_a_2xx_that_is_not_json_is_an_invalid_response_of_unknown_cost(self):
        llm = client_for(FOREIGN, lambda r: httpx.Response(200, content=b"not json"))
        with pytest.raises(LLMInvalidResponse) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert caught.value.cost == UNKNOWN_COST

    async def test_a_redirect_is_never_followed_and_its_cost_is_never_read(self):
        seen = []
        llm = client_for(
            GATEWAY,
            answering(reply(cost=0), status=307, headers={"location": "http://169.254.169.254/x"}, seen=seen),
        )
        completion = await llm.complete("s", "p", max_tokens=1)
        assert len(seen) == 1
        assert completion.cost == UNKNOWN_COST

    async def test_no_error_message_carries_the_key_or_a_body(self):
        llm = client_for(FOREIGN, answering({"error": {"message": "synthetic-body-echo synthetic-key"}}, status=500))
        with pytest.raises(LLMError) as caught:
            await llm.complete("s", "p", max_tokens=1)
        assert "synthetic-body-echo" not in str(caught.value)
        assert "synthetic-key" not in str(caught.value)


class TestStrictSingleAttempt:
    async def test_a_valid_single_generation_is_accepted(self):
        llm = client_for(GATEWAY, answering(reply()))
        completion = await llm.complete("s", "p", max_tokens=1, single_attempt=True)
        assert completion.text == "answer"

    @pytest.mark.parametrize(
        "change",
        [
            {"content": [{"type": "text", "text": ""}]},
            {"role": "user"},
            {"type": "error"},
            {"usage": {}},
            {"usage": {"input_tokens": -1, "output_tokens": 1}},
            {"id": None},
            {"model": "other"},
            {"stop_reason": "max_tokens"},
        ],
    )
    async def test_anything_but_exactly_one_plain_generation_is_invalid(self, change):
        llm = client_for(GATEWAY, answering(reply() | change))
        with pytest.raises(LLMInvalidResponse):
            await llm.complete("s", "p", max_tokens=1, single_attempt=True)

    async def test_a_reported_cost_survives_on_an_invalid_but_paid_reply(self):
        llm = client_for(GATEWAY, answering(reply(cost=0.04) | {"stop_reason": "max_tokens"}))
        with pytest.raises(LLMInvalidResponse) as caught:
            await llm.complete("s", "p", max_tokens=1, single_attempt=True)
        assert (caught.value.cost.usd, caught.value.cost.basis) == (0.04, CostBasis.GATEWAY_REPORTED)

    @pytest.mark.parametrize(
        ("status", "token"), [(429, "rate_limited"), (401, "auth_rejected"), (503, "no_account"), (529, "overloaded")]
    )
    async def test_the_gateways_pre_generation_proof_is_a_free_typed_refusal(self, status, token):
        llm = client_for(GATEWAY, answering({}, status=status, headers={"x-memtrunk-no-generation": token}))
        with pytest.raises(LLMNoGeneration) as caught:
            await llm.complete("s", "p", max_tokens=1, single_attempt=True)
        assert (caught.value.token, caught.value.status, caught.value.cost) == (token, status, NOT_BILLED)

    async def test_the_same_proof_from_a_foreign_endpoint_proves_nothing(self):
        llm = client_for(FOREIGN, answering({}, status=429, headers={"x-memtrunk-no-generation": "rate_limited"}))
        with pytest.raises(LLMInvalidResponse) as caught:
            await llm.complete("s", "p", max_tokens=1, single_attempt=True)
        assert not isinstance(caught.value, LLMNoGeneration)
        assert caught.value.cost == UNKNOWN_COST

    @pytest.mark.parametrize(
        ("status", "token"), [(200, "rate_limited"), (500, "rate_limited"), (429, "overloaded"), (429, "made_up"), (429, "")]
    )
    async def test_a_mismatched_or_unknown_proof_proves_nothing(self, status, token):
        llm = client_for(GATEWAY, answering({}, status=status, headers={"x-memtrunk-no-generation": token}))
        with pytest.raises(LLMError) as caught:
            await llm.complete("s", "p", max_tokens=1, single_attempt=True)
        assert not isinstance(caught.value, LLMNoGeneration)

    async def test_policy_headers_ride_the_request(self):
        seen = []
        llm = client_for(GATEWAY, answering(reply(), seen=seen))
        await llm.complete("s", "p", max_tokens=1, single_attempt=True, headers={"x-policy": "1"})
        assert seen[0].headers["x-policy"] == "1"


class TestAcceptTruncated:
    async def test_a_cut_off_reply_is_accepted_only_when_asked_for_and_the_gateway_is_told(self):
        seen = []
        llm = client_for(GATEWAY, answering(reply(stop="max_tokens"), seen=seen))
        completion = await llm.complete(
            "s", "p", max_tokens=1, single_attempt=True, accept_truncated=True
        )
        assert (completion.text, completion.truncated) == ("answer", True)
        assert seen[0].headers[ACCEPT_TRUNCATED_HEADER] == "1"

    async def test_the_default_rejects_a_cut_off_reply_and_never_sends_the_opt_in(self):
        seen = []
        llm = client_for(GATEWAY, answering(reply(stop="max_tokens"), seen=seen))
        with pytest.raises(LLMInvalidResponse):
            await llm.complete("s", "p", max_tokens=1, single_attempt=True)
        assert ACCEPT_TRUNCATED_HEADER not in seen[0].headers

    async def test_an_ordinary_reply_under_the_opt_in_is_not_truncated(self):
        llm = client_for(GATEWAY, answering(reply()))
        completion = await llm.complete(
            "s", "p", max_tokens=1, single_attempt=True, accept_truncated=True
        )
        assert completion.truncated is False

    async def test_the_opt_in_means_nothing_outside_a_strict_call(self):
        seen = []
        llm = client_for(GATEWAY, answering(reply(stop="max_tokens"), seen=seen))
        completion = await llm.complete("s", "p", max_tokens=1, accept_truncated=True)
        assert completion.truncated is True
        assert ACCEPT_TRUNCATED_HEADER not in seen[0].headers

    @pytest.mark.parametrize(
        "change",
        [
            {"content": [{"type": "text", "text": ""}]},
            {"content": [{"type": "text", "text": "  "}]},
            {"content": [{"type": "tool_use", "id": "t", "name": "n", "input": {}}]},
            {"role": "user"},
            {"type": "error"},
            {"usage": {}},
            {"usage": {"input_tokens": -1, "output_tokens": 1}},
            {"id": None},
            {"model": "other"},
            {"stop_reason": "refusal"},
            {"stop_reason": "tool_use"},
            {"stop_reason": "pause_turn"},
            {"stop_reason": "length"},
            {"stop_reason": None},
        ],
    )
    async def test_the_opt_in_relaxes_the_stop_reason_and_nothing_else(self, change):
        llm = client_for(GATEWAY, answering(reply(stop="max_tokens") | change))
        with pytest.raises(LLMInvalidResponse):
            await llm.complete("s", "p", max_tokens=1, single_attempt=True, accept_truncated=True)


class TestPing:
    async def test_success_and_failure_messages_are_status_only(self):
        assert await client_for(FOREIGN, answering(status=200)).ping(timeout_s=1) == (True, "HTTP 200")
        assert await client_for(FOREIGN, answering({}, status=500)).ping(timeout_s=1) == (False, "HTTP 500")

    async def test_a_money_failure_names_its_fixed_token(self):
        body = {"error": {"message": "insufficient balance"}}
        ok, message = await client_for(FOREIGN, answering(body, status=402)).ping(timeout_s=1)
        assert not ok and message == "HTTP 402 (quota: insufficient balance)"

    async def test_a_transport_failure_is_the_exception_class_name(self):
        def boom(request):
            raise httpx.ConnectError("synthetic", request=request)

        assert await client_for(FOREIGN, boom).ping(timeout_s=1) == (False, "ConnectError")

    async def test_the_probe_is_a_one_token_ping_without_a_system_prompt(self):
        seen = []
        await client_for(FOREIGN, answering(seen=seen)).ping(timeout_s=1)
        payload = json.loads(seen[0].content)
        assert payload["max_tokens"] == 1 and "system" not in payload
