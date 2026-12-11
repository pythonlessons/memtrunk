"""LLMClient: one configured LLM endpoint, one completion, a closed error set, a cost basis.

The endpoint is plain data (``protocol``, ``base_url``, ``api_key``, ``model``), so the same
client serves a provider key, any OpenAI- or Anthropic-compatible gateway, and the MemTrunk
gateway itself: inside MemTrunk the endpoint is the instance gateway URL plus the user's
memory-origin proxy key, which makes every call an ordinary proxy-key request (the gateway's own
spend gate, budgets, ledger and 429 apply, attributed to the key owner). Standalone, it is
whatever the operator configured. Nothing here knows about MemTrunk's host: memory/ may not
import it, and a standalone memory service has none.

COST BASIS. Every Anthropic-protocol call to the instance gateway sends
``x-memtrunk-usage-accounting: 1``, and a reply's ``usage.cost`` is believed ONLY when the
endpoint's base URL equals the configured gateway URL (the gateway itself drops a ``usage.cost`` it
merely relayed from an upstream, see the gateway's usage accounting). Any other endpoint can
put any number in that field, and a forged ``0`` would
dodge the digest spend cap, so a foreign ``usage.cost`` is never read. Cost then comes from the
caller's price function (provider-reported tokens at the local catalog rate) and otherwise is
UNKNOWN: ``Cost.usd is None``, which every spend cap must treat as "may have cost anything",
never as zero. The strict ``x-memtrunk-no-generation`` proof ("refused, cost nothing") is
believed under the same equality test.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Any, Literal

import httpx

from ..shared.llm_vocab import (
    ACCEPT_TRUNCATED_HEADER,
    LIVE_NO_GENERATION_TOKENS,
    no_generation_token,
    upstream_error_status,
)
from ..shared.platform.http import get_http_client, get_single_attempt_client

API_TIMEOUT_S = 60.0
USAGE_ACCOUNTING_HEADER = "x-memtrunk-usage-accounting"


class CostBasis(StrEnum):
    GATEWAY_REPORTED = "gateway_reported"
    CATALOG_PRICED = "catalog_priced"
    NOT_BILLED = "not_billed"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Cost:
    """What one attempt cost. ``usd is None`` means unknown, never zero."""

    usd: float | None
    basis: CostBasis


UNKNOWN_COST = Cost(None, CostBasis.UNKNOWN)
NOT_BILLED = Cost(0.0, CostBasis.NOT_BILLED)


@dataclass(frozen=True, slots=True)
class LLMEndpoint:
    protocol: Literal["anthropic", "openai"]
    base_url: str
    api_key: str = field(repr=False)
    model: str


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    truncated: bool
    cost: Cost
    body: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The parsed reply, for a caller that prices tokens itself; never a source of cost here."""


class LLMError(RuntimeError):
    """Base of the closed error set. ``status`` is the upstream HTTP status when there was one;
    ``cost`` is what the failed attempt is KNOWN to have cost (None: unknown)."""

    def __init__(self, message: str, *, status: int | None = None, cost: Cost | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.cost = cost


class LLMTransientError(LLMError):
    """A candidate-specific / retryable failure: not-found (404), request-timeout (408), any 5xx
    not classified as gateway-class (incl. 529 pool overload), or a transport/timeout error. A
    failover driver ADVANCES to the next endpoint."""


class LLMAuthRejected(LLMTransientError):
    """401 / 403: this endpoint's credential was refused."""


class LLMUnavailable(LLMTransientError):
    """A gateway-class status (429, 502, 503, 504): the request never reached a model that
    judged the payload; something in front of it answered instead, or it shed load. Nothing the
    payload did, so a caller defers instead of charging the item an attempt."""


class LLMRateLimited(LLMUnavailable):
    """429. ``retry_after_s`` is the server's own ``Retry-After`` hint, when it sent one."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        cost: Cost | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message, status=status, cost=cost)
        self.retry_after_s = retry_after_s


class LLMBudgetExhausted(LLMRateLimited):
    """The MemTrunk gateway's pre-flight spend or token cap on the endpoint's proxy key refused
    the call (429 "Daily spend limit reached" and its monthly siblings). It happens before any
    dispatch, so it cost nothing; ``retry_after_s`` is set for the daily cap, whose reset the
    gateway names, and None for the monthly and token caps, which carry no boundary hint."""


class LLMQuotaExhausted(LLMTransientError):
    """An upstream MONEY failure — exhausted prepaid credits, an org/project/workspace spend or
    usage cap, or a billing/payment problem — identified by a marker in the error BODY (see
    ``quota_marker``), because the status alone cannot name it: vendors spread these across 400
    (anthropic's org/workspace spend limit), 402 (anthropic billing, openrouter credits, deepseek
    balance) and 429 (openai quota/spend limits), and 400/429 each ALSO carry ordinary non-money
    meanings on the same status.

    Deliberately a SIBLING of LLMUnavailable rather than a subclass, and both halves of that are
    load-bearing:

    - It IS an LLMTransientError, so a failover driver ADVANCES — a dead balance on endpoint #1
      says nothing about endpoint #2's separate account.
    - It is NOT an LLMUnavailable, so it does not match a caller's free-defer branch. Once EVERY
      endpoint is exhausted the item takes the counted-failure path and becomes visible, instead
      of parking as "deferred" for the whole dead-letter budget. Free-defer exists for a
      condition that heals on its own; a dead balance is operator-actionable and does not."""


class LLMTruncated(LLMTransientError):
    """The response was cut off at the token budget (anthropic ``stop_reason == "max_tokens"`` /
    openai ``finish_reason == "length"``) and stayed truncated after the caller's retry."""


class LLMInvalidResponse(LLMTransientError):
    """A 2xx reply this client cannot read as a completion (not JSON, or a strict call whose
    reply is not the exact shape a single generation returns)."""


class LLMUpstreamStatus(LLMTransientError):
    """A strict single-attempt call failed with a clean upstream HTTP error the instance gateway
    reported (``upstream_status``, a member of ``llm_vocab.UPSTREAM_ERROR_STATUSES``). Cost stays
    unknown: the status does not prove the upstream billed nothing."""

    def __init__(self, message: str, *, status: int, upstream_status: int) -> None:
        super().__init__(message, status=status, cost=UNKNOWN_COST)
        self.upstream_status = upstream_status


class LLMNoGenerationTransient(LLMTransientError):
    """A call without the strict flag that the instance gateway proved never generated
    (``token`` is one of ``llm_vocab.LIVE_NO_GENERATION_TOKENS``, ``status`` the HTTP status that
    carried it). It stays a transient error, so a failover driver advances, and it cost nothing."""

    def __init__(self, message: str, *, token: str, status: int) -> None:
        super().__init__(message, status=status, cost=NOT_BILLED)
        self.token = token


class LLMPayloadRejected(LLMError):
    """A payload fault identical on every endpoint — 400 (malformed), 413 (oversized), 422
    (unprocessable). A failover driver STOPS: another endpoint with the same payload cannot
    help."""


class LLMNoGeneration(LLMError):
    """A strict single-attempt call was refused before any generation (``token`` is one of
    ``llm_vocab.NO_GENERATION_TOKENS``, ``status`` the HTTP status that carried it). Believed only
    from the instance gateway, so the call provably cost nothing."""

    def __init__(self, message: str, *, token: str, status: int) -> None:
        super().__init__(message, status=status, cost=NOT_BILLED)
        self.token = token


_PAYLOAD_STATUSES: frozenset[int] = frozenset({400, 413, 422})
# Gateway-class: the request never reached a summarizer that judged the payload
# (parity with the embedder's _GATEWAY_STATUSES — same four statuses, same
# reasoning, applied to this call path).
_GATEWAY_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})


# The three statuses vendors actually spend money conditions across. 402 is always one;
# 400 and 429 each carry both a money and an ordinary meaning, so only there does the
# body get a vote (see LLMQuotaExhausted).
_QUOTA_BODY_STATUSES: frozenset[int] = frozenset({400, 402, 429})
# Matched as EXACT, lowercased field values of error.code / error.type — never as a
# substring of the body — so the token _quota_marker yields is always one of these fixed
# constants and can never carry body text.
_QUOTA_ERROR_CODES: frozenset[str] = frozenset(
    {
        "credit_balance_exhausted",  # openai: prepaid credits exhausted (429)
        "organization_spend_limit_exceeded",  # openai (429)
        "project_spend_limit_exceeded",  # openai (429)
        "organization_usage_limit_exceeded",  # openai (429)
        "insufficient_quota",  # openai: the error.type that accompanies the codes above
        "billing_error",  # anthropic: a billing/payment problem (402)
    }
)
# openrouter's error.code is the bare integer 402, so its real discriminator lives here.
_QUOTA_LIMIT_SOURCES: frozenset[str] = frozenset(
    {"openrouter_credits", "openrouter_key_limit", "openrouter_in_flight_budget"}
)
# The message is the ONLY discriminator where the vendor publishes no distinguishing
# code: anthropic's org/workspace spend limit is a 400 whose error.type is the same
# generic invalid_request_error every malformed payload gets (so the type alone would
# reclassify every real payload fault as a money failure), and deepseek's out-of-balance
# 402 carries no money code either. Kept to multi-word money phrases, never a bare
# "quota"/"billing", so a payload fault echoing a request field cannot be mistaken for a
# dead balance. These three are complete vendor sentences with no non-money reading, so
# they are honoured on every money status.
_QUOTA_MESSAGE_PHRASES: tuple[str, ...] = (
    "credit balance is too low",
    "insufficient balance",
    "insufficient credits",
)
# Bigrams generic enough for a non-money body to contain, so they are honoured only where
# 429's ordinary rate-limit meaning cannot collide with them. MemTrunk's OWN daily spend cap
# answers a gateway call with a 429 "Daily spend limit reached" — a cap that clears
# at midnight, i.e. precisely the self-healing case — and on 429 these two would
# reclassify it as a dead balance and dead-letter the digest before the cap ever reset. The
# accepted cost: anthropic's 429 tier monthly cap becomes a false negative and free defers
# instead, which is the safe direction.
_GENERIC_QUOTA_PHRASES: tuple[str, ...] = ("spend limit", "usage limit")
_GENERIC_QUOTA_PHRASE_STATUSES: frozenset[int] = frozenset({400, 402})
# Present in a body, these say "this clears on its own" — see _quota_marker's phrase gate.
_SELF_HEAL_FIELDS: tuple[str, ...] = ("retry_after", "resets_at")


def quota_marker(status: int, body: str | bytes | None) -> str | None:
    """The fixed, non-secret token naming WHY an upstream failure is a money failure
    (see LLMQuotaExhausted), or None when *body* carries no such marker.

    Consulted only for _QUOTA_BODY_STATUSES, and only ever RETURNS one of the constants
    above — never a slice of *body*. An upstream error body is untrusted third-party
    content that may echo request material, so it is parsed and discarded here: never
    logged, never stored, never put in an exception message.

    Defensive by contract: an absent, empty, non-JSON, non-object, absurdly nested or
    oddly-shaped body yields None, leaving the caller's status-only classification as it was."""
    if status not in _QUOTA_BODY_STATUSES or not body:
        return None
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError, RecursionError):
        # Absurdly nested input raises RecursionError, a RuntimeError rather than a
        # ValueError, so it has to be named here or the "yields None" contract is falsifiable.
        return None
    if not isinstance(parsed, dict):
        return None
    error = parsed.get("error")
    error = error if isinstance(error, dict) else {}
    for candidate in (error.get("code"), error.get("type")):
        if isinstance(candidate, str) and (code := candidate.strip().lower()) in _QUOTA_ERROR_CODES:
            return code
    metadata = error.get("metadata")
    source = metadata.get("limit_source") if isinstance(metadata, dict) else None
    if isinstance(source, str) and (limit := source.strip().lower()) in _QUOTA_LIMIT_SOURCES:
        return limit
    message = error.get("message")
    if not isinstance(message, str):
        return None
    # A body naming WHEN it recovers is declaring itself self-healing — the free-defer
    # case — so no phrase in its message may be read as a dead balance. Scoped to 429 because
    # free defer is the alternative verdict there and only there: on 400 the same suppression
    # lands on the unmarked 400's PERMANENT verdict, which STOPS the failover chain.
    if status == 429 and any(
        src.get(f) is not None for src in (error, parsed) for f in _SELF_HEAL_FIELDS
    ):
        return None
    lowered = message.lower()
    generic = _GENERIC_QUOTA_PHRASES if status in _GENERIC_QUOTA_PHRASE_STATUSES else ()
    return next((p for p in _QUOTA_MESSAGE_PHRASES + generic if p in lowered), None)

_BUDGET_MESSAGE_PHRASES: tuple[str, ...] = ("spend limit reached", "token limit reached")


def _error_message(body: str | bytes | None) -> str:
    try:
        parsed = json.loads(body) if body else None
    except (TypeError, ValueError, RecursionError):
        return ""
    error = parsed.get("error") if isinstance(parsed, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message.lower() if isinstance(message, str) else ""


def _retry_after_s(headers: Mapping[str, str], body: str | bytes | None) -> float | None:
    """The server's own retry hint, from the ``Retry-After`` header (delta-seconds) or the
    gateway's ``error.retry_after`` body field; None when absent or unreadable."""
    candidates: list[object] = [headers.get("retry-after")]
    try:
        parsed = json.loads(body) if body else None
    except (TypeError, ValueError, RecursionError):
        parsed = None
    if isinstance(parsed, dict) and isinstance(error := parsed.get("error"), dict):
        candidates.append(error.get("retry_after"))
    for value in candidates:
        try:
            seconds = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if isfinite(seconds) and seconds >= 0:
            return seconds
    return None


def raise_for_status(
    status: int,
    *,
    body: str | bytes | None = None,
    headers: Mapping[str, str] | None = None,
    gateway: bool = False,
) -> None:
    """Classify an upstream HTTP status and, for the money statuses, its error body: return for
    <400; raise LLMQuotaExhausted for 402 and for any 400/429 whose body carries a
    quota/billing/spend marker (see quota_marker); raise LLMPayloadRejected for an UNMARKED
    400/413/422 (payload faults identical on every endpoint); raise LLMBudgetExhausted for the
    MemTrunk *gateway's* own 429 spend or token cap, LLMRateLimited for any other 429, and
    LLMUnavailable for 502/503/504 (never attributable to this payload); raise LLMAuthRejected for
    401/403 and LLMTransientError for everything else (404/408 and any other 5xx incl. 529) so a
    failover driver advances.

    *body* is optional: omitted, classification is by status ALONE — which is what a caller
    holding no response (a transport error) needs. A free refusal (an HTTP error status) carries
    ``Cost`` NOT_BILLED except under a strict call, where the caller decides."""
    if status < 400:
        return
    retry_after = _retry_after_s(headers or {}, body) if status == 429 else None
    if gateway and status == 429 and any(p in _error_message(body) for p in _BUDGET_MESSAGE_PHRASES):
        raise LLMBudgetExhausted(
            f"summarizer api error: HTTP {status}", status=status, retry_after_s=retry_after
        )
    # 402 means the same money condition in every provider that uses it, so it is classified
    # on status alone and must NEVER join _PAYLOAD_STATUSES: stopping the chain
    # there would strand a funded second endpoint behind endpoint #1's dead balance.
    if (marker := quota_marker(status, body)) or status == 402:
        detail = f" ({marker})" if marker else ""
        raise LLMQuotaExhausted(f"summarizer api error: HTTP {status}{detail}", status=status)
    if status in _PAYLOAD_STATUSES:
        raise LLMPayloadRejected(f"summarizer api error: HTTP {status}", status=status)
    if status == 429:
        raise LLMRateLimited(
            f"summarizer api error: HTTP {status}", status=status, retry_after_s=retry_after
        )
    if status in _GATEWAY_STATUSES:
        raise LLMUnavailable(f"summarizer api error: HTTP {status}", status=status)
    if status in (401, 403):
        raise LLMAuthRejected(f"summarizer api error: HTTP {status}", status=status)
    raise LLMTransientError(f"summarizer api error: HTTP {status}", status=status)


def reported_cost(body: object) -> float | None:
    """The reply's own ``usage.cost`` when it is a finite non-negative number, else None."""
    if not isinstance(body, dict) or not isinstance(usage := body.get("usage"), dict):
        return None
    cost = usage.get("cost")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    try:
        usd = float(cost)
    except OverflowError:
        return None
    return usd if isfinite(usd) and usd >= 0 else None


def same_endpoint_url(left: str, right: str) -> bool:
    """Whether two base URLs name the same endpoint (case and trailing slash aside)."""
    return left.strip().rstrip("/").lower() == right.strip().rstrip("/").lower()


_STRICT_STOP_REASONS = frozenset({"STOP", "end_turn"})
_CUT_OFF_STOP_REASON = "max_tokens"


def _strict_reply_invalid(body: object, model: str, *, accept_truncated: bool = False) -> bool:
    """True unless *body* is exactly the shape one plain single generation returns.

    A reply cut off at the token cap passes only when *accept_truncated* is set.
    """
    return (
        not isinstance(body, dict)
        or (
            body.get("stop_reason") not in _STRICT_STOP_REASONS
            and not (accept_truncated and body.get("stop_reason") == _CUT_OFF_STOP_REASON)
        )
        or not isinstance(body.get("content"), list)
        or not body["content"]
        or not all(
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            for block in body["content"]
        )
        or not any(block["text"].strip() for block in body["content"])
        or (
            "id" in body
            and (
                body.get("model") != model
                or body.get("type") != "message"
                or body.get("role") != "assistant"
                or not isinstance(body.get("id"), str)
                or not body["id"]
                or not isinstance(body.get("usage"), dict)
                or not all(
                    type(body["usage"].get(field_name)) is int and body["usage"][field_name] >= 0
                    for field_name in ("input_tokens", "output_tokens")
                )
            )
        )
    )


class LLMClient:
    """One endpoint, one POST per ``complete()``; no retry, no failover (the caller owns both).

    *gateway_url* is the configured instance gateway URL (None: this endpoint is never trusted
    as the gateway). *price*, when given, prices one reply by its reported token usage; the
    caller supplies it only for an endpoint whose catalog price is meaningful.
    """

    def __init__(
        self,
        endpoint: LLMEndpoint,
        *,
        gateway_url: str | None = None,
        price: Callable[[Mapping[str, Any]], float | None] | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._price = price
        self._http = http
        self.trusted_gateway = gateway_url is not None and same_endpoint_url(endpoint.base_url, gateway_url)
        # Only the gateway's Anthropic-shaped /v1/messages route computes a cost of its own. Its
        # chat-completions route relays the upstream body, so a ``usage.cost`` there is the
        # upstream's claim and is never read.
        self._reports_cost = self.trusted_gateway and endpoint.protocol == "anthropic"

    @property
    def endpoint(self) -> LLMEndpoint:
        return self._endpoint

    def _request(
        self,
        system: str | None,
        prompt: str,
        max_tokens: int,
        extra_body: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        ep = self._endpoint
        gateway_headers = {USAGE_ACCOUNTING_HEADER: "1"} if self._reports_cost else {}
        if ep.protocol == "openai":
            messages = [{"role": "user", "content": prompt}]
            if system is not None:
                messages.insert(0, {"role": "system", "content": system})
            return (
                f"{ep.base_url}/chat/completions",
                {"model": ep.model, "max_tokens": max_tokens, "messages": messages, **(extra_body or {})},
                {
                    "Authorization": f"Bearer {ep.api_key}",
                    "content-type": "application/json",
                    **gateway_headers,
                    **(headers or {}),
                },
            )
        return (
            f"{ep.base_url}/v1/messages",
            {
                "model": ep.model,
                "max_tokens": max_tokens,
                **({} if system is None else {"system": system}),
                "messages": [{"role": "user", "content": prompt}],
                **(extra_body or {}),
            },
            {
                "x-api-key": ep.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                **gateway_headers,
                **(headers or {}),
            },
        )

    async def _post(
        self,
        system: str | None,
        prompt: str,
        *,
        max_tokens: int,
        extra_body: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
        single_attempt: bool,
        timeout_s: float,
    ) -> httpx.Response:
        url, payload, request_headers = self._request(system, prompt, max_tokens, extra_body, headers)
        client = self._http or (get_single_attempt_client() if single_attempt else get_http_client())
        try:
            return await client.post(
                url, json=payload, headers=request_headers, timeout=timeout_s, follow_redirects=False
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise LLMTransientError(
                "summarizer api transport error", status=None, cost=UNKNOWN_COST
            ) from exc

    async def ping(self, *, timeout_s: float) -> tuple[bool, str]:
        """A ``max_tokens: 1`` readiness probe. Never raises; the message is ``HTTP <status>``
        (plus the fixed quota token for a money failure) or the exception class name, and never
        carries the key or any body text."""
        try:
            response = await self._post(
                None,
                "ping",
                max_tokens=1,
                extra_body=None,
                headers=None,
                single_attempt=False,
                timeout_s=timeout_s,
            )
        except LLMError as exc:
            return False, type(exc.__cause__ or exc).__name__
        except Exception as exc:  # noqa: BLE001 — a probe must never raise
            return False, type(exc).__name__
        message = f"HTTP {response.status_code}"
        if response.status_code >= 400 and (marker := quota_marker(response.status_code, response.text)):
            message = f"{message} (quota: {marker})"
        return response.status_code < 400, message

    def _reply_cost(self, body: object) -> Cost:
        if self._reports_cost and (usd := reported_cost(body)) is not None:
            return Cost(usd, CostBasis.GATEWAY_REPORTED)
        if self._price is not None and isinstance(body, dict):
            if (usd := self._price(body)) is not None:
                return Cost(usd, CostBasis.CATALOG_PRICED)
        return UNKNOWN_COST

    async def complete(
        self,
        system: str,
        prompt: str,
        *,
        max_tokens: int,
        extra_body: Mapping[str, Any] | None = None,
        single_attempt: bool = False,
        accept_truncated: bool = False,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = API_TIMEOUT_S,
    ) -> Completion:
        """One completion. Raises only members of the closed ``LLMError`` set. A single-attempt
        call additionally validates the reply as exactly one plain generation and believes a
        no-generation refusal only from the instance gateway. ``accept_truncated`` makes a
        single-attempt call accept a reply cut off at the token cap, reported as ``truncated``,
        and asks the gateway to pass such a reply through. It does nothing outside a strict call.
        A call without the strict flag believes only the tokens in ``LIVE_NO_GENERATION_TOKENS``,
        by the same gateway rule, and raises ``LLMNoGenerationTransient`` for one."""
        if single_attempt and accept_truncated:
            headers = {**(headers or {}), ACCEPT_TRUNCATED_HEADER: "1"}
        response = await self._post(
            system,
            prompt,
            max_tokens=max_tokens,
            extra_body=extra_body,
            headers=headers,
            single_attempt=single_attempt,
            timeout_s=timeout_s,
        )
        ep = self._endpoint
        if single_attempt and not response.is_success:
            token = no_generation_token(
                trusted=self.trusted_gateway and ep.protocol == "anthropic",
                status=response.status_code,
                headers=response.headers,
            )
            if token is None:
                if upstream := upstream_error_status(
                    trusted=self.trusted_gateway and ep.protocol == "anthropic",
                    status=response.status_code,
                    headers=response.headers,
                ):
                    raise LLMUpstreamStatus(
                        "single-attempt completion failed",
                        status=response.status_code,
                        upstream_status=upstream,
                    )
                raise LLMInvalidResponse(
                    "Invalid single-attempt response status",
                    status=response.status_code,
                    cost=UNKNOWN_COST,
                )
            raise LLMNoGeneration(
                "single-attempt completion refused before any generation",
                token=token,
                status=response.status_code,
            )
        if not response.is_success:
            if (
                live_token := no_generation_token(
                    trusted=self.trusted_gateway and ep.protocol == "anthropic",
                    status=response.status_code,
                    headers=response.headers,
                )
            ) in LIVE_NO_GENERATION_TOKENS:
                raise LLMNoGenerationTransient(
                    f"summarizer api error: HTTP {response.status_code}",
                    token=live_token,
                    status=response.status_code,
                )
            try:
                raise_for_status(
                    response.status_code,
                    body=response.text,
                    headers=response.headers,
                    gateway=self.trusted_gateway,
                )
            except LLMError as exc:
                exc.cost = NOT_BILLED
                raise
        try:
            body = response.json()
        except ValueError as exc:
            raise LLMInvalidResponse(
                "summarizer api reply is not JSON", status=response.status_code, cost=UNKNOWN_COST
            ) from exc
        # A non-2xx reply that did not classify as an error (a 3xx, which is never followed) is not
        # a completion the caller was billed for, so whatever cost it names is not read.
        cost = self._reply_cost(body) if response.is_success else UNKNOWN_COST
        if ep.protocol == "openai":
            choices = body.get("choices") or []
            if not choices:
                return Completion("", False, cost, body)
            text = ((choices[0].get("message") or {}).get("content") or "").strip()
            return Completion(text, choices[0].get("finish_reason") == "length", cost, body)
        if single_attempt and _strict_reply_invalid(
            body, ep.model, accept_truncated=accept_truncated
        ):
            raise LLMInvalidResponse("Invalid single-attempt response", status=200, cost=cost)
        blocks = body.get("content") or []
        text = "".join(
            b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
        return Completion(text, body.get("stop_reason") == "max_tokens", cost, body)
