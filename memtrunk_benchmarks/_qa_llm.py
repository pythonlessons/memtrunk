"""Chat clients for the QA runner: one client for two wire protocols, the reader prompt and the offline fakes.

The client speaks the OpenAI-compatible chat completions protocol or the Anthropic messages
protocol. It reads its endpoint from environment variables. The key never reaches an argument
vector, a log line, an error message or a file the runner writes. It retries a 429, a 5xx and a
transport error with bounded exponential backoff and jitter. It honors ``Retry-After`` given in
seconds. A request rate ceiling counts every attempt, a retry included. A 4xx status other than
429 stops at once. A run of consecutive failed attempts stops the dispatch.

A reply with no answer text is a failed attempt and never an answer. This happens when a model
spends the whole output limit on thinking. The client retries it like a 5xx and tells the caller
which tokens the empty attempts cost.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import os
import random
import re
import stat
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Final, NamedTuple, Protocol
from urllib.parse import urlsplit

import httpx

from . import _common

READER_PROMPT_VERSION: Final = 2
READER_PROMPT: Final = """\
You answer a question about the earlier conversations of a person. Use only the recalled memories below.
A memory from one conversation starts with the date of that conversation in square brackets. A memory with no date is a general fact. A memory can run over several lines.
Follow these rules:
1. Answer from the memories. Keep the answer short and specific.
2. When two memories conflict, trust the one with the later date.
3. Work out dates and durations from the dates in the memories and from the question date.
4. When the memories do not hold the answer, say that you do not have enough information. Do not guess.

{date_line}Question: {question}

Recalled memories:
{memories}

Answer:"""
READER_PROMPT_V3: Final = """\
You answer a question about the earlier conversations of a person. Use only the recalled memories below.
A memory from one conversation starts with the date of that conversation in square brackets. The date is the day the speaker wrote the words. A memory with no date is a general fact. A memory can run over several lines.
Follow these rules:
1. Answer from the memories. Keep the answer short and specific.
2. A time word such as "yesterday", "last week", "last Friday" or "two years ago" counts from the date in the square brackets of that memory. Write the date that you work out.
3. Work out durations from the dates in the memories. Use the question date when the prompt gives one.
4. When two memories give different values for the same fact, trust the later memory only if it says that the value changed. Otherwise report both values.
5. A line with a speaker name before the colon is what that person said. Trust it, even when a summary says that the claim was not recorded.
6. Use a memory that matches the question in meaning, even when the words differ. When stated facts lead to an answer, give that answer and name the facts. This is not a guess.
7. Say that you do not have enough information only when no memory supports an answer. Do not invent a fact that no memory states.

{date_line}Question: {question}

Recalled memories:
{memories}

Answer:"""


class ReaderPrompt(NamedTuple):
    version: int
    text: str


DEFAULT_READER_PROMPT: Final = "v3"
READER_PROMPTS: Final = {
    "v2": ReaderPrompt(READER_PROMPT_VERSION, READER_PROMPT),
    "v3": ReaderPrompt(3, READER_PROMPT_V3),
}

_ENV: Final = "MEMTRUNK_QA_"
DEFAULT_MAX_TOKENS: Final = 1024
NOT_SENT: Final = "none"
OPENAI_TEMPERATURE: Final = 0.0
REQUEST_EXTRA_NAME: Final = "REQUEST_EXTRA"
THINKING_OFF: Final = '{"thinking": {"type": "disabled"}}'
_OWNED_FIELDS: Final = ("model", "messages", "max_tokens", "stream", "system", "tools")
_OPENAI_OWNED_FIELDS: Final = ("max_completion_tokens", "n")
PROTOCOLS: Final = ("openai", "anthropic")
EFFORT_LEVELS: Final = ("low", "medium", "high", "xhigh", "max")
AUTH_STYLES: Final = ("bearer", "x-api-key")
ANTHROPIC_VERSION: Final = "2023-06-01"
EXTRA_HEADERS_NAME: Final = "EXTRA_HEADERS"
_RESERVED_HEADERS: Final = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "cookie",
        "host",
        "content-length",
        "content-type",
        "transfer-encoding",
        "te",
        "upgrade",
        "expect",
        "connection",
        "anthropic-version",
    }
)
_HEADER_NAME: Final = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
MIN_SCRUBBED_VALUE: Final = 6
_MODEL_CHARS: Final = 200
ALLOW_HTTP_ENV: Final = "MEMTRUNK_QA_ALLOW_HTTP"
_LOOPBACK: Final = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_RETRY_AFTER_SEC: Final = 600.0
_WINDOW_SEC: Final = 60.0
_DETAIL_CHARS: Final = 300


def serves_model(requested: str, served: str) -> bool:
    """Whether *served* is the requested model: the exact name, a dated snapshot or ``-latest``."""
    return re.fullmatch(rf"{re.escape(requested)}(-\d{{8}}|-latest)?", served) is not None


class QaLlmError(Exception):
    """A chat call failed. The message is safe to print: it never holds the key."""


class ConfigError(QaLlmError):
    """The endpoint settings are missing or unsafe."""


class RequestRejected(QaLlmError):
    """The endpoint refused the request in a way that a retry cannot fix."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class ModelMismatch(RequestRejected):
    """A reply came from another model than the one that the request named."""


class RetriesExhausted(QaLlmError):
    """One call used all its attempts."""


class EndpointUnavailable(QaLlmError):
    """Too many attempts failed in a row, so the dispatch stops."""


class EmptyReply(QaLlmError):
    """Each attempt of one call returned no answer text. *tokens* is what those attempts cost.

    A reply that a retry cannot change, such as a refusal, has *retryable* false.
    """

    def __init__(self, message: str, tokens: int = 0, retryable: bool = True) -> None:
        super().__init__(message)
        self.tokens = tokens
        self.retryable = retryable


class UnusableReply(EmptyReply):
    """A reply with text that a verdict cannot use: the limit cut it, or the model refused."""


@dataclass(frozen=True, slots=True)
class Reply:
    """One answer. *discarded_tokens* is the cost of earlier attempts that held no text.

    *ms* is the time of the HTTP call that gave the answer. *attempts* counts every call that the
    answer took. *wait_ms* is the time that the rate limit and the pauses between attempts took.
    """

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    truncated: bool = False
    thinking_tokens: int | None = None
    discarded_tokens: int = 0
    refused: bool = False
    ms: float = 0.0
    attempts: int = 1
    wait_ms: float = 0.0


class Chat(Protocol):
    async def complete(self, prompt: str, *, max_tokens: int) -> Reply: ...


@dataclass(frozen=True, slots=True)
class Endpoint:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    protocol: str = "openai"
    auth_style: str = "bearer"
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    temperature: float | None = None
    request_extra: Mapping[str, Any] = field(default_factory=dict)
    effort: str | None = None

    def body_extra(self) -> dict[str, Any]:
        """The request extras with the effort level merged into ``output_config``."""
        if self.effort is None:
            return dict(self.request_extra)
        config = {**self.request_extra.get("output_config", {}), "effort": self.effort}
        return {**self.request_extra, "output_config": config}

    def sent_temperature(self) -> float | str:
        """The value for the manifest: the number that each request carries, or ``not sent``."""
        return "not sent" if self.temperature is None else self.temperature


@dataclass(frozen=True, slots=True)
class QaSettings:
    reader: Endpoint
    judge: Endpoint


def _read_key(env: Mapping[str, str], name: str) -> str | None:
    value, file = env.get(name), env.get(f"{name}_FILE")
    if value and file:
        raise ConfigError(f"set {name} or {name}_FILE, not both")
    if not file:
        return value or None
    try:
        with open(file, encoding="utf-8") as handle:
            mode = stat.S_IMODE(os.fstat(handle.fileno()).st_mode)
            if mode & 0o177:
                raise ConfigError(
                    f"{name}_FILE has mode {mode:04o}, wider than 0600: run chmod 600"
                )
            return handle.read().strip() or None
    except OSError as exc:
        raise ConfigError(f"{name}_FILE cannot be read: {exc.strerror}") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{name}_FILE is not a text file") from None


def _checked_url(name: str, url: str, env: Mapping[str, str]) -> str:
    """A base URL that is safe to send a bearer key to: https, or http to a loopback host."""
    try:
        parts = urlsplit(url)
        _ = parts.port  # reading the port raises ValueError for an invalid one
    except ValueError:
        raise ConfigError(f"{name} is not a valid URL") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigError(f"{name} must be an http:// or https:// URL with a host")
    if parts.username or parts.password:
        raise ConfigError(f"{name} must not hold a user name or password: use the key variable")
    if (
        parts.scheme == "http"
        and parts.hostname not in _LOOPBACK
        and env.get(ALLOW_HTTP_ENV) != "1"
    ):
        raise ConfigError(
            f"{name} uses http:// to a host that is not loopback, so the key would cross the "
            f"network in clear text: use https://, or set {ALLOW_HTTP_ENV}=1"
        )
    return url.rstrip("/")


def _choice(env: Mapping[str, str], name: str, allowed: Sequence[str], default: str) -> str:
    if (value := env.get(name)) and value not in allowed:
        raise ConfigError(f"{name} must be one of: {', '.join(allowed)}")
    return value or default


def parse_extra_headers(variable: str, raw: str) -> dict[str, str]:
    """The extra request headers of a JSON object. A value is a secret: no message repeats one."""
    try:
        data = json.loads(raw)
    except ValueError:
        raise ConfigError(
            f"{variable} is not valid JSON: use an object of names and values"
        ) from None
    if not isinstance(data, dict):
        raise ConfigError(f"{variable} must be a JSON object of header names and values")
    headers: dict[str, str] = {}
    for position, (name, value) in enumerate(data.items(), 1):
        if not _HEADER_NAME.fullmatch(name):
            raise ConfigError(
                f"{variable} entry {position} has a name that is not a valid header name"
            )
        if (lowered := name.lower()) in _RESERVED_HEADERS:
            raise ConfigError(
                f"{variable} must not set the header {lowered}: the runner sets it, or it "
                "would carry a credential or break the request"
            )
        if lowered in {existing.lower() for existing in headers}:
            raise ConfigError(f"{variable} names the header {lowered} twice")
        if (
            not isinstance(value, str)
            or not value.isascii()
            or any(ord(ch) < 32 and ch != "\t" or ord(ch) == 127 for ch in value)
        ):
            raise ConfigError(
                f"{variable} gives the header {lowered} a value that is not plain ASCII text "
                "without control characters"
            )
        headers[name] = value
    return headers


def header_names(headers: Mapping[str, str]) -> list[str]:
    return sorted(name.lower() for name in headers)


def _extra_headers(
    env: Mapping[str, str], prefix: str, url: str, fallback: Endpoint | None
) -> dict[str, str]:
    """Own headers when set. Else the reader headers, but only for the same URL, so they never
    cross to a host that the reader key and headers were not meant for."""
    variable = f"{prefix}{EXTRA_HEADERS_NAME}"
    if (raw := env.get(variable)) is not None and raw.strip():
        return parse_extra_headers(variable, raw)
    return dict(fallback.headers) if fallback and url == fallback.base_url else {}


def parse_request_extra(variable: str, raw: str, protocol: str) -> dict[str, Any]:
    """The extra fields of a request body, a JSON object. The runner owns the fields it needs."""
    try:
        data = json.loads(raw)
    except ValueError:
        raise ConfigError(
            f"{variable} is not valid JSON: use an object of request fields"
        ) from None
    if not isinstance(data, dict):
        raise ConfigError(f"{variable} must be a JSON object of request fields")
    owns = (*_OWNED_FIELDS, *(_OPENAI_OWNED_FIELDS if protocol == "openai" else ()))
    if owned := [name for name in owns if name in data]:
        raise ConfigError(
            f"{variable} must not set {', '.join(owned)}: the runner owns {', '.join(owns)}"
        )
    if "temperature" in data:
        raise ConfigError(f"{variable} must not set temperature: use {_ENV}TEMPERATURE")
    sorted_data: dict[str, Any] = json.loads(json.dumps(data, sort_keys=True))
    return sorted_data


def _strings(value: Any) -> Iterator[str]:
    """Each key and each leaf of a JSON value, as text."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key
            yield from _strings(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _strings(inner)
    elif value is not None:
        yield str(value)


def _refuse_secrets(settings: QaSettings) -> None:
    """Stop when the request extras of a role hold a key or a header value.

    The runner writes the extras whole to the manifest and sends them as given.
    """
    secrets = {
        value
        for endpoint in (settings.reader, settings.judge)
        for value in (
            endpoint.api_key,
            *endpoint.headers.values(),
        )
        if len(value) >= MIN_SCRUBBED_VALUE
    }
    for role, endpoint in (("", settings.reader), ("JUDGE_", settings.judge)):
        if any(secret in text for text in _strings(endpoint.request_extra) for secret in secrets):
            raise ConfigError(
                f"{_ENV}{role}{REQUEST_EXTRA_NAME} holds an API key or a header value: the runner "
                "writes the extras to the manifest and sends them as given, so keep secrets out"
            )


def _request_extra(
    env: Mapping[str, str], prefix: str, endpoint: Endpoint, fallback: Endpoint | None
) -> dict[str, Any]:
    """Own extras when set. Else the reader extras, but only for the same URL, model and protocol,
    so a field that one model needs never reaches another model."""
    variable = f"{prefix}{REQUEST_EXTRA_NAME}"
    if (raw := env.get(variable)) is not None and raw.strip():
        return parse_request_extra(variable, raw, endpoint.protocol)
    same = fallback and (endpoint.base_url, endpoint.model, endpoint.protocol) == (
        fallback.base_url,
        fallback.model,
        fallback.protocol,
    )
    return dict(fallback.request_extra) if fallback and same else {}


def _temperature(env: Mapping[str, str], prefix: str, protocol: str) -> float | None:
    """The sampling temperature. The judge falls back to the reader setting. With no setting an
    OpenAI-compatible route gets 0 and a messages route gets none, because a current Claude model
    refuses it."""
    for variable in dict.fromkeys((f"{prefix}TEMPERATURE", f"{_ENV}TEMPERATURE")):
        if (raw := env.get(variable, "").strip()) == "":
            continue
        if raw.lower() == NOT_SENT:
            return None
        try:
            value = float(raw)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value < 0:
            raise ConfigError(f"{variable} must be a number of at least 0, or {NOT_SENT}")
        return value
    return OPENAI_TEMPERATURE if protocol == "openai" else None


def _limit(env: Mapping[str, str], name: str) -> int:
    if (raw := env.get(name, "").strip()) == "":
        return DEFAULT_MAX_TOKENS
    if not raw.isascii() or not raw.isdigit() or int(raw) < 1:
        raise ConfigError(f"{name} must be a whole number of at least 1")
    return int(raw)


def _endpoint(env: Mapping[str, str], role: str, fallback: Endpoint | None) -> Endpoint:
    prefix = _ENV + ("JUDGE_" if role == "judge" else "")
    own_url, own_key = env.get(f"{prefix}BASE_URL"), _read_key(env, f"{prefix}API_KEY")
    if fallback and own_url and not own_key and own_url.rstrip("/") != fallback.base_url:
        raise ConfigError(
            f"{prefix}BASE_URL differs from {_ENV}BASE_URL, so the judge needs its own key: the "
            f"reader key is not sent there. Set {prefix}API_KEY or {prefix}API_KEY_FILE"
        )
    url = own_url or (fallback.base_url if fallback else None)
    key = own_key or (fallback.api_key if fallback else None)
    model = env.get(f"{_ENV}{role.upper()}_MODEL")
    if missing := [
        name
        for name, value in (
            (f"{prefix}BASE_URL", url),
            (f"{prefix}API_KEY", key),
            (f"{_ENV}{role.upper()}_MODEL", model),
        )
        if not value
    ]:
        raise ConfigError(f"set these environment variables: {', '.join(missing)}")
    assert url and key and model
    checked = _checked_url(f"{prefix}BASE_URL", url, env)
    protocol = _choice(
        env, f"{prefix}PROTOCOL", PROTOCOLS, fallback.protocol if fallback else "openai"
    )
    endpoint = Endpoint(
        checked,
        model,
        key,
        protocol,
        _choice(
            env,
            f"{prefix}AUTH_STYLE",
            AUTH_STYLES,
            fallback.auth_style if fallback else "bearer",
        ),
        _extra_headers(env, prefix, checked, fallback),
        _temperature(env, prefix, protocol),
    )
    return dataclasses.replace(
        endpoint, request_extra=_request_extra(env, prefix, endpoint, fallback)
    )


def _with_effort(endpoint: Endpoint, role: str, level: str | None) -> Endpoint:
    """The endpoint that sends ``output_config.effort`` with *level*. No level changes nothing."""
    if level is None:
        return endpoint
    option = f"--{role}-effort"
    if endpoint.protocol != "anthropic":
        raise ConfigError(
            f"{option} needs the anthropic protocol: effort is a field of the messages protocol, "
            f"and the {role} uses the {endpoint.protocol} protocol"
        )
    reader_variable = f"{_ENV}{REQUEST_EXTRA_NAME}"
    judge_variable = f"{_ENV}JUDGE_{REQUEST_EXTRA_NAME}"
    names = reader_variable if role == "reader" else f"{judge_variable} or {reader_variable}"
    config = endpoint.request_extra.get("output_config", {})
    if not isinstance(config, dict):
        raise ConfigError(f"{option} needs output_config in {names} to be a JSON object")
    if "effort" in config:
        raise ConfigError(
            f"{option} cannot combine with request extras that already set output_config.effort "
            f"({names}): set the level in one place"
        )
    return dataclasses.replace(endpoint, effort=level)


def load_settings(
    env: Mapping[str, str], *, reader_effort: str | None = None, judge_effort: str | None = None
) -> QaSettings:
    """The reader and judge endpoints. The judge uses the reader's URL and key unless set apart.

    An effort level is sent with the requests of its role only. Unset, the field is not sent.
    """
    reader = _endpoint(env, "reader", None)
    judge = _endpoint(env, "judge", reader)
    settings = QaSettings(
        _with_effort(reader, "reader", reader_effort), _with_effort(judge, "judge", judge_effort)
    )
    _refuse_secrets(settings)
    return settings


def output_limits(env: Mapping[str, str]) -> tuple[int, int]:
    """The output limits of the reader and the judge, in tokens."""
    return _limit(env, f"{_ENV}READER_MAX_TOKENS"), _limit(env, f"{_ENV}JUDGE_MAX_TOKENS")


class ChatClient:
    """One chat endpoint, ``/chat/completions`` or ``/messages``, safe to share between tasks."""

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        rpm: int = 60,
        max_retries: int = 5,
        max_consecutive_failures: int = 8,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        timeout: float = 120.0,
        seed: int = 0,
        redact: Sequence[str] = (),
        on_model_mismatch: str = "stop",
        warn: Callable[[str], None] | None = None,
        whole_reply: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._endpoint = endpoint
        long_values = {v for v in endpoint.headers.values() if len(v) >= MIN_SCRUBBED_VALUE}
        self._secrets = sorted(
            {endpoint.api_key, *redact, *long_values} - {""}, key=len, reverse=True
        )
        self._on_mismatch, self._warn = on_model_mismatch, warn
        self._whole_reply = whole_reply
        self.mismatches: Counter[str] = Counter()
        self._anthropic = endpoint.protocol == "anthropic"
        self._url = f"{endpoint.base_url}/{'messages' if self._anthropic else 'chat/completions'}"
        self._headers = (
            {"Authorization": f"Bearer {endpoint.api_key}"}
            if endpoint.auth_style == "bearer"
            else {"x-api-key": endpoint.api_key}
        ) | ({"anthropic-version": ANTHROPIC_VERSION} if self._anthropic else {})
        self._headers = {**endpoint.headers, **self._headers, "content-type": "application/json"}
        self._http = httpx.AsyncClient(timeout=timeout, transport=transport)
        self._rpm, self._max_retries = rpm, max_retries
        self._max_consecutive, self._consecutive = max_consecutive_failures, 0
        self._base_delay, self._max_delay = base_delay, max_delay
        self._rng = random.Random(seed)
        self._clock, self._sleep = clock, sleep
        self._sent: deque[float] = deque()
        self._slot = asyncio.Lock()

    async def __aenter__(self) -> ChatClient:
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self._http.aclose()

    def _scrub(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "[redacted]")
        return text

    async def _take_slot(self) -> None:
        async with self._slot:
            while True:
                now = self._clock()
                while self._sent and now - self._sent[0] >= _WINDOW_SEC:
                    self._sent.popleft()
                if len(self._sent) < self._rpm:
                    self._sent.append(now)
                    return
                await self._sleep(_WINDOW_SEC - (now - self._sent[0]))

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        backoff = min(self._max_delay, self._base_delay * 2**attempt) * (
            0.5 + self._rng.random() / 2
        )
        return backoff if retry_after is None else max(backoff, retry_after)

    def _rejection(self, response: httpx.Response) -> RequestRejected:
        try:
            detail = str(response.json()["error"]["message"])
        except (ValueError, KeyError, TypeError):
            detail = response.text
        return RequestRejected(
            f"HTTP {response.status_code}: {self._scrub(detail)[:_DETAIL_CHARS]}",
            response.status_code,
        )

    async def complete(self, prompt: str, *, max_tokens: int) -> Reply:
        body = {
            "model": self._endpoint.model,
            "max_tokens": max_tokens,
            **(
                {}
                if self._endpoint.temperature is None
                else {"temperature": self._endpoint.temperature}
            ),
            "messages": [{"role": "user", "content": prompt}],
            **self._endpoint.body_extra(),
        }
        failure, empty, wasted, final = "no attempt was made", False, 0, False
        phrase = "no answer text"
        waited = 0.0
        for attempt in range(self._max_retries + 1):
            before_slot = self._clock()
            await self._take_slot()
            waited += self._clock() - before_slot
            retry_after: float | None = None
            before_post = self._clock()
            try:
                response = await self._http.post(self._url, json=body, headers=self._headers)
            except httpx.TransportError as exc:
                failure, empty, final = type(exc).__name__, False, False
            else:
                if response.is_success:
                    try:
                        reply = self._reply(response, max_tokens)
                    except EmptyReply as exc:
                        failure, empty, wasted = str(exc), True, wasted + exc.tokens
                        final = not exc.retryable
                        phrase = (
                            "no usable reply"
                            if isinstance(exc, UnusableReply)
                            else "no answer text"
                        )
                    else:
                        self._consecutive = 0
                        return dataclasses.replace(
                            reply,
                            discarded_tokens=wasted,
                            ms=round((self._clock() - before_post) * 1000, 3),
                            attempts=attempt + 1,
                            wait_ms=round(waited * 1000, 3),
                        )
                elif response.status_code != 429 and response.status_code < 500:
                    raise self._rejection(response)
                else:
                    failure, empty, final = f"HTTP {response.status_code}", False, False
                    retry_after = _retry_after(response)
            self._consecutive += 1
            if self._consecutive >= self._max_consecutive:
                raise EndpointUnavailable(
                    f"{self._consecutive} attempts failed in a row, the last with {failure}"
                )
            if final:
                break
            if attempt < self._max_retries:
                before_pause = self._clock()
                await self._sleep(self._delay(attempt, retry_after))
                waited += self._clock() - before_pause
        attempts = attempt + 1
        if empty:
            noun = "attempt returned" if attempts == 1 else "attempts returned"
            raise EmptyReply(f"{attempts} {noun} {phrase}: {failure}", wasted, not final)
        raise RetriesExhausted(f"{failure} on each of {attempts} attempts")

    def _reply(self, response: httpx.Response, max_tokens: int) -> Reply:
        thinking_tokens: int | None = None
        try:
            data = response.json()
            if self._anthropic:
                text = "".join(
                    block["text"]
                    for block in data["content"]
                    if block.get("type") == "text" and isinstance(block["text"], str)
                )
                usage = data.get("usage") or {}
                reported = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
                thinking_tokens = reported if type(reported) is int else None
                stop = data.get("stop_reason")
                prompt_tokens = sum(
                    int(usage.get(name) or 0)
                    for name in (
                        "input_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    )
                )
                completion_tokens = int(usage.get("output_tokens") or 0)
                cut = stop == "max_tokens"
            else:
                text = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                if not isinstance(text, str):
                    raise TypeError
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                stop = data["choices"][0].get("finish_reason")
                cut = stop == "length"
            model = data.get("model")
            served = self._scrub(model if isinstance(model, str) else "")[:_MODEL_CHARS]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            kind = "a messages reply" if self._anthropic else "a chat completion"
            raise RequestRejected(f"the reply is not {kind}") from None
        self._check_served(served)
        spent = prompt_tokens + completion_tokens
        if not text.strip():
            raise EmptyReply(_empty_message(cut, max_tokens, stop), spent, stop != "refusal")
        if self._whole_reply and (cut or stop == "refusal"):
            raise UnusableReply(_unusable_message(cut, max_tokens), spent, not stop == "refusal")
        return Reply(
            self._scrub(text),
            prompt_tokens,
            completion_tokens,
            served,
            cut,
            thinking_tokens,
            refused=stop == "refusal",
        )

    def _check_served(self, served: str) -> None:
        """Stop when a messages reply names another model. A chat completions route can echo the
        name of the request, so there the model is recorded and never checked."""
        requested = self._endpoint.model
        if not self._anthropic or serves_model(requested, served):
            return
        named = f"model {served!r}" if served else "no model"
        message = f"the reply names {named}, not {requested!r}"
        if self._on_mismatch != "warn":
            raise ModelMismatch(f"{message}: stop here, or pass --warn-on-model-mismatch")
        if not self.mismatches[served]:
            (self._warn or (lambda _text: None))(f"warning: {message}")
        self.mismatches[served] += 1


def _empty_message(cut: bool, max_tokens: int, stop: object) -> str:
    if not cut:
        return f"the reply holds no answer text (stop reason {stop or 'not given'})"
    return (
        f"the output limit of {max_tokens} tokens was reached before any answer text: the model "
        "may have spent it on thinking. Raise the limit (MEMTRUNK_QA_READER_MAX_TOKENS or "
        "MEMTRUNK_QA_JUDGE_MAX_TOKENS), or turn thinking off in the request extras "
        f"(MEMTRUNK_QA_REQUEST_EXTRA or MEMTRUNK_QA_JUDGE_REQUEST_EXTRA set to {THINKING_OFF})"
    )


def _unusable_message(cut: bool, max_tokens: int) -> str:
    if not cut:
        return "the judge refused to answer (stop reason refusal)"
    return (
        f"the judge reply was cut at the output limit of {max_tokens} tokens, so it holds no whole "
        "verdict. Raise the limit (MEMTRUNK_QA_JUDGE_MAX_TOKENS), or turn thinking off for the "
        f"judge in the request extras (MEMTRUNK_QA_JUDGE_REQUEST_EXTRA set to {THINKING_OFF}). "
        "At a limit of 10 the judge must answer with one word. If it reasons in text, use a "
        "judge that answers bare, or keep the larger limit and read overall.judge_ambiguous"
    )


def _retry_after(response: httpx.Response) -> float | None:
    """The wait that the server asks for, in seconds, up to a bound. HTTP dates are not read."""
    try:
        return min(max(float(response.headers["Retry-After"]), 0.0), _MAX_RETRY_AFTER_SEC)
    except (KeyError, ValueError):
        return None


_QUESTION: Final = re.compile(r"^Question: (.*)$", re.MULTILINE)
_MEMORIES: Final = re.compile(r"Recalled memories:\n(.*)\n\nAnswer:", re.DOTALL)
_SPEAKER: Final = re.compile(r"^\[[^\]]*\] [^:]*: ")
_GOLD: Final = re.compile(
    r"(?:Correct Answer|Rubric|Explanation|Gold answer): (.*?)\n+(?:Model Response|Generated answer): (.*?)\n\n",
    re.DOTALL,
)
SMOKE_NO_ANSWER: Final = "I do not have enough information to answer."


def _must(pattern: re.Pattern[str], text: str) -> re.Match[str]:
    if not (match := pattern.search(text)):
        raise ValueError("the smoke stand-in does not know this prompt format")
    return match


class SmokeReader:
    """Offline stand-in for the reader: it repeats the recalled line that best matches the question.

    A prompt with no ``Recalled memories:`` section is a product block. The stand-in then writes a
    note line and an ``Answer:`` line, as the product block asks.
    """

    async def complete(self, prompt: str, *, max_tokens: int) -> Reply:
        question = _common.content_terms(_must(_QUESTION, prompt).group(1))
        match = _MEMORIES.search(prompt)
        lines = (
            match.group(1).splitlines()
            if match
            else [line for line in prompt.splitlines() if line.startswith("[")]
        )
        best = max(lines, key=lambda line: len(question & _common.content_terms(line)), default="")
        text = _SPEAKER.sub("", best) if question & _common.content_terms(best) else SMOKE_NO_ANSWER
        reply = text if match else f"Notes: {best or SMOKE_NO_ANSWER}\nAnswer: {text}"
        return Reply(reply, len(prompt.split()), len(reply.split()), "smoke-reader")


class SmokeJudge:
    """Offline stand-in for the judge. It answers in the format of whichever template it is given."""

    async def complete(self, prompt: str, *, max_tokens: int) -> Reply:
        gold, response = _must(_GOLD, prompt[prompt.rindex("Question: ") :] + "\n\n").groups()
        if "unanswerable question" in prompt:
            correct = SMOKE_NO_ANSWER in response
        else:
            correct = set(_common.tokens(gold)) <= set(_common.tokens(response))
        if "Answer yes or no only" in prompt:
            verdict = "yes" if correct else "no"
        else:
            verdict = json.dumps({"label": "CORRECT" if correct else "WRONG"})
        return Reply(verdict, len(prompt.split()), 1, "smoke-judge")
