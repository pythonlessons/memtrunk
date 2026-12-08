"""A tool-use loop on the Anthropic messages route. One call runs one fresh conversation.

The loop sends the system blocks and the user message once. While the model stops to use a tool,
the loop runs every tool block of the reply and sends all results back in one user message. The
loop records the conversation in the format of the DolphinBench submission: system messages first,
the user message once, then assistant and tool messages. Each assistant message holds the usage
that the API returned, never an estimate.

The request carries ``thinking`` set to ``disabled`` and no sampling field. Haiku 5.5 refuses
``temperature``, ``top_p`` and ``top_k``. The API key goes into one request header only. It never
reaches an argument vector, a log line, an error message, a ledger row or a recorded message.

Every HTTP attempt writes one ledger row, a failed attempt included. The loop retries a 408, a 409,
a 429, a 5xx and a transport error with bounded exponential backoff and jitter. It honors
``Retry-After`` given in seconds. Another 4xx status stops at once. A reply that cannot be decoded
stops at once too. The ledger prices a 5xx status at the worst case, because a gateway status says
nothing about what the provider billed.

With ``prompt_cache`` on, the first system block carries ``cache_control`` of type ``ephemeral``.
The provider renders the tools, then the system blocks, then the messages. So the cache covers
the stable tools and the base prompt, and the changing memory block comes after it. The recorded
messages and settings do not change. Nobody has checked the minimum cacheable prefix of Haiku 5.5
yet. A pilot run must confirm that the replies show cache reads.
"""

from __future__ import annotations

import copy
import json
import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Final, Self

import httpx

from .. import _qa_llm
from . import ledger as _ledger
from .ledger import CallIds, Ledger

logger = logging.getLogger(__name__)

ENV: Final = "MEMTRUNK_DOLPHINBENCH_"
DEFAULT_MODEL: Final = "claude-haiku-5-5"
THINKING_OFF: Final = {"type": "disabled"}
FINAL_STOPS: Final = ("end_turn", "stop_sequence")
_RETRYABLE_STATUSES: Final = frozenset({408, 409, 429})
_NOT_SENT: Final = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
    httpx.ProxyError,
    httpx.UnsupportedProtocol,
)
_DETAIL_CHARS: Final = 300


class LoopError(Exception):
    """A conversation failed. The message is safe to print: it never holds the key.

    *partial* keeps the conversation up to the failure, so the evidence is not lost.
    """

    partial: ConversationResult | None = None


class RequestRejected(LoopError):
    """The endpoint refused the request in a way that a retry cannot fix."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class RetriesExhausted(LoopError):
    """One model call used all its attempts."""


class BadReply(LoopError):
    """A reply cannot be decoded, has no valid usage or content, or holds a malformed block."""


class ModelStopped(LoopError):
    """The model stopped for a reason other than a finished answer or a tool request."""


class TurnLimitExceeded(LoopError):
    """The model still asked for tools after the last allowed turn."""


@dataclass(frozen=True, slots=True)
class LoopConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    max_tokens: int = 4096
    max_turns: int = 12
    max_retries: int = 4
    base_delay: float = 1.0
    max_delay: float = 30.0
    timeout: float = 120.0
    prompt_cache: bool = True


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """One HTTP attempt. *basis* and *cost_nano* match the ledger row of the attempt."""

    turn: int
    attempt: int
    status: int | None
    basis: str
    ms: float
    error: str | None
    cost_nano: int


@dataclass(frozen=True, slots=True)
class ConversationResult:
    settings: dict[str, Any]
    messages: list[dict[str, Any]]
    attempts: list[AttemptRecord]
    duration_ms: float
    turns: int


@dataclass(slots=True)
class _Run:
    settings: dict[str, Any]
    messages: list[dict[str, Any]]
    started: float
    attempts: list[AttemptRecord] = field(default_factory=list)
    turns: int = 0

    def result(self) -> ConversationResult:
        return ConversationResult(
            copy.deepcopy(self.settings),
            copy.deepcopy(self.messages),
            list(self.attempts),
            round((time.perf_counter() - self.started) * 1000, 1),
            self.turns,
        )


@dataclass(frozen=True, slots=True)
class _Outcome:
    status: int | None
    response: httpx.Response | None
    error: str | None
    sent: bool
    retryable: bool
    ms: float


def load_config(env: Mapping[str, str]) -> LoopConfig:
    """The endpoint settings from the environment. The key comes from a variable or a 0600 file."""
    names = (f"{ENV}BASE_URL", f"{ENV}API_KEY")
    base_url, key = env.get(names[0]), _qa_llm._read_key(env, names[1])
    if not base_url or not key:
        missing = [name for name, value in zip(names, (base_url, key), strict=True) if not value]
        raise _qa_llm.ConfigError(f"set these environment variables: {', '.join(missing)}")
    return LoopConfig(base_url, key, env.get(f"{ENV}MODEL") or DEFAULT_MODEL)


def _arguments(value: Any) -> dict[str, Any]:
    """The input of a tool block as a JSON object."""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise TypeError("a tool input must be a JSON object")
    return value


def _output_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


class AgentLoop:
    """The loop for one endpoint and one ledger. It is safe to share between threads."""

    def __init__(
        self,
        config: LoopConfig,
        ledger: Ledger,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        seed: int = 0,
    ) -> None:
        url = _qa_llm._checked_url("base_url", config.base_url, {})
        self._config, self._ledger = config, ledger
        self._url = f"{url}/v1/messages"
        self._headers = {
            "x-api-key": config.api_key,
            "anthropic-version": _qa_llm.ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        self._http = httpx.Client(timeout=config.timeout, transport=transport)
        self._sleep, self._rng = sleep, random.Random(seed)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._http.close()

    def _scrub(self, text: str) -> str:
        return text.replace(self._config.api_key, "[redacted]")

    def run(
        self,
        *,
        ids: CallIds,
        system: Sequence[str],
        user_message: str,
        tools: Sequence[Mapping[str, Any]],
        call_tool: Callable[[str, dict[str, Any]], Any],
        role: str = "agent",
    ) -> ConversationResult:
        """Run one fresh conversation. Raise a LoopError, or BudgetExceeded before a request.

        A LoopError, a BudgetExceeded and an UnknownModel carry ``partial``, the conversation so far.

        *system* holds one text block for each recorded system message. *tools* holds the
        ``name``, ``description`` and ``input_schema`` of each tool. *call_tool* runs one tool and
        returns its output. A tool that raises gives the model a result with ``is_error`` true.
        """
        if not system or any(not text.strip() for text in system):
            raise ValueError("system needs at least one block, and no block may be blank")
        run = _Run(
            {"model": self._config.model, "max_tokens": self._config.max_tokens},
            [{"role": "system", "content": text} for text in system]
            + [{"role": "user", "content": user_message}],
            time.perf_counter(),
        )
        body: dict[str, Any] = {
            "model": self._config.model,
            "max_tokens": self._config.max_tokens,
            "system": [{"type": "text", "text": text} for text in system],
            "messages": [{"role": "user", "content": user_message}],
            "thinking": THINKING_OFF,
        }
        if self._config.prompt_cache:
            body["system"][0]["cache_control"] = {"type": "ephemeral"}
        if tools:
            body["tools"] = [dict(tool) for tool in tools]
        try:
            self._converse(run, ids, role, body, call_tool)
        except (LoopError, _ledger.LedgerError) as exc:
            exc.partial = run.result()
            raise
        return run.result()

    def _converse(
        self,
        run: _Run,
        ids: CallIds,
        role: str,
        body: dict[str, Any],
        call_tool: Callable[[str, dict[str, Any]], Any],
    ) -> None:
        for turn in range(1, self._config.max_turns + 1):
            run.turns = turn
            data, ms = self._call(run, ids, role, body, turn)
            try:
                blocks = data["content"]
                text = "".join(b["text"] for b in blocks if b.get("type") == "text")
                uses = [b for b in blocks if b.get("type") == "tool_use"]
            except (KeyError, TypeError, AttributeError):
                raise BadReply("the reply holds a malformed content block") from None
            message: dict[str, Any] = {
                "role": "assistant",
                "content": text,
                "usage": copy.deepcopy(data["usage"]),
                "duration_ms": ms,
            }
            run.messages.append(message)
            stop = data.get("stop_reason")
            if stop in FINAL_STOPS:
                if not text.strip():
                    raise ModelStopped("the final reply holds no answer text")
                return
            if stop == "max_tokens":
                raise ModelStopped(
                    f"the reply was cut at the output limit of {self._config.max_tokens} tokens"
                )
            if stop != "tool_use":
                raise ModelStopped(f"the model stopped with the reason {stop!r}")
            try:
                calls = [
                    {
                        "id": use["id"],
                        "name": use["name"],
                        "arguments": _arguments(use["input"]),
                    }
                    for use in uses
                ]
            except (KeyError, TypeError, ValueError):
                raise BadReply("a tool block has no id, no name or no JSON object input") from None
            if not calls:
                raise BadReply("the reply asks for a tool but holds no tool block")
            message["tool_calls"] = calls
            if turn == self._config.max_turns:
                raise TurnLimitExceeded(
                    f"the model still asked for tools after {turn} turns, the turn limit"
                )
            results = [self._run_tool(run, call, call_tool) for call in calls]
            body["messages"] += [
                {"role": "assistant", "content": blocks},
                {"role": "user", "content": results},
            ]

    def _run_tool(
        self,
        run: _Run,
        call: dict[str, Any],
        call_tool: Callable[[str, dict[str, Any]], Any],
    ) -> dict[str, Any]:
        start, failed = time.perf_counter(), False
        try:
            output = _output_text(call_tool(call["name"], copy.deepcopy(call["arguments"])))
        except Exception as exc:  # noqa: BLE001 - the callback is outside this module
            logger.warning("tool %s failed with %s", call["name"], type(exc).__name__)
            output, failed = self._scrub(f"{type(exc).__name__}: {exc}"), True
        run.messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": output,
                "duration_ms": round((time.perf_counter() - start) * 1000, 1),
            }
        )
        result = {"type": "tool_result", "tool_use_id": call["id"], "content": output}
        return result | {"is_error": True} if failed else result

    def _call(
        self, run: _Run, ids: CallIds, role: str, body: dict[str, Any], turn: int
    ) -> tuple[dict[str, Any], float]:
        """One model call with its retries. Return the reply and the time of the good attempt."""
        cfg = self._config
        payload = json.dumps(body, ensure_ascii=False).encode()
        estimate = len(payload)  # a token covers at least one byte, so the bytes bound the tokens
        last = "no attempt was made"
        for attempt in range(1, cfg.max_retries + 2):
            with self._ledger.reserve(
                model=cfg.model, prompt_tokens=estimate, max_tokens=cfg.max_tokens
            ) as hold:
                out = self._send(payload)
                basis, error, data, usage = self._classify(out)
                row = self._ledger.record(
                    ids,
                    hold=hold,
                    attempt=attempt,
                    role=role,
                    status=out.status,
                    basis=basis,
                    ms=out.ms,
                    usage=usage,
                    error=error,
                )
            run.attempts.append(
                AttemptRecord(turn, attempt, out.status, basis, out.ms, error, row["cost_nano"])
            )
            if data is not None:
                return data, out.ms
            if out.response is None and not out.retryable:
                raise BadReply(f"the reply could not be decoded ({error})")
            last = error or "no reply"
            retry_after: float | None = None
            if (response := out.response) is not None:
                if response.is_success:
                    raise BadReply("the reply has no valid usage or no content list")
                if response.status_code not in _RETRYABLE_STATUSES and response.status_code < 500:
                    raise RequestRejected(
                        f"HTTP {response.status_code}: {self._detail(response)}",
                        response.status_code,
                    )
                retry_after = _qa_llm._retry_after(response)
            if attempt <= cfg.max_retries:
                delay = self._delay(attempt, retry_after)
                logger.info(
                    "%s %s turn %d attempt %d failed (%s): wait %.1f s",
                    ids.persona,
                    ids.interaction,
                    turn,
                    attempt,
                    last,
                    delay,
                )
                self._sleep(delay)
        raise RetriesExhausted(f"{last} on each of {cfg.max_retries + 1} attempts")

    def _send(self, payload: bytes) -> _Outcome:
        start = time.perf_counter()
        try:
            response = self._http.post(self._url, content=payload, headers=self._headers)
        except httpx.RequestError as exc:
            ms = round((time.perf_counter() - start) * 1000, 1)
            return _Outcome(
                None,
                None,
                type(exc).__name__,
                not isinstance(exc, _NOT_SENT),
                isinstance(exc, httpx.TransportError),
                ms,
            )
        ms = round((time.perf_counter() - start) * 1000, 1)
        return _Outcome(response.status_code, response, None, True, True, ms)

    @staticmethod
    def _classify(
        out: _Outcome,
    ) -> tuple[str, str | None, dict[str, Any] | None, _ledger.Buckets | None]:
        """The ledger basis, the error text, the reply and the usage of one attempt."""
        if out.response is None:
            return (
                (_ledger.BASIS_WORST_CASE if out.sent else _ledger.BASIS_ERROR),
                out.error,
                None,
                None,
            )
        if out.response.is_error:
            billed = out.response.status_code >= 500
            basis = _ledger.BASIS_WORST_CASE if billed else _ledger.BASIS_ERROR
            return basis, f"HTTP {out.status}", None, None
        try:
            data = out.response.json()
            usage = _ledger.parse_usage(data["usage"])
            valid = usage is not None and isinstance(data["content"], list)
        except (ValueError, KeyError, TypeError):
            usage, valid = None, False
        if not valid:
            return (
                _ledger.BASIS_WORST_CASE,
                "reply without valid usage or content",
                None,
                None,
            )
        return _ledger.BASIS_USAGE, None, data, usage

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        cfg = self._config
        backoff = min(cfg.max_delay, cfg.base_delay * 2 ** (attempt - 1)) * (
            0.5 + self._rng.random() / 2
        )
        return backoff if retry_after is None else max(backoff, retry_after)

    def _detail(self, response: httpx.Response) -> str:
        try:
            detail = str(response.json()["error"]["message"])
        except (ValueError, KeyError, TypeError):
            detail = response.text
        return self._scrub(detail)[:_DETAIL_CHARS]
