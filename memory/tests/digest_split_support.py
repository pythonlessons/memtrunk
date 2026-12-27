"""A stand-in for the model behind ``ApiSummarizer``, for the tests of the split of a cut chunk.

``StandIn`` replaces ``_post_once``, so each request of the summarizer reaches it and no test opens
a socket. By default it writes one fact for each ``claim-<n>`` mark in the session text of the
prompt, and it cuts its answer when the marks do not fit in the asked output.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from memtrunk_memory.ingestion import summarizer
from memtrunk_memory.ingestion.spend_meter import current_spend_meter
from memtrunk_memory.ingestion.summarizer import ApiSummarizer, SummarizerTransientError

MARK = re.compile(r"claim-(\d+)")
_CONTEXT = re.compile(r"<earlier_context>\n(.*?)\n</earlier_context>", re.DOTALL)
OPEN = "<digest><title>Billing</title><summary>The user talked about the billing service."
HEAD = f"{OPEN}</summary>"


def session_text(prompt: str) -> str:
    """The part of *prompt* that the model must digest."""
    return prompt.split("Digest this session:\n\n", 1)[1]


def context_of(prompt: str) -> str:
    return match[1] if (match := _CONTEXT.search(prompt)) else ""


def fact(number: str) -> str:
    return f'<fact type="fact">The value claim-{number} is recorded.</fact>'


def whole(prompt: str) -> str:
    facts = "".join(fact(number) for number in MARK.findall(session_text(prompt)))
    return f"{HEAD}{facts}</digest>"


def cut(prompt: str, facts: int = 0) -> str:
    """A cut answer: a complete summary, *facts* complete facts, a part of one more, no root
    end."""
    marks = MARK.findall(session_text(prompt))[:facts]
    return HEAD + "".join(map(fact, marks)) + '<fact type="fact">The value cla'


@dataclass
class Request:
    system: str
    prompt: str
    max_tokens: int

    @property
    def strict(self) -> bool:
        return summarizer._DIGEST_STRICTER_SUFFIX in self.system


Reply = Callable[[Request], tuple[str, bool]]


def fits(capacity: int) -> Reply:
    """Cut the answer when the session text holds more than *capacity* marks."""

    def reply(request: Request) -> tuple[str, bool]:
        if len(MARK.findall(session_text(request.prompt))) > capacity:
            return cut(request.prompt, capacity), True
        return whole(request.prompt), False

    return reply


def slow(tokens_per_second: int = 100, time_limit: int = 60) -> Reply:
    """A model that writes 1,000 tokens for each mark. A request whose answer it cannot write in
    *time_limit* ends with a timeout. No test waits."""

    def reply(request: Request) -> tuple[str, bool]:
        needed = 200 + 1000 * len(MARK.findall(session_text(request.prompt)))
        if min(needed, request.max_tokens) / tokens_per_second > time_limit:
            raise SummarizerTransientError("summarizer request timed out", status=None)
        if needed > request.max_tokens:
            return cut(request.prompt), True
        return whole(request.prompt), False

    return reply


def always_cut_invalid(request: Request) -> tuple[str, bool]:
    return "<digest><title>Billing</title><summary>The us", True


@dataclass
class StandIn:
    reply: Reply = field(default_factory=lambda: fits(4))
    requests: list[Request] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    async def post(
        self, client: Any, base: str, key: str, model: str, system: str, prompt: str,
        max_tokens: int, *args: Any, **kwargs: Any
    ) -> tuple[str, bool]:  # fmt: skip
        # A real request counts on the spend meter of its caller.
        if (meter := current_spend_meter()) is not None:
            meter.begin_attempt()
        request = Request(system, prompt, max_tokens)
        self.requests.append(request)
        self.events.append("request")
        return self.reply(request)

    async def progress(self, phase: str) -> None:
        self.events.append(phase)


def model_of(monkeypatch: pytest.MonkeyPatch, stand_in: StandIn) -> ApiSummarizer:
    model = ApiSummarizer(base_url="http://model.invalid", api_key="k", model="m")
    monkeypatch.setattr(model, "_post_once", stand_in.post)
    return model


def turns(count: int, chars: int, *, first: int = 1) -> list[dict[str, Any]]:
    """*count* turns of about *chars* characters, each with one mark at its start."""
    return [
        {
            "id": n,
            "ts": f"2026-01-01T00:{n:02d}:00.000Z",
            "role": "user",
            "content": f"claim-{n} " + "billing " * (chars // 8),
        }
        for n in range(first, first + count)
    ]
