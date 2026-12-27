"""A person whose memory a test turns off, and the model transports of the send gate tests.

The model calls go through a real ``ApiSummarizer`` over ``httpx.MockTransport``, and the
embeddings through the real router over the same kind of transport. A fake summarizer or a fake
embedder sends no request, so it never reaches the gate.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
from sqlalchemy import select, update

from memtrunk_memory.clients import embedder_router
from memtrunk_memory.clients.embedder_client import FakeEmbedder
from memtrunk_memory.clients.embedder_endpoints import EmbedderEndpointConfig, _set_effective_model
from memtrunk_memory.ingestion import adjudicator, consolidation
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared.extensions import MemoryExtension
from memtrunk_memory.shared.models import (
    VECTOR_DIM,
    ConsolidationJob,
    MemoryPrincipal,
    SessionMemory,
)
from tests.erase_race_support import TS, USER, Sessionmaker, allow_deep
from tests.settings_support import reset_settings_caches
from tests.test_failed_digest_spend import Reply, model, stored_spend

MODEL = "stub-embedder"


async def add_person(sm: Sessionmaker, monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn sign-in on, mirror the user with memory on, and turn Deep memory on for the project."""
    monkeypatch.setenv("AUTH_ENABLED", "true")
    reset_settings_caches()
    async with sm() as session, session.begin():
        session.add(
            MemoryPrincipal(
                userId=USER,
                enabled=True,
                memoryEnabled=True,
                memoryAdminEnabled=True,
                memorySelfEnabled=True,
                syncedAt=TS,
            )
        )
    await allow_deep(sm)


async def switch_memory(sm: Sessionmaker, *, on: bool) -> None:
    async with sm() as session, session.begin():
        await session.execute(
            update(MemoryPrincipal)
            .where(MemoryPrincipal.userId == USER)
            .values(memorySelfEnabled=on)
        )


def after_off(sm: Sessionmaker, reply: Reply) -> Reply:
    """*reply*, sent after memory went off during the request."""

    async def turned_off() -> httpx.Response:
        await switch_memory(sm, on=False)
        return await reply()

    return turned_off


def cut_short(text: str, cost: float) -> Reply:
    """A reply that the output limit cut."""

    async def reply() -> httpx.Response:
        usage = {"input_tokens": 12, "output_tokens": 30, "cost": cost}
        body = {"stop_reason": "max_tokens", "content": [{"type": "text", "text": text}]}
        return httpx.Response(200, json=body | {"type": "message", "usage": usage})

    return reply


def register_label_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``dedup_labels`` hook that sends one model request."""

    async def label(_session: Any, _batch: Any) -> None:
        await model().complete_adjudication("Label the pairs.", "stored text", max_tokens=32)

    monkeypatch.delenv(extensions.ENV_VAR, raising=False)
    monkeypatch.setattr(extensions, "_registered", [MemoryExtension(dedup_labels=label)])


def serve_both(monkeypatch: pytest.MonkeyPatch, *tasks: str) -> None:
    """Give *tasks* a second model candidate, so a failed request has a failover."""
    candidates, real = [model(), model()], consolidation.resolve_summarizer_for_user

    async def resolve(sm: Any, user_id: str, task: str, **kwargs: Any) -> list[Any]:
        return candidates if task in tasks else await real(sm, user_id, task, **kwargs)

    monkeypatch.setattr(consolidation, "resolve_summarizer_for_user", resolve)
    monkeypatch.setattr(adjudicator, "resolve_summarizer_for_user", resolve)


class Embedders:
    """The router over its endpoints. ``requests`` holds the (url, texts) of each request."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.requests: list[tuple[str, list[str]]] = []
        self.loop = asyncio.get_running_loop()
        # Runs during a request, on the loop. A status other than 200 fails that request.
        self.on_request: Callable[[list[str]], Awaitable[int]] | None = None
        monkeypatch.setattr(embedder_router, "_endpoint_believed_healthy", lambda _url: True)
        monkeypatch.setattr(embedder_router, "_weighted_choice", lambda found, _w: found[0])
        urls = [f"http://embed{number}.test" for number in range(2)]
        self.router = embedder_router.RouterEmbedder([EmbedderEndpointConfig(url) for url in urls])
        for index, url in enumerate(urls):
            client = self.router._pool._client(index)
            client._client = httpx.Client(base_url=url, transport=httpx.MockTransport(self._answer))
        monkeypatch.setattr(consolidation, "get_embedder", lambda: self.router)
        # A probe names the model before the first request. With no name, no lookup embeds.
        _set_effective_model(MODEL)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["texts"]
        self.requests.append((request.url.host, texts))
        status = 200
        if self.on_request is not None:
            hook = self.on_request(texts)
            status = asyncio.run_coroutine_threadsafe(hook, self.loop).result(5)
        vectors = FakeEmbedder(VECTOR_DIM).embed_documents(texts)
        return httpx.Response(status, json={"model": MODEL, "embeddings": vectors})


async def job_row(sm: Sessionmaker) -> tuple[str, str | None, int]:
    """The status, the release reason and the failed attempts of the one job."""
    async with sm() as session:
        job = (await session.scalars(select(ConsolidationJob))).one()
    return job.status, job.lastDeferReason, job.attempts


async def cost(sm: Sessionmaker) -> float | None:
    """The stored spend of the user today, or None with no charge."""
    return None if (spend := await stored_spend(sm)) is None else spend[0]


async def derived(sm: Sessionmaker) -> list[str]:
    """The roles of the rows that a job wrote."""
    async with sm() as session:
        statement = select(SessionMemory.role).where(
            SessionMemory.role.in_(("summary", "fact", "procedure"))
        )
        return sorted(await session.scalars(statement))
