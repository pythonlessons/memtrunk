"""The secrets, models and helpers of the tests that check derived rows for secrets.

The secrets come from a seeded generator, so this file holds no secret shape. A test module
imports the fixtures ``sm``, ``embedded`` and ``adjudicated`` from here.
"""

from __future__ import annotations

import random
import string
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, update

from memtrunk_memory import api, hooks_cli
from memtrunk_memory.clients.embedder_client import FakeEmbedder
from memtrunk_memory.ingestion import consolidation, summarizer
from memtrunk_memory.shared.models import MemoryEntity, MemoryRelation, SessionMemory
from memtrunk_memory.shared.platform.engine import (
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
)
from tests.erase_race_support import (
    PROJECT,
    TS,
    USER,
    Sessionmaker,
    add_row,
    configure,
    leaks,
)

_RNG = random.Random(20261224)


def _pick(alphabet: str, length: int) -> str:
    return "".join(_RNG.choice(alphabet) for _ in range(length))


def _mixed(length: int, *classes: str) -> str:
    """A value that holds each class at least once."""
    head = [_RNG.choice(group) for group in classes]
    return "".join(head) + _pick("".join(classes), length - len(head))


_LOWER, _UPPER, _DIGITS = string.ascii_lowercase, string.ascii_uppercase, string.digits
AKIA = "AK" + "IA" + _pick(_UPPER + _DIGITS, 16)
ASIA = "AS" + "IA" + _pick(_UPPER + _DIGITS, 16)
JWT = ".".join(("ey" + "J" + _pick(_LOWER, 20), _pick(_LOWER, 30), _pick(_UPPER, 30)))
UNQUOTED = [_mixed(8, _LOWER, _UPPER, _DIGITS) for _ in range(2)]
QUOTED = [_mixed(9, _LOWER, _DIGITS) for _ in range(2)]
SHORT = _mixed(9, _LOWER, _UPPER, _DIGITS)
KV_FORM = f"DB_PASSWORD={'!'.join(UNQUOTED)}"
QUOTED_FORM = f'client_secret="{"!".join(QUOTED)}"'
SHORT_FORM = f"token={SHORT}"
# The tokenizer of the concepts splits a value at its symbols, so each part is a marker.
MARKERS = [m.lower() for m in (AKIA, ASIA, *JWT.split("."), *UNQUOTED, *QUOTED, SHORT)]

SENTENCES = [
    f"The staging deploy of the billing service signs each request with {AKIA} today.",
    f"A temporary session of the importer worker reads the archive bucket through {ASIA} now.",
    f"The gateway health probe of the search cluster sends {JWT} as its login ticket.",
    f"Operators of the reporting database export {KV_FORM} before they run the nightly job.",
    f"The mail relay configuration file on the build host holds {QUOTED_FORM} for letters.",
    f"The desktop client of the support team starts with {SHORT_FORM} when it opens a chat.",
]
ALL_FORMS = " ".join(SENTENCES)


def _leaked(texts: Sequence[str]) -> list[str]:
    joined = "\n".join(texts).lower()
    return [marker for marker in MARKERS if marker in joined]


async def _assert_no_column_leaks(sm: Sessionmaker) -> None:
    assert {m: found for m in MARKERS if (found := await leaks(sm, m))} == {}


@pytest_asyncio.fixture
async def sm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Sessionmaker]:
    url = f"sqlite+aiosqlite:///{tmp_path / 'scrub.db'}"
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("MEMORY_DATABASE_URL", url)
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", url)
    configure(monkeypatch)
    reset_memory_engine_for_testing()
    async with hooks_cli.local_memory():
        await api.set_memory_settings({"consolidationMaxRequestsPerMinute": 0.0})
        yield get_memory_sessionmaker()


@pytest.fixture
def embedded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each text that the embedder gets."""
    seen: list[str] = []
    real = FakeEmbedder.embed_documents

    def record(self: FakeEmbedder, texts: list[str]) -> list[list[float]]:
        seen.extend(texts)
        return real(self, texts)

    monkeypatch.setattr(FakeEmbedder, "embed_documents", record)
    return seen


@pytest.fixture
def adjudicated(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each prompt that the adjudicator gets."""
    seen: list[str] = []
    real = summarizer.FakeSummarizer.complete_adjudication

    async def record(self: Any, system: str, prompt: str, *, max_tokens: int) -> str:
        seen.append(prompt)
        return await real(self, system, prompt, max_tokens=max_tokens)

    monkeypatch.setattr(summarizer.FakeSummarizer, "complete_adjudication", record)
    return seen


class ReplyModel(summarizer.ApiSummarizer):
    """The real prompt builder and reply parser over a transport that gives a fixed reply."""

    def __init__(self, reply: str = "", lines: Sequence[str] = ()) -> None:
        super().__init__()
        self.reply, self.lines, self.prompts = reply, list(lines), []

    async def _complete(self, system: str, prompt: str, **_: Any) -> str:
        self.prompts.append(prompt)
        return "\n".join(self.lines) if system.startswith("Extract ") else self.reply

    async def complete_single_attempt(self, system: str, prompt: str, **_: Any) -> str:
        self.prompts.append(prompt)
        return self.reply


class ParsedModel(ReplyModel):
    """A summarizer that returns a digest dict, so the reply parser does not run."""

    def __init__(self, digest: dict[str, Any], rollup: str = "") -> None:
        super().__init__()
        self.digest, self.rollup = digest, rollup

    async def digest_session(self, turns: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        return summarizer._empty_digest() | self.digest

    async def summarize_session(self, turns: list[dict[str, Any]]) -> str:
        return self.rollup


ENTITIES = [
    (AKIA, "tool"),
    (f"jwt {JWT}", "concept"),
    ("billing service", SHORT_FORM),
    ("gateway", "concept"),
]
RELATIONS = [
    (AKIA, "billing service", "uses"),
    ("billing service", "gateway", AKIA),
    ("billing service", f"jwt {JWT}", "holds"),
]


def _digest(
    *,
    title: str = "Deploy notes",
    summary: str = "The user worked on the deploy of the billing service.",
    facts: Sequence[str] = (),
    decisions: Sequence[str] = (),
    procedures: Sequence[str] = (),
    entities: Sequence[tuple[str, str]] = (),
    relations: Sequence[tuple[str, str, str]] = (),
) -> dict[str, Any]:
    return {
        "title": title,
        "summary": summary,
        "key_decisions": list(decisions),
        "facts": [{"text": text, "type": "setup"} for text in facts],
        "procedures": list(procedures),
        "entities": [{"name": name, "type": kind} for name, kind in entities],
        "relations": [{"source": s, "target": t, "type": k} for s, t, k in relations],
    }


def _xml(digest: dict[str, Any]) -> str:
    return "".join(
        (
            f"<digest><title>{digest['title']}</title><summary>{digest['summary']}</summary>",
            *(f"<decision>{text}</decision>" for text in digest["key_decisions"]),
            *(f'<fact type="setup">{fact["text"]}</fact>' for fact in digest["facts"]),
            *(f"<procedure>{text}</procedure>" for text in digest["procedures"]),
            *(f'<entity name="{e["name"]}" type="{e["type"]}"/>' for e in digest["entities"]),
            *(
                f'<relation source="{r["source"]}" target="{r["target"]}" type="{r["type"]}"/>'
                for r in digest["relations"]
            ),
            "</digest>",
        )
    )


FULL_DIGEST = _digest(
    title=f"Deploy with {SHORT_FORM}",
    summary=ALL_FORMS,
    facts=SENTENCES,
    decisions=[f"The team decided to keep this rule. {s}" for s in SENTENCES],
    procedures=[f"Before a release, repeat this step. {s}" for s in SENTENCES],
    entities=ENTITIES,
    relations=RELATIONS,
)


async def _by_role(sm: Sessionmaker) -> dict[str, list[str]]:
    async with sm() as session:
        rows = list(await session.scalars(select(SessionMemory).order_by(SessionMemory.id)))
    found: dict[str, list[str]] = {}
    for row in rows:
        found.setdefault(row.role, []).append(row.content)
    return found


async def _graph(sm: Sessionmaker) -> tuple[set[str], set[tuple[str, str, str]]]:
    async with sm() as session:
        names = {e.id: e.name for e in await session.scalars(select(MemoryEntity))}
        relations = list(await session.scalars(select(MemoryRelation)))
    return set(names.values()), {
        (names[r.sourceEntityId], names[r.targetEntityId], r.relationType) for r in relations
    }


async def _clean_turn(sm: Sessionmaker, content: str = "Deploy the billing service.") -> int:
    return await add_row(sm, role="user", tier="working", content=content)


async def _drop(sm: Sessionmaker, *ids: int) -> None:
    """Delete the seeded rows. An old row keeps its text, so the column check leaves it out."""
    async with sm() as session, session.begin():
        await session.execute(delete(SessionMemory).where(SessionMemory.id.in_(ids)))


async def _seed_old_fact(sm: Sessionmaker, shown: str, stored: str) -> list[int]:
    """A fact of one session through the real ingest path, after its source digest. Then its text
    becomes *stored*, as a row from before this change can hold it. Return both ids."""
    digest_id = await add_row(sm, content="A digest of one session.", consolidatedAt=TS)
    await consolidation.ingest_facts(
        sm,
        user_id=USER,
        facts=[{"text": shown, "type": "fact"}],
        source_ids=[digest_id],
        event_ts=TS,
        project=PROJECT,
    )
    async with sm() as session, session.begin():
        fact_id = (
            await session.execute(
                update(SessionMemory)
                .where(SessionMemory.content == shown)
                .values(content=stored)
                .returning(SessionMemory.id)
            )
        ).scalar_one()
    return [digest_id, fact_id]


async def _always() -> bool:
    return True
