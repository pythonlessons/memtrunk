"""What a pooled recall shows of a row of another member.

A shared item names the project of the request. A ``knowledgeType`` of another member stays only
when it is a known type, in the item and in each line that names the speaker. Its ``content`` shows
``~`` in place of each home folder (test_home_paths.py).
"""

from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import hooks_cli
from memtrunk_memory.ingestion import summarizer
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.retrieval import recall as recall_module
from memtrunk_memory.retrieval.shared_rows import pooled_rows
from memtrunk_memory.shared.home_paths import shorten_home
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.clock import now_iso
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.selection_scoring import KNOWLEDGE_TYPES
from tests.project_pool_support import (
    ANN,
    BOB,
    GIT,
    MINE,
    THEIRS,
    ask,
    hop,
    layout,  # noqa: F401
    leave,
    link_keys,
    saved,
    sent,
    setup,
    tool_recall,
)
from tests.test_recall_loop_scope import PROJECT, QUESTION, _row, _seed, providers  # noqa: F401

FREE = "handover list"
OWN_FREE = "my checklist"
KNOWN = "decision"
KNOWN_ONE = "known"
# The roots are parts, so that no line of this file holds the path of a home folder.
HOME = "/home"

# Each field of a shared item, with the value that the item holds. The arguments are the stored row,
# the row that recall returned and the project of the request. A new field needs a decision here.
_SHARED_FIELDS: dict[str, Callable[[SessionMemory, dict[str, Any], str], Any]] = {
    "id": lambda stored, _found, _asked: stored.id,
    "ts": lambda stored, _found, _asked: stored.ts,
    "tier": lambda stored, _found, _asked: stored.tier,
    "role": lambda stored, _found, _asked: stored.role,
    "content": lambda stored, _found, _asked: shorten_home(stored.content),
    "score": lambda _stored, found, _asked: found["score"],
    "project": lambda _stored, _found, asked: asked,
    "knowledgeType": lambda stored, _found, _asked: stored.knowledgeType,
    "sessionId": lambda _stored, _found, _asked: None,
    "shared": lambda _stored, _found, _asked: True,
}


def _labelled(marker: str, user_id: str, label: str, **over: Any) -> dict[str, Any]:
    return _row(marker, user_id=user_id, session_id=f"s-{user_id}", **over) | {
        "knowledgeType": label
    }


def _by_marker(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["content"].rsplit("zq-", 1)[1]: item for item in items}


@pytest.mark.parametrize(
    ("asked", "filed"), [(PROJECT, GIT), (GIT, PROJECT)], ids=["asks-path", "asks-git"]
)
async def test_each_field_of_a_shared_item_has_a_decision(db_session, monkeypatch, asked, filed):
    await setup(db_session, rows=False)
    await link_keys(db_session)
    await _seed(
        db_session,
        _labelled(THEIRS, ANN, KNOWN, project=filed)
        | {"content": f"{HOME}/ann/work {QUESTION} note zq-{THEIRS}"},
        _labelled(MINE, BOB, OWN_FREE, project=filed),
    )
    found: dict[int, dict[str, Any]] = {}
    real = recall_injection.recall

    async def spy(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        rows = await real(*args, **kwargs)
        found.update({row["id"]: row for row in rows})
        return rows

    monkeypatch.setattr(recall_injection, "recall", spy)

    result = await tool_recall(project=asked)

    items = _by_marker(result["items"])
    theirs_item, mine_item = items[THEIRS], items[MINE]
    async with get_memory_sessionmaker()() as session:
        stored = (
            await session.scalars(select(SessionMemory).where(SessionMemory.userId == ANN))
        ).one()
    undecided = set(theirs_item) ^ set(_SHARED_FIELDS)
    assert not undecided, f"each field of a shared item needs a decision: {sorted(undecided)}"
    for field, decided in _SHARED_FIELDS.items():
        assert theirs_item[field] == decided(stored, found[stored.id], asked), field
    assert theirs_item["content"].startswith("~/work ") and "/home/ann" in stored.content
    assert theirs_item["project"] == result["project"]
    assert (mine_item["project"], mine_item["sessionId"]) == (filed, f"s-{BOB}")
    assert (mine_item["knowledgeType"], mine_item["shared"]) == (OWN_FREE, False)
    assert f"] {OWN_FREE}: {QUESTION} note zq-{MINE}" in result["formatted"]


async def _hook_output(monkeypatch: pytest.MonkeyPatch, capsys: Any, project: str) -> str:
    """What ``memtrunk hook recall`` prints for BOB."""

    @contextlib.asynccontextmanager
    async def transport(_args: argparse.Namespace) -> AsyncIterator[Any]:
        yield hooks_cli.local_transport(BOB)

    monkeypatch.setattr(hooks_cli, "_transport", transport)
    args = argparse.Namespace(
        hook_command="recall",
        project=project,
        session_id="hook-s",
        query=QUESTION,
        url="http://memory.invalid",
        raw=True,
        user_id=BOB,
    )
    capsys.readouterr()
    await hooks_cli._run_hook(args, {})
    await recall_injection.drain_pending_writes()
    return capsys.readouterr().out


async def test_a_free_label_of_another_member_is_in_no_output(
    db_session,
    layout,  # noqa: F811
    monkeypatch,
    capsys,
):
    await setup(db_session, rows=False)
    await _seed(
        db_session,
        _labelled(THEIRS, ANN, FREE),
        _labelled(KNOWN_ONE, ANN, KNOWN),
        _labelled(MINE, BOB, OWN_FREE),
    )

    tool = await tool_recall()
    reply = await ask()
    hopped = (await hop(reply, pin=None)).rendered or ""
    hooked = await _hook_output(monkeypatch, capsys, layout)

    labels = {marker: item["knowledgeType"] for marker, item in _by_marker(tool["items"]).items()}
    assert labels == {THEIRS: None, KNOWN_ONE: KNOWN, MINE: OWN_FREE}
    outputs = {
        "tool": json.dumps(tool),
        "block": sent(reply),
        "saved": saved(),
        "hop": hopped,
        "hook": hooked,
    }
    for name, text in outputs.items():
        assert FREE not in text, name
        assert f"] user: {QUESTION} note zq-{THEIRS}" in text, name
        assert f"] {KNOWN}: {QUESTION} note zq-{KNOWN_ONE}" in text, name
        assert f"] {OWN_FREE}: {QUESTION} note zq-{MINE}" in text, name


async def test_without_a_pool_the_result_does_not_change(db_session):
    await setup(db_session, rows=False)
    await leave(BOB)
    await _seed(db_session, _labelled(MINE, BOB, OWN_FREE))

    result = await tool_recall()

    (item,) = result["items"]
    assert (item["project"], item["sessionId"]) == (PROJECT, f"s-{BOB}")
    assert (item["knowledgeType"], item["shared"]) == (OWN_FREE, False)
    assert f"] {OWN_FREE}: {QUESTION} note zq-{MINE}" in result["formatted"]


@pytest.mark.parametrize(
    ("project", "labels"),
    [(None, {MINE: OWN_FREE, THEIRS: None}), (PROJECT, {MINE: OWN_FREE})],
    ids=["every-project", "no-key-map"],
)
async def test_a_pooled_recall_without_a_key_map_applies_the_rule(db_session, project, labels):
    await setup(db_session, rows=False)
    await _seed(db_session, _labelled(THEIRS, ANN, FREE), _labelled(MINE, BOB, OWN_FREE))

    rows = await recall_module.recall(
        get_memory_sessionmaker(), user_id=[BOB, ANN], query=QUESTION, project=project
    )

    assert {marker: row["knowledgeType"] for marker, row in _by_marker(rows).items()} == labels


@pytest.mark.parametrize("step", ["_temporal_k_boost", "_session_vote_join"])
async def test_a_row_that_a_later_step_appends_gets_the_same_rule(db_session, monkeypatch, step):
    await setup(db_session)
    late = {
        "id": 999_999,
        "userId": ANN,
        "sessionId": "s-late",
        "ts": "2026-01-01T00:00:00.000Z",
        "role": "user",
        "tier": "episodic",
        "content": "zq-late",
        "project": PROJECT,
        "score": 0.0,
        "knowledgeType": FREE,
    }

    async def appended(_sm: Any, rows: list[dict[str, Any]], **_: Any) -> list[dict[str, Any]]:
        return [*rows, late]

    monkeypatch.setattr(recall_module, step, appended)
    monkeypatch.setattr(recall_module, "effective_temporal_k_boost", lambda: 1)
    monkeypatch.setattr(recall_module, "effective_session_vote", lambda: True)

    rows = await recall_module.recall(
        get_memory_sessionmaker(),
        user_id=[BOB, ANN],
        query=QUESTION,
        now=now_iso(),
        project=PROJECT,
        share_authorized_projects={BOB: [PROJECT], ANN: [PROJECT]},
    )

    assert _by_marker(rows)["late"]["knowledgeType"] is None


def test_the_label_is_removed_from_a_copy_of_the_row():
    other = {"id": 1, "userId": ANN, "knowledgeType": FREE}
    ownerless = {"id": 2, "knowledgeType": FREE}

    rows = pooled_rows([other, ownerless], user_id=[BOB, ANN], project=None, authorized=None)

    assert [row["knowledgeType"] for row in rows] == [None, None]
    assert other["knowledgeType"] == ownerless["knowledgeType"] == FREE


def test_each_type_that_the_summarizer_writes_is_a_known_type():
    assert summarizer.KNOWLEDGE_TYPES <= set(KNOWLEDGE_TYPES)


def test_an_empty_pool_has_no_caller_to_filter_by():
    assert pooled_rows([], user_id=[], project=PROJECT, authorized=None) == []
