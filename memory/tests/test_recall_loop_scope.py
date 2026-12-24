"""The rows that a recall and its evidence hop can read, over the service entry.

Each test stores real rows, runs one recall with ``execute_service_recall`` and then one hop with the
loop context of the reply, as a gateway does. The hop starts with an empty ``seen_ids``, so that it
shows every row that the context can reach.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.clients.embedder_client import reset_models_for_testing
from memtrunk_memory.injection import ledger as ledger_module
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.injection.loop_reading import execute_service_hop
from memtrunk_memory.repositories.session_memory import insert_memories
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.memory_service_wire import (
    HopServiceRequest,
    RecallServiceRequest,
    RecallServiceResponse,
)
from memtrunk_memory.shared.platform.clock import iso_after_seconds
from tests.settings_support import reset_settings_caches

USER = "u1"
PROJECT = "/work/alpha"
OTHER_PROJECT = "/work/beta"
SESSION = "session-header"
BODY_SESSION = "session-body"
OTHER_SESSION = "session-earlier"
CHILD = "agent-a"
SIBLING = "agent-b"
QUESTION = "postgres storage"
# The block preamble holds words such as "own" and "earlier", so each marker carries a prefix.
_TAG = "zq-"
AGED_SECONDS = -7200
YOUNG_SECONDS = -60
_HOP_KEYS = (
    "user_id",
    "project",
    "now",
    "question_type",
    "cross_project",
    "exclude_session_id",
    "requester_agent_id",
    "agent_scoped_readmit",
    "exclude_scope",
    "suppress_scope",
    "share_authorized_projects",
    "pool_project",
)


@pytest.fixture(autouse=True)
def providers(monkeypatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "fake")
    reset_settings_caches()
    reset_models_for_testing()
    ledger_module.reset_for_testing()
    yield
    recall_injection._reset_state()
    ledger_module.reset_for_testing()
    reset_models_for_testing()
    reset_settings_caches()


async def _configure(**knobs: Any) -> None:
    await knob_store.set_knobs(
        {
            "memoryInjectionEnabled": True,
            "memoryLoopReadingEnabled": True,
            "memoryMechanismNoteInSystem": True,
            "memoryCrossProject": False,
            "memoryLedgerEnabled": False,
            "memorySubagentRecallMode": "own",
            "memoryMaxPerSession": 0,
        }
        | knobs
    )


def _row(
    marker: str,
    *,
    session_id: str = OTHER_SESSION,
    project: str | None = PROJECT,
    age_seconds: int = YOUNG_SECONDS,
    agent_id: str | None = None,
    user_id: str = USER,
) -> dict[str, Any]:
    ts = iso_after_seconds(age_seconds)
    return {
        "sessionContentId": None,
        "userId": user_id,
        "sessionId": session_id,
        "ts": ts,
        "role": "user",
        "content": f"{QUESTION} note {_TAG}{marker}",
        "embedding": None,
        "importance": None,
        "concepts": None,
        "enrichedAt": ts,
        "project": project,
        "tier": "episodic",
        "agentId": agent_id,
        "sessionKind": "subagent" if agent_id else "interactive",
    }


async def _seed(db_session, *rows: dict[str, Any]) -> set[str]:
    """Insert *rows* and return the marker of each one."""
    await insert_memories(db_session, list(rows))
    await db_session.commit()
    return {row["content"].rsplit(_TAG, 1)[1] for row in rows}


def _found(text: str, markers: set[str]) -> set[str]:
    return {marker for marker in markers if f"{_TAG}{marker}" in text}


async def _recall(**request: Any) -> RecallServiceResponse:
    reply = await recall_injection.execute_service_recall(
        RecallServiceRequest(
            **{
                "user_id": USER,
                "project": PROJECT,
                "query_text": "",
                "attribution_session_id": SESSION,
                "messages": [{"role": "user", "content": QUESTION}],
            }
            | request
        )
    )
    await recall_injection.drain_pending_writes()
    return reply


async def _hop(reply: RecallServiceResponse, markers: set[str]) -> set[str]:
    """The markers that one hop over the loop context of *reply* returns."""
    assert reply.loop is not None
    hop = await execute_service_hop(
        HopServiceRequest.from_wire_dict(
            {"query": QUESTION} | {key: reply.loop[key] for key in _HOP_KEYS if key in reply.loop}
        )
    )
    return _found(hop.rendered or "", markers)


def _shipped(reply: RecallServiceResponse, markers: set[str]) -> set[str]:
    """The markers in the block and in the replayed ledger entries of *reply*."""
    text = (reply.block or "") + "".join(entry["text"] for entry in reply.replay)
    return _found(text, markers)


async def test_a_note_only_hop_with_no_project_reads_only_rows_with_no_project(
    db_session,
):
    await _configure()
    markers = await _seed(
        db_session,
        _row("unattributed", project=None),
        _row("alpha"),
        _row("beta", project=OTHER_PROJECT),
        _row("stranger", project=None, user_id="u2"),
    )

    reply = await _recall(project=None)

    assert reply.block is None
    assert await _hop(reply, markers) == {"unattributed"}


async def test_a_note_only_hop_with_a_project_stays_in_that_project(db_session):
    await _configure()
    markers = await _seed(
        db_session,
        _row("alpha"),
        _row("beta", project=OTHER_PROJECT),
        _row("own", session_id=SESSION),
    )

    reply = await _recall(session_id=SESSION)

    assert reply.block is None
    assert await _hop(reply, markers) == {"alpha"}


async def test_a_note_only_hop_reads_every_project_when_recall_is_cross_project(db_session):
    await _configure(memoryCrossProject=True)
    markers = await _seed(db_session, _row("alpha"), _row("beta", project=OTHER_PROJECT))

    reply = await _recall(project=None)

    assert await _hop(reply, markers) == {"alpha", "beta"}


@pytest.mark.parametrize(
    ("agent_id", "mode", "expected"),
    [
        (CHILD, "own", {"child"}),
        (None, "own", {"root"}),
        (CHILD, "seed", {"root", "child", "sibling"}),
    ],
    ids=["own-child", "root", "seed-child"],
)
async def test_a_note_only_hop_keeps_the_subagent_row_rules(db_session, agent_id, mode, expected):
    await _configure(memorySubagentRecallMode=mode)
    markers = await _seed(
        db_session,
        _row("root", session_id=SESSION, age_seconds=AGED_SECONDS),
        _row("child", session_id=SESSION, age_seconds=AGED_SECONDS, agent_id=CHILD),
        _row("sibling", session_id=SESSION, age_seconds=AGED_SECONDS, agent_id=SIBLING),
    )

    reply = await _recall(session_id=SESSION, agent_id=agent_id)

    assert await _hop(reply, markers) == expected


# One entry for each site that excludes the requesting session.
_SITES = {
    "eager": {"query_text": QUESTION},
    "eager-ledger": {"query_text": QUESTION, "pin_key": SESSION},
    "ledger-replay": {"query_text": "", "pin_key": SESSION},
    "note-only": {"query_text": ""},
}


@pytest.mark.parametrize("site", _SITES)
@pytest.mark.parametrize("body_session", [None, BODY_SESSION], ids=["header-only", "ids-differ"])
async def test_the_session_that_capture_stores_is_excluded(db_session, site, body_session):
    await _configure(memoryLedgerEnabled=True)
    markers = await _seed(db_session, _row("earlier"), _row("own", session_id=SESSION))

    reply = await _recall(session_id=body_session, **_SITES[site])

    if site.startswith("eager"):
        assert _shipped(reply, markers) == {"earlier"}
    assert await _hop(reply, markers) == {"earlier"}


async def test_the_ledger_key_of_an_own_child_still_comes_from_the_body_session(db_session):
    await _configure(memoryLedgerEnabled=True)
    await _seed(db_session, _row("earlier"))

    reply = await _recall(
        query_text=QUESTION, session_id=BODY_SESSION, pin_key=BODY_SESSION, agent_id=CHILD
    )

    assert reply.loop is not None
    assert reply.loop["ledger"]["pin_key"] == f"{BODY_SESSION}:{CHILD}"
