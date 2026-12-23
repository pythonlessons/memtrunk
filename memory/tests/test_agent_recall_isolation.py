"""Agent reports over the service, hop and MCP entries, for users with and without consent.

Authentication is on in every test, because the mirrored principal then holds the consent.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.api import ADMIN_OPERATIONS, MemoryActor, memory_admin_call
from memtrunk_memory.injection import recall_injection
from memtrunk_memory.injection.ledger_erase import RowSources
from memtrunk_memory.injection.loop_reading import execute_service_hop, run_hop
from memtrunk_memory.repositories import memory_project_share, principals
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.memory_service_wire import (
    HopServiceRequest,
    RecallServiceRequest,
    RecallServiceResponse,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import (
    OrgSnapshot,
    PrincipalSnapshot,
    ProjectStateSnapshot,
)
from tests.agent_recall_support import (
    DAY,
    MATE,
    OTHER,
    OWNER,
    PROJECT,
    QUERY,
    add,
    set_scores,
)
from tests.settings_support import enable_auth

REPORT = "agent_reported"
_TAG = "zq-"
_CONSENT = DAY.format(1)


@pytest.fixture(autouse=True)
async def knobs(recall_env: pytest.MonkeyPatch) -> None:
    enable_auth(recall_env)
    set_scores(recall_env, {})
    await _set(
        memoryInjectionEnabled=True,
        memoryLoopReadingEnabled=True,
        memoryMechanismNoteInSystem=True,
        memoryLedgerEnabled=False,
        memoryCrossProject=False,
        memoryProjectSharingEnabled=False,
        memoryMaxPerSession=0,
        memorySessionVote=False,
        memoryTemporalKBoost=0,
        memoryInblockDedupThreshold=0.0,
        memoryAbstainEnabled=False,
        memoryRecallDeadlineMs=0,
        memoryAgentReportedRecallEnabled=True,
    )


async def _set(**values: Any) -> None:
    await knob_store.set_knobs(values)


async def _principal(user: str = OWNER, *, off: tuple[str, ...] = (), **over: Any) -> None:
    fields: dict[str, Any] = dict(
        userId=user,
        enabled=True,
        approvedAt=_CONSENT,
        role="member",
        orgId=None,
        memoryEnabled=True,
        memorySelfEnabled=True,
        memoryAdminEnabled=True,
        sessionContentOptIn=True,
        captureUnattributedEnabled=False,
        agentMemoryOptInAt=_CONSENT,
        usefulnessJudgeOptInAt=None,
        usefulnessJudgeEnabledAt=None,
        usefulnessCrosscheckOptInAt=None,
        usefulnessJudgeEnabled=False,
        projects=tuple(
            ProjectStateSnapshot(project, False, True, True, False, False) for project in off
        ),
    )
    async with get_memory_sessionmaker()() as session:
        await principals.upsert_principal(session, PrincipalSnapshot(**(fields | over)))
        await session.commit()


async def _report(marker: str, **over: Any) -> int:
    return await add(f"{QUERY} {_TAG}{marker}", tier=REPORT, **over)


async def _turn(marker: str, **over: Any) -> int:
    return await add(f"{QUERY} {_TAG}{marker}", **over)


async def _recall(project: str | None = PROJECT, session: str = "now") -> RecallServiceResponse:
    response = await recall_injection.execute_service_recall(
        RecallServiceRequest(
            user_id=OWNER, project=project, query_text=QUERY, attribution_session_id=session
        )
    )
    await recall_injection.drain_pending_writes()
    return response


def _found(text: str | None) -> list[str]:
    return sorted(part.split()[0] for part in (text or "").split(_TAG)[1:])


async def _hop(loop: dict[str, Any] | None, **over: Any) -> list[str]:
    """Run a hop on *loop* that has seen no row yet. Return the markers in its text."""
    assert loop is not None
    keys = HopServiceRequest.__slots__
    fields = {key: value for key, value in loop.items() if key in keys and key != "ledger"}
    request = HopServiceRequest.from_wire_dict(fields | {"query": QUERY, "seen_ids": []} | over)
    return _found((await execute_service_hop(request)).rendered)


async def _mcp(project: str | None = PROJECT) -> list[str]:
    result = await recall_injection.execute_mcp_recall(
        user_id=OWNER, query=QUERY, project=project, session_id="now"
    )
    await recall_injection.drain_pending_writes()
    return _found(result["formatted"])


async def _seed_report_and_turn() -> None:
    await _principal()
    await _report("report")
    await _turn("turn")


async def test_a_consenting_user_gets_the_report_in_the_block_the_hop_and_mcp() -> None:
    await _seed_report_and_turn()

    response = await _recall()

    assert _found(response.block) == ["report", "turn"]
    assert "agent-reported (subagent: explorer): " in (response.block or "")
    assert response.loop is not None and response.loop["agent_reports"] is True
    assert await _hop(response.loop) == ["report", "turn"]
    assert await _mcp() == ["report", "turn"]


async def _close_setting() -> None:
    await _set(memoryAgentReportedRecallEnabled=False)


async def _close_memory() -> None:
    await _principal(memorySelfEnabled=False)


async def _close_admin_memory() -> None:
    await _principal(memoryAdminEnabled=False)


async def _close_consent() -> None:
    await _principal(agentMemoryOptInAt=None)


async def _close_self_choice() -> None:
    await _principal(memorySelf={"agent": {"state": "off", "at": DAY.format(3)}})


_GATES = [_close_setting, _close_memory, _close_admin_memory, _close_consent, _close_self_choice]
_GATE_IDS = ["setting-off", "memory-off", "memory-forbidden", "no-consent", "consent-withdrawn"]


@pytest.mark.parametrize("close", _GATES, ids=_GATE_IDS)
async def test_a_closed_gate_keeps_the_report_out_of_the_block_and_mcp(close) -> None:
    await _seed_report_and_turn()
    await close()

    response = await _recall()

    assert "report" not in _found(response.block) and "report" not in await _mcp()
    assert response.loop is None or "agent_reports" not in response.loop


@pytest.mark.parametrize("close", _GATES, ids=_GATE_IDS)
async def test_a_hop_reads_the_gate_again(close) -> None:
    await _seed_report_and_turn()
    loop = (await _recall()).loop
    await close()

    assert "report" not in await _hop(loop, agent_reports=True)


async def test_a_hop_without_the_wire_value_shows_no_report() -> None:
    await _seed_report_and_turn()
    loop = dict((await _recall()).loop or {})
    del loop["agent_reports"]

    assert await _hop(loop) == ["turn"]


@pytest.mark.parametrize("forged", ["true", 1, None])
def test_a_wire_value_that_is_no_boolean_is_rejected(forged) -> None:
    with pytest.raises(ValueError, match="agent_reports"):
        HopServiceRequest.from_wire_dict({"user_id": OWNER, "query": "q", "agent_reports": forged})


@pytest.mark.parametrize("forged", ["true", 1, None])
def test_a_reply_with_such_a_value_in_its_loop_is_rejected(forged) -> None:
    loop = {"user_id": OWNER, "max_hops": 1, "exclude_scope": {}, "agent_reports": forged}

    with pytest.raises(ValueError, match="loop"):
        RecallServiceResponse.from_wire_dict({"loop": loop})


async def test_a_consent_read_error_keeps_only_the_report_out(monkeypatch) -> None:
    await _seed_report_and_turn()
    loop = (await _recall()).loop
    warnings: list[str] = []
    monkeypatch.setattr(principals.logger, "warn", warnings.append)

    def failing(*args: Any) -> None:
        raise RuntimeError("unreadable consent")

    monkeypatch.setattr(principals, "agent_report_window", failing)

    assert _found((await _recall()).block) == ["turn"]
    assert await _mcp() == ["turn"]
    assert await _hop(loop, agent_reports=True) == ["turn"]
    assert set(warnings) == {"[memory] agent consent read failed: RuntimeError"}


async def test_a_principal_read_error_closes_all_memory(monkeypatch) -> None:
    await _seed_report_and_turn()

    async def failing(*args: Any) -> None:
        raise RuntimeError("unreadable principal")

    monkeypatch.setattr(principals, "get_principal", failing)

    assert (await _recall()).block is None
    assert await _mcp() == []


async def test_a_report_from_before_the_consent_stays_out() -> None:
    await _principal(agentMemoryOptInAt=DAY.format(5))
    await _report("old", ts=DAY.format(4))
    await _report("new", ts=DAY.format(6))

    assert _found((await _recall()).block) == ["new"]
    assert await _mcp() == ["new"]


async def test_a_teammate_report_in_a_share_pool_stays_out() -> None:
    await _set(memoryProjectSharingEnabled=True)
    for user in (OWNER, MATE):
        await _principal(user, orgId="org-1")
    async with get_memory_sessionmaker()() as session:
        await principals.upsert_org(session, OrgSnapshot("org-1", True, True, {}))
        for user in (OWNER, MATE):
            await memory_project_share.join(session, PROJECT, user)
        await session.commit()
    await _report("own")
    await _report("mate-report", user=MATE)
    await _turn("mate-turn", user=MATE)

    response = await _recall()

    assert _found(response.block) == ["mate-turn", "own"]
    assert response.loop is not None and MATE in response.loop["user_id"]
    assert await _hop(response.loop) == ["mate-turn", "own"]
    assert await _mcp() == ["mate-turn", "own"]


async def test_the_report_of_another_user_stays_out_of_a_forged_hop() -> None:
    await _seed_report_and_turn()
    await _principal(MATE)
    await _report("mate-report", user=MATE)
    loop = (await _recall()).loop

    forged = await _hop(loop, user_id=[OWNER, MATE], project=None, cross_project=True)

    assert forged == ["report", "turn"]
    assert "mate-report" not in _found((await _recall()).block)


async def test_the_report_of_another_project_stays_out() -> None:
    await _seed_report_and_turn()
    await _report("beta", project=OTHER)

    response = await _recall()

    assert _found(response.block) == ["report", "turn"]
    assert await _hop(response.loop) == ["report", "turn"]
    assert await _mcp() == ["report", "turn"]


async def test_a_switched_off_project_stays_off() -> None:
    await _principal(off=(OTHER,))
    await _report("report")
    await _report("beta", project=OTHER)
    await _set(memoryCrossProject=True)

    response = await _recall()

    assert _found(response.block) == ["report"]
    assert await _hop(response.loop) == ["report"]
    assert await _mcp() == ["report"]


async def test_a_typed_report_with_no_project_stays_out_of_a_project() -> None:
    await _seed_report_and_turn()
    await _report("stray", project=None, kind="constraint")

    response = await _recall()

    assert _found(response.block) == ["report", "turn"]
    assert await _hop(response.loop) == ["report", "turn"]


async def test_a_report_of_the_requesting_session_stays_out() -> None:
    await _seed_report_and_turn()
    await _report("this-session", session="now")

    response = await _recall()

    assert _found(response.block) == ["report", "turn"]
    assert await _hop(response.loop) == ["report", "turn"]
    assert await _mcp() == ["report", "turn"]


async def test_a_replayed_wire_loop_keeps_the_false_default() -> None:
    await _seed_report_and_turn()
    await _set(memoryAgentReportedRecallEnabled=False)
    loop = (await _recall()).loop
    await _set(memoryAgentReportedRecallEnabled=True)

    assert loop is not None and "agent_reports" not in loop
    assert await _hop(loop) == ["turn"]


@pytest.mark.parametrize("enabled", [True, False])
async def test_the_fingerprint_names_reports_only_when_they_take_part(monkeypatch, enabled) -> None:
    await _seed_report_and_turn()
    await _set(
        memoryAgentReportedRecallEnabled=enabled,
        memoryAgentReportedRecallWeight=0.5,
        memoryAgentReportedMinScore=0.25,
    )
    seen: list[str] = []

    async def record(*args: Any, **kwargs: Any) -> int:
        seen.append(kwargs["config_fingerprint"])
        return 1

    monkeypatch.setattr(recall_injection.injection_event, "record", record)
    await _recall()
    await _mcp()

    base = recall_mod.effective_recall_config_fingerprint()
    suffix = ";agentReports=0.5,0.25" if enabled else ""
    assert len(seen) == 2
    assert all(value.startswith(f"{base}{suffix};maxChars=") for value in seen)
    assert "agentReports" not in base


@pytest.mark.parametrize("tiers", [None, "agent_reported,episodic"])
async def test_the_admin_recall_never_shows_a_report(tiers) -> None:
    await _seed_report_and_turn()
    actor = MemoryActor(
        user_id=OWNER,
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )
    assert "reads.recall" in ADMIN_OPERATIONS

    result = await memory_admin_call(
        "reads.recall", actor, query={"userId": OWNER, "query": QUERY, "tiers": tiers}
    )

    assert _found(" ".join(row["content"] for row in result.body["rows"])) == ["turn"]


@pytest.mark.parametrize(("asked", "expected"), [(False, ["turn"]), (True, ["report", "turn"])])
async def test_a_hop_in_the_process_follows_the_same_rule(asked, expected) -> None:
    await _seed_report_and_turn()

    async def hop() -> list[str]:
        return _found(
            await run_hop(
                get_memory_sessionmaker(),
                user_id=OWNER,
                query=QUERY,
                project=PROJECT,
                now=None,
                seen_ids=set(),
                agent_reports=asked,
                sources=RowSources(),
            )
        )

    assert await hop() == expected
    await _set(memoryAgentReportedRecallEnabled=False)
    assert await hop() == ["turn"]
    await _set(memoryAgentReportedRecallEnabled=True)
    await _principal(agentMemoryOptInAt=None)
    assert await hop() == ["turn"]


def test_a_hop_request_sends_the_value_only_when_it_is_true() -> None:
    plain = HopServiceRequest(user_id=OWNER, query="q")
    asking = HopServiceRequest(user_id=OWNER, query="q", agent_reports=True)

    assert "agent_reports" not in plain.to_wire_dict()
    assert asking.to_wire_dict()["agent_reports"] is True
    assert HopServiceRequest.from_wire_dict(plain.to_wire_dict()).agent_reports is False
