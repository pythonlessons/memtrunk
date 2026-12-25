"""Scenarios of a recall for a directory that is linked to a git key. The SQLite and PostgreSQL tests
share them.

BOB reads and ANN is the other member of the pool of PROJECT (project_pool_support.py). Start each
scenario after ``setup``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from memtrunk_memory import api
from memtrunk_memory.injection.live_sessions import (
    build_live_sessions_deadlined,
    execute_service_live_sessions,
)
from memtrunk_memory.repositories import memory_project_share
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.live_session_facts import ActivityGroup, SiblingFacts
from memtrunk_memory.shared.memory_service_wire import LiveSessionsServiceRequest
from memtrunk_memory.shared.platform.clock import iso_after_seconds
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import ProjectStateSnapshot
from memtrunk_memory.shared.runtime_config import get_settings
from tests.project_pool_support import (
    ANN,
    BOB,
    GIT,
    LINKS,
    ORG,
    ask,
    hop,
    mine,
    sent,
    theirs,
    tool_recall,
    tool_text,
    write_principal,
)
from tests.test_recall_loop_scope import PROJECT, _found, _row, _seed

SUB, OPEN, BETA, ABOVE = f"{PROJECT}/sub", "/work/open", "/work/beta", "/work"
_MARKERS = {"mine", "theirs", "sub", "git", "beta", "open"}


async def switches(
    user_id: str,
    *,
    off: tuple[str, ...] = (),
    on: tuple[str, ...] = (),
    links: dict[str, str] = LINKS,
) -> None:
    """Store the links of *user_id* and their recall switches."""
    projects = tuple(
        ProjectStateSnapshot(key, key in on, key in off, True, False, False) for key in off + on
    )
    await write_principal(user_id, links=links, projects=projects)


async def _add_rows(*rows: dict[str, Any]) -> None:
    async with get_memory_sessionmaker()() as db:
        await _seed(db, *rows)


def _sub_row() -> dict[str, Any]:
    return _row("sub", user_id=BOB, session_id="s-sub", project=SUB)


def shown(text: str) -> set[str]:
    return _found(text, _MARKERS)


async def git_key_off_stops_each_recall(project: str) -> None:
    """The recalled block, a saved block, a side request, the copy to a subagent and
    ``memory_recall``."""
    await knob_store.set_knobs({"memorySubagentRecallMode": "seed"})
    await _add_rows(_sub_row())
    await switches(BOB)
    own = "mine" if project == PROJECT else "sub"
    child = {"parent_pin_key": "pin", "agent_id": "agent-x", "project": project}
    assert own in shown(sent(await ask(project=project)))
    assert own in shown(sent(await ask(project=project, later=True)))
    assert own in shown(sent(await ask(project=project, later=True, is_side_request=True)))
    assert own in shown(sent(await ask(pin="child-before", **child)))
    assert own in shown(tool_text(await tool_recall(project=project)))

    await switches(BOB, off=(GIT,))

    replies = [
        await ask(project=project, later=True),
        await ask(project=project, later=True, is_side_request=True),
        await ask(pin="child", **child),
        await ask(pin="fresh", project=project),
    ]
    assert [sent(reply) for reply in replies] == ["", "", "", ""]
    result = await tool_recall(project=project)
    assert (result["scopeBlocked"], tool_text(result)) == (True, "")


async def linked_rows_stay_out_of_a_search_of_all_projects() -> None:
    """The row filter of a recall, of its hop and of ``memory_recall``."""
    await knob_store.set_knobs({"memoryCrossProject": True})
    await _add_rows(
        _sub_row(),
        _row("git", user_id=BOB, session_id="s-git", project=GIT),
        _row("beta", user_id=BOB, session_id="s-beta", project=BETA),
    )
    await switches(BOB)
    assert shown(sent(await ask(pin="before", project=BETA))) >= {"mine", "sub", "git", "beta"}

    await switches(BOB, off=(GIT,))
    reply = await ask(project=BETA)

    assert shown(sent(reply)) == {"beta"}
    assert shown((await hop(reply)).rendered or "") == {"beta"}
    assert shown(tool_text(await tool_recall(project=BETA))) == {"beta"}


# The OFF keys, the ON keys, the project of the request, and whether recall runs.
NEARER = [
    ((GIT,), (PROJECT,), PROJECT, True),
    ((GIT,), (PROJECT,), SUB, True),
    ((GIT,), (SUB,), SUB, True),
    ((GIT,), (ABOVE,), SUB, False),
    ((PROJECT,), (GIT,), PROJECT, False),
    ((PROJECT,), (GIT,), SUB, False),
    ((ABOVE,), (GIT,), PROJECT, False),
    ((ABOVE,), (GIT,), SUB, False),
]


async def the_nearer_setting_decides(
    off: tuple[str, ...], on: tuple[str, ...], project: str, runs: bool
) -> None:
    await _add_rows(_sub_row())
    await switches(BOB, off=off, on=on)

    reply = await ask(project=project)
    result = await tool_recall(project=project)

    assert bool(shown(sent(reply))) is runs
    assert result["scopeBlocked"] is not runs and bool(tool_text(result)) is runs


async def a_member_with_the_git_key_off_is_not_pooled() -> None:
    """A fresh recall, the saved block, a side request, a hop and ``memory_recall``."""
    await switches(ANN)
    first = await ask()
    assert theirs(sent(first))
    assert theirs(sent(await ask(later=True, is_side_request=True)))
    assert theirs((await hop(first, pin=None)).rendered or "")

    await switches(ANN, off=(GIT,))

    assert not theirs(sent(await ask(later=True, is_side_request=True)))
    rendered = (await hop(first, pin=None)).rendered or ""
    assert mine(rendered) and not theirs(rendered)
    later = sent(await ask(later=True))
    assert mine(later) and not theirs(later)
    reply = await ask(pin="fresh")
    assert mine(sent(reply)) and not theirs(sent(reply))
    assert reply.loop is not None and reply.loop["user_id"] == BOB
    assert not theirs(tool_text(await tool_recall()))


async def a_member_shares_only_the_linked_directory_with_its_own_setting() -> None:
    """The member turns the git key off and keeps one of its directories on."""
    async with get_memory_sessionmaker()() as db:
        for user_id in (ANN, BOB):
            await memory_project_share.join(db, OPEN, user_id)
        await db.commit()
    await _add_rows(_row("open", user_id=ANN, session_id="s-open", project=OPEN))
    links = {OPEN: GIT, PROJECT: GIT}
    await switches(ANN, links=links)
    before = await ask(pin="before", project=OPEN)
    assert shown(sent(before)) >= {"open", "theirs"}

    await switches(ANN, off=(GIT,), on=(OPEN,), links=links)
    reply = await ask(project=OPEN)

    assert shown(sent(reply)) == {"open"}
    assert shown((await hop(reply)).rendered or "") == {"open"}
    assert shown(tool_text(await tool_recall(project=OPEN))) == {"open"}


async def a_reader_with_the_git_key_off_shares_nothing_of_the_directory() -> None:
    await switches(BOB)
    assert mine(sent(await ask(ANN, pin="before")))

    await switches(BOB, off=(GIT,))
    reply = await ask(ANN, pin="ann")

    assert theirs(sent(reply)) and not mine(sent(reply))
    assert sent(await ask()) == ""


async def a_hop_reads_a_later_switch_as_for_a_plain_key(key: str, whose: str) -> None:
    """A hop takes the switches of the reader from its recall, and it reads those of a member
    again. A linked key behaves as the key of the project does."""
    await switches(ANN)
    await switches(BOB)
    reply = await ask()
    assert shown(sent(reply)) == {"mine", "theirs"}

    await switches(ANN if whose == "member" else BOB, off=(key,))
    result = await hop(reply)

    wanted = {"mine", "theirs"} if whose == "reader" else {"mine"}
    assert shown(result.rendered or "") == wanted


async def _tool(name: str, *, user_id: str = BOB, **arguments: Any) -> dict[str, Any]:
    actor = api.MemoryActor(
        user_id=user_id,
        role="member",
        org_id=ORG,
        auth_enabled=get_settings().auth_enabled,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )
    result = await api.memory_admin_call(f"mcp.{name}", actor, body={"arguments": arguments})
    return result.body["structuredContent"]


async def the_memory_tools_read_the_same_switch(project: str) -> None:
    await switches(BOB)
    assert "scopeBlocked" not in await _tool("entities", project=project)
    assert "scopeBlocked" not in await _tool("graph", project=project, entity="x")
    assert (await _tool("status", project=project))["projectInjectEnabled"] is True

    await switches(BOB, off=(GIT,))

    assert (await _tool("entities", project=project))["scopeBlocked"] is True
    assert (await _tool("graph", project=project, entity="x"))["scopeBlocked"] is True
    assert (await _tool("status", project=project))["projectInjectEnabled"] is False


def _directory_sessions() -> list[SiblingFacts]:
    """One other session in the linked directory and one in its subfolder."""
    return [
        SiblingFacts(
            session_id=name,
            groups=(ActivityGroup(project, iso_after_seconds(-60)),),
            focus=(),
            workspace=None,
        )
        for name, project in (("linked-0", PROJECT), ("linked-1", SUB))
    ]


async def live_sessions_leave_out_a_linked_directory() -> None:
    await knob_store.set_knobs({"memoryLiveSessionsEnabled": True})
    facts = _directory_sessions()

    async def supplied(*_: str) -> list[SiblingFacts]:
        return facts

    async def block() -> str:
        state = SimpleNamespace(proxy_memory_enabled=True, proxy_user_id=BOB)
        return (
            await build_live_sessions_deadlined(
                SimpleNamespace(state=state),
                BOB,
                "session-new",
                BETA,
                deadline_ms=0,
                capture_unattributed_enabled=True,
                facts_provider=supplied,
            )
            or ""
        )

    await switches(BOB)
    assert "linked-0" in await block() and "linked-1" in await block()

    await switches(BOB, off=(GIT,))

    assert await block() == ""


async def a_link_added_or_removed_counts_from_the_next_request() -> None:
    """The git key is off the whole time. Only the link changes, after a scope was loaded."""
    await knob_store.set_knobs({"memoryLiveSessionsEnabled": True})

    async def listed(inject_scope: dict[str, list[str]] | None) -> str:
        """The live sessions block with the scope that a recall reply handed back."""
        request = LiveSessionsServiceRequest(
            user_id=BOB,
            session_id="session-new",
            project=BETA,
            proxy_user_id=BOB,
            siblings=[fact.to_wire() for fact in _directory_sessions()],
            inject_scope=inject_scope,
        )
        return (await execute_service_live_sessions(request)).block or ""

    await switches(BOB, off=(GIT,), links={})
    first = await ask()
    assert mine(sent(first))
    assert "linked-0" in await listed(first.inject_scope)

    await switches(BOB, off=(GIT,))

    assert sent(await ask(later=True)) == ""
    assert sent(await ask(pin="fresh")) == ""
    result = await tool_recall()
    assert (result["scopeBlocked"], tool_text(result)) == (True, "")
    assert await listed(first.inject_scope) == ""

    await switches(BOB, off=(GIT,), links={})

    assert mine(sent(await ask(pin="again")))
    assert mine(tool_text(await tool_recall()))
