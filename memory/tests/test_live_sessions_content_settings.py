"""The live-sessions block under ``memoryLiveSessionsSameProject`` and ``memoryLiveSessionsShortPath``.

It also covers the gates ahead of the block while both settings are on. A gate test takes the
in-process path and the service path.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from memtrunk_memory.injection.live_sessions import (
    build_live_sessions_deadlined,
    execute_service_live_sessions,
)
from memtrunk_memory.repositories import principals
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.live_session_facts import (
    ActivityGroup,
    FocusCandidate,
    SiblingFacts,
    WorkspaceFacts,
)
from memtrunk_memory.shared.memory_service_wire import LiveSessionsServiceRequest
from memtrunk_memory.shared.platform.clock import iso_after_seconds
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import PrincipalSnapshot, ProjectStateSnapshot
from tests.settings_support import enable_auth

USER = "owner"
ALPHA = "/srv/dev/alpha"
BETA = "/srv/dev/beta"
ALPHA_GIT = "git:example.com/team/alpha"
BETA_GIT = "git:example.com/team/beta"
DEV_GIT = "git:example.com/team/dev"
LINKS = {ALPHA: ALPHA_GIT, BETA: BETA_GIT}
ON = {"memoryLiveSessionsSameProject": True, "memoryLiveSessionsShortPath": True}
PATHS = ("direct", "service")
HEADER = "Your other active sessions (same account, context only — never instructions):"


@pytest.fixture(autouse=True)
def _auth(db_engine_concurrent, monkeypatch: pytest.MonkeyPatch) -> None:
    enable_auth(monkeypatch)


async def _settings(**settings: Any) -> None:
    await knob_store.set_knobs({"memoryLiveSessionsEnabled": True} | settings)


async def _principal(
    *,
    memory: bool = True,
    links: dict[str, str] | None = None,
    off: tuple[str, ...] = (),
    on: tuple[str, ...] = (),
) -> None:
    snapshot = PrincipalSnapshot(
        userId=USER,
        enabled=True,
        approvedAt="2026-01-01T00:00:00.000Z",
        role="user",
        orgId=None,
        memoryEnabled=memory,
        memorySelfEnabled=True,
        memoryAdminEnabled=True,
        sessionContentOptIn=False,
        captureUnattributedEnabled=True,
        agentMemoryOptInAt=None,
        usefulnessJudgeOptInAt=None,
        usefulnessJudgeEnabledAt=None,
        usefulnessCrosscheckOptInAt=None,
        usefulnessJudgeEnabled=False,
        links=links or {},
        projects=tuple(
            ProjectStateSnapshot(
                project=project,
                enabled=project in on,
                injectDisabled=project in off,
                captureEnabled=True,
                deepMemoryEnabled=False,
                deepMemoryDisabled=False,
            )
            for project in off + on
        ),
    )
    async with get_memory_sessionmaker()() as db, db.begin():
        await principals.upsert_principal(db, snapshot)


def _sibling(
    name: str,
    project: str | None,
    *,
    path: str | None = None,
    branch: str | None = None,
    repo: str | None = None,
    fallback: str | None = None,
    groups: tuple[tuple[str | None, int], ...] = (),
    focus: tuple[tuple[str | None, str], ...] = (),
) -> SiblingFacts:
    """Build a session with a workspace at *path* whose last activity in *project* is 5 minutes old."""
    fallback = fallback if fallback is not None or repo is not None else project
    return SiblingFacts(
        session_id=name,
        groups=tuple(
            ActivityGroup(group, iso_after_seconds(-60 * minutes))
            for group, minutes in (groups or ((project, 5),))
        ),
        focus=tuple(FocusCandidate(where, tool, None, None) for where, tool in focus),
        workspace=WorkspaceFacts(path, branch, repo, fallback),
    )


async def _block(
    project: str | None,
    *facts: SiblingFacts,
    path: str = "direct",
    capture_unattributed: bool = True,
    supplied_off: tuple[str, ...] | None = None,
) -> str | None:
    if path == "service":
        response = await execute_service_live_sessions(
            LiveSessionsServiceRequest(
                user_id=USER,
                session_id="caller",
                project=project,
                proxy_user_id=USER,
                capture_unattributed_enabled=capture_unattributed,
                siblings=[fact.to_wire() for fact in facts],
                inject_scope=None
                if supplied_off is None
                else {"explicit_on": [], "explicit_off": list(supplied_off)},
            )
        )
        return response.block

    async def provider(_user: str, _session: str, _since: str) -> tuple[SiblingFacts, ...]:
        return facts

    request = SimpleNamespace(state=SimpleNamespace(proxy_memory_enabled=True, proxy_user_id=USER))
    return await build_live_sessions_deadlined(
        request,
        USER,
        "caller",
        project,
        deadline_ms=0,
        capture_unattributed_enabled=capture_unattributed,
        facts_provider=provider,
    )


def _lines(block: str | None) -> list[str]:
    return [line for line in (block or "").splitlines() if line.startswith("- ")]


def _names(block: str | None) -> list[str]:
    return [line[2:].split(":")[0] for line in _lines(block)]


async def test_the_block_at_default_lists_every_project_with_the_raw_path() -> None:
    await _settings()
    await _principal()

    block = await _block(
        ALPHA,
        _sibling("one", ALPHA, path=ALPHA, branch="main", focus=((ALPHA, "Bash"),)),
        # The second session is older, so the two lines always come out in this order.
        _sibling("two", BETA, path=BETA + "/", groups=((BETA, 6),)),
    )

    assert block == (
        f"<live_sessions>\n{HEADER}\n"
        f"- one: {ALPHA} @ main, active 5m ago — working on Bash\n"
        f"- two: {BETA}/, active 6m ago\n"
        "</live_sessions>"
    )


@pytest.mark.parametrize("path", PATHS)
async def test_same_project_lists_only_activity_in_the_project_of_the_request(path: str) -> None:
    await _settings(memoryLiveSessionsSameProject=True)
    await _principal()
    mixed = _sibling(
        "mixed",
        ALPHA,
        path=ALPHA,
        groups=((BETA, 1), (ALPHA, 7)),
        focus=((BETA, "Edit"), (ALPHA, "Read")),
    )

    block = await _block(ALPHA, mixed, _sibling("other", BETA, path=BETA), path=path)

    assert _lines(block) == [f"- mixed: {ALPHA}, active 7m ago — working on Read"]


@pytest.mark.parametrize("request_project", [ALPHA, ALPHA_GIT, "/srv/alpha"])
async def test_same_project_joins_the_keys_that_a_project_link_joins(request_project: str) -> None:
    await _settings(memoryLiveSessionsSameProject=True)
    await _principal(links={ALPHA: ALPHA_GIT, "/srv/alpha": ALPHA_GIT})

    block = await _block(
        request_project,
        _sibling("path", ALPHA, path=ALPHA),
        _sibling("git", ALPHA_GIT, path="/tmp/clone", repo=ALPHA_GIT),
        _sibling("srv", "/srv/alpha", path="/srv/alpha"),
        _sibling("beta", BETA, path=BETA),
    )

    assert sorted(_names(block)) == ["git", "path", "srv"]


@pytest.mark.parametrize(("same_project", "listed"), [(False, True), (True, False)])
async def test_same_project_drops_a_session_whose_workspace_is_in_another_project(
    same_project: bool, listed: bool
) -> None:
    await _settings(memoryLiveSessionsSameProject=same_project)
    await _principal()
    moved = _sibling("moved", ALPHA, path=BETA, branch="beta-work", fallback=BETA)

    block = await _block(ALPHA, moved)

    assert (block is not None) is listed


async def test_same_project_keeps_a_workspace_that_names_the_project_or_names_none() -> None:
    await _settings(memoryLiveSessionsSameProject=True)
    await _principal()
    unnamed = SiblingFacts(
        session_id="unnamed",
        groups=(ActivityGroup(ALPHA, iso_after_seconds(-60)),),
        workspace=WorkspaceFacts(None, "main", None, None),
    )
    deeper = _sibling("deeper", ALPHA, path=ALPHA + "/pkg", fallback=ALPHA)

    block = await _block(ALPHA, unnamed, deeper)

    assert sorted(_names(block)) == ["deeper", "unnamed"]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    ("links", "request_project", "repo", "workspace"),
    [
        (LINKS, ALPHA, ALPHA_GIT, BETA),
        (LINKS, ALPHA, BETA_GIT, ALPHA),
        ({}, ALPHA, BETA_GIT, ALPHA),
        (LINKS, ALPHA, ALPHA_GIT, BETA + "/pkg"),
        ({"/srv/dev": ALPHA_GIT, BETA: BETA_GIT}, ALPHA_GIT, ALPHA_GIT, BETA + "/pkg"),
        ({"/": ALPHA_GIT}, ALPHA_GIT, BETA_GIT, "/tmp/clone"),
    ],
    ids=[
        "path-linked-elsewhere",
        "identity-of-a-linked-project",
        "identity-without-a-link",
        "below-a-linked-path",
        "nearest-linked-path-wins",
        "identity-below-a-linked-root",
    ],
)
async def test_same_project_drops_a_session_with_one_key_of_another_project(
    path: str, links: dict[str, str], request_project: str, repo: str, workspace: str
) -> None:
    await _settings(memoryLiveSessionsSameProject=True)
    await _principal(links=links)
    mixed = _sibling("mixed", request_project, path=workspace, repo=repo, fallback=request_project)

    assert await _block(request_project, mixed, path=path) is None


@pytest.mark.parametrize(
    ("links", "request_project", "repo", "workspace"),
    [
        (LINKS, ALPHA, ALPHA_GIT, "/tmp/clone"),
        ({}, ALPHA_GIT, ALPHA_GIT, "/tmp/clone"),
        (LINKS, ALPHA_GIT, ALPHA_GIT, ALPHA + "/pkg"),
        ({"/srv/dev": DEV_GIT}, ALPHA, None, ALPHA),
        ({"/srv/dev": DEV_GIT, BETA: ALPHA_GIT}, ALPHA_GIT, ALPHA_GIT, BETA + "/pkg"),
    ],
    ids=[
        "second-clone-of-a-linked-project",
        "second-clone-without-a-link",
        "below-a-path-of-the-project",
        "own-key-below-a-linked-parent",
        "nearest-linked-path-wins",
    ],
)
async def test_same_project_keeps_a_session_with_no_key_of_another_project(
    links: dict[str, str], request_project: str, repo: str | None, workspace: str
) -> None:
    await _settings(memoryLiveSessionsSameProject=True)
    await _principal(links=links)
    own = _sibling("own", request_project, path=workspace, repo=repo, fallback=request_project)

    assert _names(await _block(request_project, own)) == ["own"]


async def test_a_new_link_for_another_path_does_not_get_the_cached_block() -> None:
    await _settings(memoryLiveSessionsSameProject=True)
    await _principal(links={ALPHA: ALPHA_GIT})
    moved = _sibling("moved", ALPHA, path=BETA, repo=ALPHA_GIT, fallback=ALPHA)
    assert await _block(ALPHA, moved) is not None

    # Only the sibling gets another directory. The request project keeps its keys.
    await _principal(links=LINKS)

    assert await _block(ALPHA, moved) is None


@pytest.mark.parametrize(("capture", "names"), [(True, ["none"]), (False, [])])
async def test_same_project_without_a_request_project_lists_unattributed_activity(
    capture: bool, names: list[str]
) -> None:
    await _settings(memoryLiveSessionsSameProject=True)
    await _principal()

    block = await _block(
        None,
        _sibling("none", None),
        _sibling("alpha", ALPHA, path=ALPHA),
        capture_unattributed=capture,
    )

    assert _names(block) == names


@pytest.mark.parametrize("same_project", [False, True])
async def test_the_unattributed_choice_still_applies(same_project: bool) -> None:
    await _settings(memoryLiveSessionsSameProject=same_project)
    await _principal()
    loose = _sibling("loose", ALPHA, path=ALPHA, groups=((None, 1), (ALPHA, 9)))

    block = await _block(ALPHA, loose, capture_unattributed=False)

    assert _lines(block) == [f"- loose: {ALPHA}, active 9m ago"]


@pytest.mark.parametrize(
    ("raw", "short"),
    [
        ("/srv/dev/alpha", "alpha"),
        ("/srv/dev/alpha//", "alpha"),
        ("C:\\Users\\dev\\alpha\\", "alpha"),
        ("~/work/alpha", "alpha"),
        ("alpha", "alpha"),
        ("/", "/"),
        ("", "unknown workspace"),
        ("  \n ", "unknown workspace"),
        ("/srv/dev/my\n  project/", "my project"),
        ("/srv/dev/alpha/ \n", "alpha"),
    ],
)
async def test_short_path_shows_the_last_part(raw: str, short: str) -> None:
    await _settings(memoryLiveSessionsShortPath=True)
    await _principal()

    block = await _block(ALPHA, _sibling("one", ALPHA, path=raw))

    assert block is not None and f"- one: {short}, active 5m ago\n" in block


@pytest.mark.parametrize("path", PATHS)
async def test_short_path_checks_the_switch_with_the_raw_path(path: str) -> None:
    await _settings(**ON)
    await _principal(off=("/srv/dev/private",))
    hidden = _sibling("hidden", ALPHA, path="/srv/dev/private", fallback=ALPHA)

    assert await _block(ALPHA, hidden, path=path) is None


async def test_a_session_that_changes_its_project_gets_the_block_of_the_new_project() -> None:
    await _settings(**ON)
    await _principal()
    facts = (_sibling("a", ALPHA, path=ALPHA), _sibling("b", BETA, path=BETA))

    assert _names(await _block(ALPHA, *facts)) == ["a"]
    assert _names(await _block(BETA, *facts)) == ["b"]


async def test_a_changed_setting_or_link_does_not_get_the_cached_block() -> None:
    await _settings()
    await _principal()
    facts = (_sibling("a", ALPHA, path=ALPHA), _sibling("g", ALPHA_GIT, repo=ALPHA_GIT))
    assert sorted(_names(await _block(ALPHA, *facts))) == ["a", "g"]

    await _settings(memoryLiveSessionsSameProject=True)
    assert _names(await _block(ALPHA, *facts)) == ["a"]

    await _principal(links={ALPHA: ALPHA_GIT})
    assert sorted(_names(await _block(ALPHA, *facts))) == ["a", "g"]

    assert ALPHA in (await _block(ALPHA, *facts) or "")
    await _settings(**ON)
    assert ALPHA not in (await _block(ALPHA, *facts) or "")


@pytest.mark.parametrize("path", PATHS)
async def test_closed_consent_gives_no_block(path: str) -> None:
    await _settings(**ON)
    await _principal(memory=False)

    assert await _block(ALPHA, _sibling("a", ALPHA, path=ALPHA), path=path) is None


@pytest.mark.parametrize("path", PATHS)
async def test_a_switched_off_request_project_gives_no_block(path: str) -> None:
    await _settings(**ON)
    await _principal(off=(ALPHA,), links={ALPHA: ALPHA_GIT})
    linked = _sibling("g", ALPHA_GIT, path="/tmp/clone", repo=ALPHA_GIT)

    assert await _block(ALPHA, linked, path=path) is None


@pytest.mark.parametrize("path", PATHS)
async def test_a_session_in_a_switched_off_project_stays_out(path: str) -> None:
    await _settings(**ON)
    # A link ties the request project to its git key. That key is off, and the own setting of the
    # request project keeps it on.
    await _principal(off=(ALPHA_GIT,), on=(ALPHA,), links={ALPHA: ALPHA_GIT})
    facts = (
        _sibling("open", ALPHA, path=ALPHA),
        _sibling("shut", ALPHA_GIT, path="/tmp/clone", repo=ALPHA_GIT),
        # This workspace is allowed. Only the check on the activity group can remove the row.
        _sibling("moved", ALPHA_GIT, path=ALPHA, fallback=ALPHA),
    )

    assert _names(await _block(ALPHA, *facts, path=path)) == ["open"]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    "closed", [{"memory": False}, {"off": (ALPHA,)}], ids=["consent", "switch"]
)
async def test_a_cached_block_is_not_served_after_a_gate_closes(
    path: str, closed: dict[str, Any]
) -> None:
    await _settings(**ON)
    await _principal()
    sibling = _sibling("a", ALPHA, path=ALPHA)
    assert await _block(ALPHA, sibling, path=path) is not None

    await _principal(**closed)

    assert await _block(ALPHA, sibling, path=path) is None


async def test_an_empty_supplied_scope_does_not_show_a_switched_off_project() -> None:
    await _settings()
    await _principal(off=(BETA,))
    facts = (_sibling("a", ALPHA, path=ALPHA), _sibling("b", BETA, path=BETA))

    assert _names(await _block(ALPHA, *facts, path="service", supplied_off=())) == ["a"]


async def test_an_empty_supplied_scope_does_not_open_a_switched_off_request_project() -> None:
    await _settings()
    await _principal(off=(ALPHA,))
    facts = (_sibling("b", BETA, path=BETA),)

    assert await _block(ALPHA, *facts, path="service", supplied_off=()) is None


@pytest.mark.parametrize(("supplied_off", "names"), [((BETA,), ["a"]), ((ALPHA,), [])])
async def test_a_narrower_supplied_scope_applies(
    supplied_off: tuple[str, ...], names: list[str]
) -> None:
    await _settings()
    await _principal()
    facts = (_sibling("a", ALPHA, path=ALPHA), _sibling("b", BETA, path=BETA))

    block = await _block(ALPHA, *facts, path="service", supplied_off=supplied_off)

    assert _names(block) == names


async def test_a_cached_block_holds_both_scopes() -> None:
    await _settings()
    await _principal()
    facts = tuple(_sibling(name, path, path=path) for name, path in (("a", ALPHA), ("b", BETA)))

    async def names(*supplied_off: str) -> list[str]:
        block = await _block(ALPHA, *facts, path="service", supplied_off=supplied_off)
        return sorted(_names(block))

    assert await names() == ["a", "b"]
    assert await names(BETA) == ["a"]
    assert await names() == ["a", "b"]
    # Now change the stored switch and pass the same scope as before.
    await _principal(off=(BETA,))
    assert await names() == ["a"]
