"""The recall switch of a git key holds under each directory that is linked to it."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from memtrunk_memory import hooks_cli
from memtrunk_memory.repositories import principals
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.principal import ProjectStateSnapshot
from tests import linked_recall_scenarios as scenarios
from tests.project_pool_support import GIT, setup
from tests.settings_support import reset_settings_caches
from tests.test_ledger_erase_forms import _principal
from tests.test_mcp_and_hooks import PROJECT as HOOK_PROJECT
from tests.test_mcp_and_hooks import _call, _run, _stdin, database  # noqa: F401 (fixture)
from tests.test_recall_loop_scope import PROJECT, providers  # noqa: F401 (fixture)

SQLITE_ONLY = pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])


@pytest.fixture
async def pool(db_session, monkeypatch: pytest.MonkeyPatch, auth: str):
    monkeypatch.setenv("AUTH_ENABLED", auth)
    reset_settings_caches()
    await setup(db_session)


@SQLITE_ONLY
@pytest.mark.parametrize("project", [PROJECT, scenarios.SUB], ids=["directory", "subfolder"])
async def test_a_git_key_that_is_off_stops_each_recall(pool, project: str) -> None:
    await scenarios.git_key_off_stops_each_recall(project)


@SQLITE_ONLY
async def test_linked_rows_stay_out_of_a_search_of_all_projects(pool) -> None:
    await scenarios.linked_rows_stay_out_of_a_search_of_all_projects()


@SQLITE_ONLY
@pytest.mark.parametrize(("off", "on", "project", "runs"), scenarios.NEARER)
async def test_the_nearer_setting_decides(
    pool, off: tuple[str, ...], on: tuple[str, ...], project: str, runs: bool
) -> None:
    await scenarios.the_nearer_setting_decides(off, on, project, runs)


@SQLITE_ONLY
@pytest.mark.parametrize(
    "scenario",
    [
        scenarios.a_member_with_the_git_key_off_is_not_pooled,
        scenarios.a_member_shares_only_the_linked_directory_with_its_own_setting,
        scenarios.a_reader_with_the_git_key_off_shares_nothing_of_the_directory,
    ],
)
async def test_the_rule_holds_for_each_member_of_a_shared_project(pool, scenario) -> None:
    await scenario()


@SQLITE_ONLY
@pytest.mark.parametrize("whose", ["reader", "member"])
@pytest.mark.parametrize("key", [PROJECT, GIT], ids=["plain_key", "linked_key"])
async def test_a_hop_reads_a_later_switch_as_for_a_plain_key(pool, key: str, whose: str) -> None:
    await scenarios.a_hop_reads_a_later_switch_as_for_a_plain_key(key, whose)


@SQLITE_ONLY
@pytest.mark.parametrize("project", [PROJECT, scenarios.SUB], ids=["directory", "subfolder"])
async def test_the_memory_tools_read_the_same_switch(pool, project: str) -> None:
    await scenarios.the_memory_tools_read_the_same_switch(project)


@SQLITE_ONLY
async def test_live_sessions_leave_out_a_linked_directory(pool) -> None:
    await scenarios.live_sessions_leave_out_a_linked_directory()


@SQLITE_ONLY
async def test_a_link_added_or_removed_counts_from_the_next_request(pool) -> None:
    await scenarios.a_link_added_or_removed_counts_from_the_next_request()


async def _switch_the_git_key_off() -> None:
    state = ProjectStateSnapshot(GIT, False, True, True, False, False)
    snapshot = replace(_principal("local-user"), links={HOOK_PROJECT: GIT}, projects=(state,))
    async with hooks_cli.local_memory():
        async with get_memory_sessionmaker()() as session, session.begin():
            await principals.upsert_principal(session, snapshot)


def test_the_recall_hook_prints_nothing_for_a_linked_directory_that_is_off(
    database: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    content = {"content": "The release branch is develop.", "project": HOOK_PROJECT}
    _stdin(monkeypatch, json.dumps(_call("memory_remember", content)) + "\n")
    assert _run("mcp") == 0
    recall = ("hook", "recall", "--query", "which release branch", "--project", HOOK_PROJECT)
    capsys.readouterr()
    _stdin(monkeypatch, "")
    assert _run(*recall, "--raw") == 0
    assert "release branch is develop" in capsys.readouterr().out

    asyncio.run(_switch_the_git_key_off())
    _stdin(monkeypatch, "")

    assert _run(*recall, "--raw") == 0
    assert capsys.readouterr().out == ""
