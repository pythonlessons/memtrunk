"""A Deep memory switch holds for the projects that are linked to each other."""

# ruff: noqa: F811 -- the imported fixture is requested by name

from __future__ import annotations

import pytest

from memtrunk_memory import api
from memtrunk_memory.ingestion.consolidation_memory_gate import DeepScope
from memtrunk_memory.shared.linked_deep import deep_state_with_links
from tests import linked_deep_scenarios as scenarios
from tests import parked_expiry_support as parked
from tests.held_call_support import add_principal
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)

WORK, CLONE, OTHER, GIT = "/w/r", "/x/r", "/w/other", "git:example.test/o/r"
SUB, VENDOR, VENDOR_GIT = "/w/r/sub", "/w/r/vendor", "git:example.test/o/v"
LINKS = {WORK: GIT, CLONE: GIT, VENDOR: VENDOR_GIT}
PLACES = ("digest", "mining", "report", "turns", "shadow")


@pytest.mark.parametrize(
    ("project", "on", "off", "default", "expected"),
    [
        # 1. A setting of the project itself wins.
        (WORK, {WORK}, {GIT}, False, True),
        (WORK, {GIT}, {WORK}, True, False),
        (GIT, {GIT}, {WORK}, False, True),
        # 2. A linked key that is off turns the project off.
        (WORK, {"/w"}, {GIT}, False, False),
        (WORK, set(), {GIT}, True, False),
        (WORK, {"/w"}, {CLONE}, False, False),
        (WORK, {"/w"}, {"/x"}, False, False),
        (GIT, set(), {"/x"}, True, False),
        (GIT, set(), {WORK}, True, False),
        # A nearer setting of a linked key wins over its parent folder.
        (WORK, {"/w", CLONE}, {"/x"}, False, True),
        # 3. Else the parent folder, then the default. A linked key that is on turns nothing on.
        (WORK, {GIT}, set(), False, False),
        (WORK, {CLONE}, set(), False, False),
        (WORK, {"/x"}, set(), False, False),
        (WORK, {"/w"}, set(), False, True),
        (WORK, set(), set(), True, True),
        (WORK, {GIT}, {"/w"}, True, False),
        # A project with no link does not look at the group.
        (OTHER, {"/w"}, {GIT}, False, True),
        ("/w/rx", {"/w"}, {GIT}, False, True),
        # A subfolder belongs to the repository of its nearest linked directory.
        (SUB, {"/w"}, {GIT}, False, False),
        (SUB, set(), {GIT}, True, False),
        ("/w/r/a/b", {"/w"}, {GIT}, False, False),
        (SUB, {"/w"}, {CLONE}, False, False),
        (SUB, {"/w"}, {"/x"}, False, False),
        # A setting at least as near as the linked directory wins.
        (SUB, {SUB}, {GIT}, False, True),
        (SUB, {WORK}, {GIT}, False, True),
        (SUB, {WORK}, {CLONE}, False, True),
        ("/w/r/a/b", {"/w/r/a"}, {GIT}, False, True),
        (SUB, {"/w"}, {WORK}, False, False),
        # A setting of a subfolder of a linked key is not a setting of the repository.
        (SUB, {"/w"}, {"/x/r/sub"}, False, True),
        (WORK, {"/w"}, {"/x/r/sub"}, False, True),
        # A linked key that is on turns nothing on for a subfolder.
        (SUB, {GIT}, set(), False, False),
        # A nested repository has its own group, and the outer one does not decide for it.
        ("/w/r/vendor/x", {WORK}, {GIT}, False, True),
        ("/w/r/vendor/x", {WORK}, {VENDOR_GIT}, False, False),
    ],
)
def test_the_rule_of_a_linked_project(
    project: str, on: set[str], off: set[str], default: bool, expected: bool
) -> None:
    assert deep_state_with_links(project, on, off, links=LINKS, root_default=default) is expected


@pytest.mark.parametrize(
    ("project", "forbidden"), [(None, False), (WORK, True)], ids=["no_project", "admin_forbid"]
)
def test_no_project_and_an_admin_forbid_stay_off(project: str | None, forbidden: bool) -> None:
    scope = DeepScope({WORK}, set(), True, forbidden, LINKS)

    assert not scope.allows(project)


@pytest.mark.parametrize("commit", scenarios.COMMITS)
@pytest.mark.parametrize(
    ("place", "point"),
    [
        ("digest", "digest"),
        ("digest", "synthesis"),
        ("mining", "facts"),
        ("report", "single"),
        ("turns", "single"),
        ("shadow", "single"),
    ],
)
async def test_a_linked_switch_that_commits_during_a_call_stores_nothing(
    sm, monkeypatch, place: str, point: str, commit: str
) -> None:
    await scenarios.linked_switch_inside(sm, monkeypatch, place, point, commit)


async def test_no_embedding_follows_a_linked_switch_during_a_digest_without_a_roll_up(
    sm, monkeypatch
) -> None:
    await api.set_memory_settings({"memorySynthesisEnabled": False})

    await scenarios.linked_switch_inside(sm, monkeypatch, "digest", "digest", "switch")


@pytest.mark.parametrize("auth", ["true", "false"], ids=["auth_on", "auth_off"])
@pytest.mark.parametrize("place", ["digest", "mining"])
async def test_a_linked_key_that_is_off_stops_the_worker_before_a_call(
    sm, monkeypatch, place: str, auth: str
) -> None:
    await scenarios.linked_off_before_the_run(sm, monkeypatch, place, auth=auth)


async def test_with_auth_off_the_sweep_expires_the_turns_of_a_linked_project(sm) -> None:
    """The mining of the semantic and procedural tiers and the sweep read the same scope."""
    await add_principal(sm)
    for change in (scenarios.inherit_from_the_parent, scenarios.link, scenarios.switch_git_off):
        await change(sm)
    ids = [await parked.turn(sm)]
    await parked.park(sm)
    await parked.settings()

    assert await parked.sweep(sm) == 1

    assert await parked.kept(sm, ids) == []


@pytest.mark.parametrize("place", PLACES)
async def test_the_setting_of_the_project_wins_over_its_linked_key(
    sm, monkeypatch, place: str
) -> None:
    await scenarios.own_setting_wins(sm, monkeypatch, place)


@pytest.mark.parametrize("commit", [None, *scenarios.COMMITS])
async def test_an_agent_report_is_not_stored_for_a_linked_project_that_is_off(
    sm, monkeypatch, commit: str | None
) -> None:
    await scenarios.report_persist(sm, monkeypatch, commit)


@pytest.mark.parametrize("switched_off", [True, False], ids=["git_off", "control"])
async def test_the_worker_skips_a_subfolder_of_a_linked_directory(
    sm, monkeypatch, switched_off: bool
) -> None:
    await scenarios.subfolder_digest(sm, monkeypatch, switched_off)


@pytest.mark.parametrize("commit", [None, *scenarios.COMMITS])
async def test_no_agent_report_is_stored_for_a_subfolder_of_a_linked_directory(
    sm, monkeypatch, commit: str | None
) -> None:
    await scenarios.report_persist(sm, monkeypatch, commit, project=scenarios.SUBFOLDER)
