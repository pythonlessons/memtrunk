"""A Deep memory switch holds for the projects that are linked to each other."""

# ruff: noqa: F811 -- the imported fixture is requested by name

from __future__ import annotations

import pytest

from memtrunk_memory.ingestion.consolidation_memory_gate import DeepScope
from memtrunk_memory.shared.linked_deep import deep_state_with_links
from tests import linked_deep_scenarios as scenarios
from tests.test_erase_during_model_call import db_path, sm  # noqa: F401 (fixtures)

WORK, CLONE, OTHER, GIT = "/w/r", "/x/r", "/w/other", "git:example.test/o/r"
LINKS = {WORK: GIT, CLONE: GIT}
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


@pytest.mark.parametrize("place", ["digest", "mining"])
async def test_a_linked_key_that_is_off_stops_the_worker_before_a_call(
    sm, monkeypatch, place: str
) -> None:
    await scenarios.linked_off_before_the_run(sm, monkeypatch, place)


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
