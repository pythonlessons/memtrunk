"""The resolved sets of a user give the answer of the linked-key rule for each project, and the work
to resolve them grows linearly."""

from __future__ import annotations

import random
import sys
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from memtrunk_memory.ingestion.consolidation_memory_gate import DeepScope
from memtrunk_memory.injection import share_scope
from memtrunk_memory.repositories import principals
from memtrunk_memory.shared import linked_sets
from memtrunk_memory.shared.linked_deep import state_with_links
from memtrunk_memory.shared.linked_sets import (
    excluded_projects,
    resolve_linked_sets,
    switch_reader,
)
from memtrunk_memory.shared.project_scope import ProjectInjectScope, tri_state_for_project

GIT, OTHER_GIT, UNLINKED_GIT = (
    "git:example.test/o/r",
    "git:example.test/o/s",
    "git:example.test/o/u",
)
# Few names and four levels, so that linked directories often lie inside each other.
PATHS = ["/"] + [
    "/" + "/".join(parts)
    for depth in range(1, 5)
    for parts in [
        [("a", "b")[number >> level & 1] for level in range(depth)] for number in range(2**depth)
    ]
]
# Other spellings of some of these folders.
SPELLINGS = ["", "//", "/a/", "//a", "a", "/a//b", "/a/b/", "/b//", "//b/a/"]
PROJECTS = [*PATHS, *SPELLINGS, GIT, OTHER_GIT, UNLINKED_GIT]
# A link can have a git key on its left side and a path on its right side.
LINK_KEYS = [*PATHS, *SPELLINGS, GIT, OTHER_GIT]
TARGETS = [GIT, GIT, OTHER_GIT, OTHER_GIT, "/a", "/b/a", "/a/", UNLINKED_GIT]


def _case(seed: int) -> tuple[dict[str, str], frozenset[str], frozenset[str]]:
    """Random links, explicit ON keys and explicit OFF keys. A key can be in both sets."""
    pick = random.Random(seed)
    links = {key: pick.choice(TARGETS) for key in pick.sample(LINK_KEYS, pick.randint(0, 6))}
    keys = [*links, *links.values(), *PROJECTS]
    return (
        links,
        frozenset(pick.sample(keys, pick.randint(0, 5))),
        frozenset(pick.sample(keys, pick.randint(0, 5))),
    )


@pytest.mark.parametrize("root_default", [True, False], ids=["default_on", "default_off"])
def test_the_resolved_sets_give_the_answer_of_the_rule(root_default: bool) -> None:
    changed_by_a_link = 0
    for seed in range(400):
        links, enabled, disabled = _case(seed)
        on, off = resolve_linked_sets(links, enabled, disabled, root_default=root_default)
        read = switch_reader(enabled, disabled)
        scope = DeepScope(set(enabled), set(disabled), root_default, links=links)
        opened = scope.allowed(PROJECTS)
        for project in PROJECTS:
            wanted = state_with_links(
                project, enabled, disabled, links=links, root_default=root_default
            )
            got = tri_state_for_project(project, on, off, root_default=root_default)
            assert got is wanted, (seed, project, links, sorted(enabled), sorted(disabled))
            assert (project in opened) is wanted, (seed, project)
            plain = tri_state_for_project(project, enabled, disabled, root_default=root_default)
            assert read(project, root_default)[0] is plain, (seed, project)
            changed_by_a_link += wanted is not plain
    # Without this, random cases that no link ever decides would also pass.
    assert changed_by_a_link > 60


@pytest.mark.parametrize(
    ("links", "disabled"),
    [({"/w/r": GIT}, frozenset()), ({}, frozenset({GIT}))],
    ids=["nothing_off", "nothing_linked"],
)
def test_the_sets_stay_as_they_are_when_no_link_can_decide(
    links: dict[str, str], disabled: frozenset[str]
) -> None:
    enabled = frozenset({"/w"})

    on, off = resolve_linked_sets(links, enabled, disabled, root_default=True)

    assert on is enabled and off is disabled


def test_an_admin_forbid_allows_no_project() -> None:
    assert DeepScope({"/w"}, set(), forbidden=True).allowed(["/w"]) == set()


def test_a_git_key_is_no_folder() -> None:
    read = switch_reader(frozenset(), frozenset({GIT}))

    assert read(f"/{GIT}", True) == (True, False)


def _steps(run: Callable[[], object]) -> int:
    """The calls and lines that *run* runs in the package."""
    package, steps = str(Path(linked_sets.__file__).parents[1]), 0

    def trace(frame: FrameType, event: str, arg: Any) -> Any:
        nonlocal steps
        if not frame.f_code.co_filename.startswith(package):
            return None
        steps += 1
        return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        run()
    finally:
        sys.settrace(previous)
    return steps


def _one_git_key(size: int) -> tuple[dict[str, str], frozenset[str]]:
    """*size* links of one git key that is off, and two settings for each five links."""
    links = {f"/work/repo/{number}": GIT for number in range(size)}
    return links, frozenset({GIT, *(f"/work/off/{number}" for number in range(size * 2 // 5))})


def _resolve(size: int) -> object:
    links, off = _one_git_key(size)
    return resolve_linked_sets(links, frozenset({"/work"}), off, root_default=True)


def _member_keys(size: int) -> object:
    """The keys of one shared member, on the sets that the loader gives for that member."""
    links, off = _one_git_key(size)
    on, off = resolve_linked_sets(links, frozenset({"/work"}), off, root_default=True)
    return share_scope._member_authorized_keys("/work/repo/0", links, on, off)


def _overview(size: int) -> object:
    """The Deep memory split of *size* projects with waiting turns, as the view asks for it."""
    links, off = _one_git_key(size)
    scope = DeepScope({"/work"}, set(off), links=links)
    return scope.allowed([f"/work/repo/{number}" for number in range(size)])


def _worker_gate(size: int) -> object:
    links, off = _one_git_key(size)
    return DeepScope({"/work"}, set(off), links=links).allows("/work/repo/0/sub")


@pytest.mark.parametrize("work", [_resolve, _member_keys, _overview, _worker_gate])
def test_the_work_grows_with_the_links_and_the_settings_and_not_with_their_product(
    work: Callable[[int], object],
) -> None:
    small, large = _steps(lambda: work(100)), _steps(lambda: work(400))

    # Four times the input. A product of the two would take sixteen times the steps.
    assert 100 < small and large < 5 * small


async def test_no_user_needs_no_read() -> None:
    assert await principals.load_inject_scopes(None, {}) == {}  # type: ignore[arg-type]


def test_the_excluded_names_are_those_of_is_excluded() -> None:
    names = [*PROJECTS, "(none)", None]
    for seed in range(400):
        _, enabled, disabled = _case(seed)
        scope = ProjectInjectScope(enabled, disabled)
        wanted = [name for name in names if scope.is_excluded(name)]
        assert excluded_projects(scope, names) == wanted, seed
    root = ProjectInjectScope(frozenset(), frozenset({"/"}))
    assert excluded_projects(root, ["(none)", "/a", None]) == ["/a"]
