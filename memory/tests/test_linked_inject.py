"""The resolved inject sets of a user give the answer of the linked-key rule for each project."""

from __future__ import annotations

import random

import pytest

from memtrunk_memory.repositories import principals
from memtrunk_memory.shared.linked_deep import state_with_links
from memtrunk_memory.shared.linked_inject import resolve_linked_inject
from memtrunk_memory.shared.project_scope import inject_state_for_project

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
PROJECTS = [*PATHS, GIT, OTHER_GIT, UNLINKED_GIT]


def _case(seed: int) -> tuple[dict[str, str], frozenset[str], frozenset[str]]:
    """Random links, explicit ON keys and explicit OFF keys. A key can be in both sets."""
    pick = random.Random(seed)
    links = {path: pick.choice((GIT, OTHER_GIT)) for path in pick.sample(PATHS, pick.randint(0, 6))}
    keys = [*links, *PROJECTS]
    return (
        links,
        frozenset(pick.sample(keys, pick.randint(0, 5))),
        frozenset(pick.sample(keys, pick.randint(0, 5))),
    )


def test_the_resolved_sets_give_the_answer_of_the_rule() -> None:
    changed_by_a_link = 0
    for seed in range(600):
        links, enabled, disabled = _case(seed)
        on, off = resolve_linked_inject(links, enabled, disabled)
        for project in PROJECTS:
            wanted = state_with_links(project, enabled, disabled, links=links, root_default=True)
            got = inject_state_for_project(project, on, off)
            assert got is wanted, (seed, project, links, sorted(enabled), sorted(disabled))
            changed_by_a_link += wanted is not inject_state_for_project(project, enabled, disabled)
    # Without this, random cases that no link ever decides would also pass.
    assert changed_by_a_link > 200


@pytest.mark.parametrize(
    ("links", "disabled"),
    [({"/w/r": GIT}, frozenset()), ({}, frozenset({GIT}))],
    ids=["nothing_off", "nothing_linked"],
)
def test_the_sets_stay_as_they_are_when_no_link_can_decide(
    links: dict[str, str], disabled: frozenset[str]
) -> None:
    enabled = frozenset({"/w"})

    on, off = resolve_linked_inject(links, enabled, disabled)

    assert on is enabled and off is disabled


async def test_no_user_needs_no_read() -> None:
    assert await principals.load_inject_scopes(None, {}) == {}  # type: ignore[arg-type]
