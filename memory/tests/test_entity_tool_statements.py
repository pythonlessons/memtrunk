"""The number of statements of the entity tools does not grow with the projects of the user."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

import pytest

from tests.linked_recall_scenarios import _tool, switches
from tests.project_pool_support import BOB
from tests.recall_entity_scenarios import note
from tests.test_saved_block_switch import _statements


@pytest.mark.parametrize("projects", [5, 50])
@pytest.mark.parametrize(
    ("off", "entities", "graph"),
    [((), 3, 4), (("/apps/p0",), 4, 8)],
    ids=["nothing_off", "one_off"],
)
async def test_the_statements_of_a_call_do_not_grow_with_the_projects(
    db_engine, off: tuple[str, ...], entities: int, graph: int, projects: int
) -> None:
    for number in range(projects):
        name = f"n{number}"
        await note(f"/apps/p{number}", "hub", name, relations=[("hub", name)])
    await switches(BOB, off=off, links={})

    with _statements() as listed:
        await _tool("entities", project=None, entity_type=None, query=None, limit=50)
    with _statements() as around:
        await _tool("graph", project=None, entity="hub", center=None, limit=60)

    assert (len(listed), len(around)) == (entities, graph)
