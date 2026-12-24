"""The time limit of the tests that use a slow module fixture. ``conftest.py`` sets it."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.conftest import (
    SLOW_FIXTURE_SECONDS,
    SLOW_FIXTURES,
    pytest_collection_modifyitems,
)


class Item:
    """The parts of a collected test item that the hook reads and writes."""

    def __init__(self, module: str, *fixtures: str, marker: pytest.MarkDecorator | None = None):
        self.path = Path("tests") / module
        self.fixturenames = list(fixtures)
        self.markers = [marker.mark] if marker else []

    def get_closest_marker(self, name: str) -> pytest.Mark | None:
        return next((m for m in self.markers if m.name == name), None)

    def add_marker(self, marker: pytest.MarkDecorator) -> None:
        self.markers.append(marker.mark)


def limits(item: Item) -> list[int]:
    pytest_collection_modifyitems([item])
    return [m.args[0] for m in item.markers if m.name == "timeout"]


@pytest.mark.parametrize(("module", "fixture"), SLOW_FIXTURES.items())
def test_a_user_of_a_slow_fixture_gets_the_longer_limit(module: str, fixture: str) -> None:
    assert limits(Item(module, "tmp_path", fixture)) == [SLOW_FIXTURE_SECONDS]


@pytest.mark.parametrize("fixture", SLOW_FIXTURES.values())
def test_the_same_fixture_name_in_another_module_keeps_the_limit(fixture: str) -> None:
    assert limits(Item("test_consolidation_lookahead.py", fixture)) == []


@pytest.mark.parametrize("module", SLOW_FIXTURES)
def test_a_test_that_does_not_use_the_slow_fixture_keeps_the_limit(module: str) -> None:
    assert limits(Item(module, "tmp_path")) == []


@pytest.mark.parametrize(("module", "fixture"), SLOW_FIXTURES.items())
def test_a_test_with_its_own_limit_keeps_it(module: str, fixture: str) -> None:
    assert limits(Item(module, fixture, marker=pytest.mark.timeout(7))) == [7]


def test_the_two_slow_fixtures_keep_their_longer_limit() -> None:
    assert SLOW_FIXTURES["test_longmemeval_benchmark.py"] == "smoked"
    assert SLOW_FIXTURES["test_merge_shards_partial.py"] == "launched"
    assert SLOW_FIXTURE_SECONDS == 300


@pytest.mark.parametrize(("module", "fixture"), SLOW_FIXTURES.items())
def test_each_listed_module_defines_its_slow_fixture(module: str, fixture: str) -> None:
    source = (Path(__file__).parent / module).read_text(encoding="utf-8")
    fixtures = [
        node.name
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d).startswith("pytest.fixture") for d in node.decorator_list)
    ]
    assert fixture in fixtures
