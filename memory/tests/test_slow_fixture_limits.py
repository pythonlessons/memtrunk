"""The time limit of the tests that run benchmark code in a subprocess. ``conftest.py`` sets it."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.conftest import (
    BENCHMARK_SECONDS,
    BENCHMARK_SUBPROCESS_MODULES,
    pytest_collection_modifyitems,
)


class Item:
    """The parts of a collected test item that the hook reads and writes."""

    def __init__(self, module: str, *, marker: pytest.MarkDecorator | None = None):
        self.path = Path("tests") / module
        self.markers = [marker.mark] if marker else []

    def get_closest_marker(self, name: str) -> pytest.Mark | None:
        return next((m for m in self.markers if m.name == name), None)

    def add_marker(self, marker: pytest.MarkDecorator) -> None:
        self.markers.append(marker.mark)


def limits(item: Item) -> list[int]:
    pytest_collection_modifyitems([item])  # type: ignore[list-item]  # a stand-in item
    return [m.args[0] for m in item.markers if m.name == "timeout"]


def short_limits(source: str) -> list[int]:
    """The ``timeout`` markers of a module that are under the benchmark limit."""
    values = [
        ast.literal_eval(node.args[0] if node.args else node.keywords[0].value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("mark.timeout")
    ]
    return [value for value in values if value < BENCHMARK_SECONDS]


@pytest.mark.parametrize("module", sorted(BENCHMARK_SUBPROCESS_MODULES))
def test_a_benchmark_module_test_without_a_limit_gets_the_longer_limit(module: str) -> None:
    assert limits(Item(module)) == [BENCHMARK_SECONDS]


def test_a_test_with_its_own_limit_keeps_it() -> None:
    item = Item("test_public_benchmarks.py", marker=pytest.mark.timeout(7))
    assert limits(item) == [7]


@pytest.mark.parametrize(
    "module", ["test_consolidation_lookahead.py", "test_benchmark_model_difference.py"]
)
def test_a_module_outside_the_rule_keeps_the_global_limit(module: str) -> None:
    assert limits(Item(module)) == []


def test_the_modules_with_slow_module_fixtures_keep_the_longer_limit() -> None:
    old = {"test_longmemeval_benchmark.py", "test_merge_shards_partial.py"}
    assert old <= BENCHMARK_SUBPROCESS_MODULES
    assert BENCHMARK_SECONDS == 300


@pytest.mark.parametrize("module", sorted(BENCHMARK_SUBPROCESS_MODULES))
def test_no_benchmark_module_sets_a_shorter_limit(module: str) -> None:
    assert short_limits((Path(__file__).parent / module).read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    "source",
    [
        "@pytest.mark.timeout(90)\ndef test_a(): pass",
        "pytestmark = [pytest.mark.timeout(90)]",
        "pytestmark = pytest.mark.timeout(timeout=90)",
    ],
)
def test_the_guard_finds_a_short_limit(source: str) -> None:
    assert short_limits(source) == [90]
