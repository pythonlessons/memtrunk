"""Static guard: a migration that builds an HNSW index must serial-build it first.

Each of upgrade() and downgrade() must run `SET max_parallel_maintenance_workers = 0` before it
builds an HNSW index. A parallel HNSW build keeps its graph in dynamic shared memory under
`/dev/shm`, about the size of `maintenance_work_mem`. A database container with a 64 MB `/dev/shm`
fails a parallel build on a large table with "could not resize shared memory segment". A new HNSW
migration must also be rehearsed on a database container with a 64 MB `/dev/shm`.

The guard finds `CREATE INDEX ... USING hnsw` text in any module function and in any module
constant. It does not cover `op.create_index(..., postgresql_using="hnsw")`, `REINDEX` or a build
statement that is split with `+` between string literals.
"""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

import pytest

_VERSIONS_DIR = Path(__file__).resolve().parents[1] / "memtrunk_memory" / "migrations" / "versions"
_ENTRYPOINTS = ("upgrade", "downgrade")

_HNSW_BUILD_RE = re.compile(r"create\s+(unique\s+)?index\b.*\busing\s+hnsw\b", re.DOTALL)
_SERIAL_RE = re.compile(r"\bset\s+max_parallel_maintenance_workers\s*=\s*0\b")

# Revisions that build an HNSW index without the setting. Each entry must keep lacking the setting,
# or it must leave this set.
_PARALLEL_HNSW_BUILDS_BEFORE_THE_RULE = frozenset(
    {
        "0001",  # the baseline builds its HNSW indexes on tables that it creates empty
    }
)


def _text(node: ast.AST) -> str | None:
    """Lowercased text of a string literal, with an f-string joined into one string."""
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "?" for v in node.values).lower()
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.lower()
    return None


def _positions(
    scope: ast.AST, pattern: re.Pattern[str], holders: set[str]
) -> list[tuple[int, int]]:
    """Sorted positions in a scope that match the pattern, directly or through a holder name.

    A bare string statement (a docstring) never counts.
    """
    docstrings = {id(n.value) for n in ast.walk(scope) if isinstance(n, ast.Expr)}
    return sorted(
        (n.lineno, n.col_offset)
        for n in ast.walk(scope)
        if (isinstance(n, ast.Name) and n.id in holders)
        or (id(n) not in docstrings and (text := _text(n)) is not None and pattern.search(text))
    )


def _definitions(tree: ast.Module) -> dict[str, ast.AST]:
    """Module functions and module constants, by name."""
    definitions: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            definitions[node.name] = node
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            definitions |= {t.id: node for t in targets if isinstance(t, ast.Name)}
    return definitions


def _holders(definitions: dict[str, ast.AST], pattern: re.Pattern[str]) -> set[str]:
    return {name for name, node in definitions.items() if _positions(node, pattern, set())}


def _setting_precedes_build(scope: ast.AST, definitions: dict[str, ast.AST]) -> bool:
    """Whether the first reference to the setting comes before the first reference to the build.

    When one helper holds both, the order inside that helper decides.
    """
    setters = _holders(definitions, _SERIAL_RE)
    if not (settings := _positions(scope, _SERIAL_RE, setters)):
        return False
    if not (builds := _positions(scope, _HNSW_BUILD_RE, _holders(definitions, _HNSW_BUILD_RE))):
        return True
    if settings[0] != builds[0]:
        return settings[0] < builds[0]
    helper = next(
        (
            n.id
            for n in ast.walk(scope)
            if isinstance(n, ast.Name) and (n.lineno, n.col_offset) == settings[0]
        ),
        None,
    )
    return helper is not None and _setting_precedes_build(definitions[helper], definitions)


def builds_hnsw_in_parallel(source: str, entrypoint: str = "upgrade") -> bool:
    """Whether the entrypoint builds an HNSW index without setting serial builds first."""
    definitions = _definitions(ast.parse(source))
    scope = definitions.get(entrypoint)
    if not isinstance(scope, ast.FunctionDef):
        return False
    if not _positions(scope, _HNSW_BUILD_RE, _holders(definitions, _HNSW_BUILD_RE)):
        return False
    return not _setting_precedes_build(scope, definitions)


def _revision_of(path: Path) -> str:
    return path.name.split("_", 1)[0]


def _flagged_revisions() -> set[str]:
    return {
        _revision_of(path)
        for path in _VERSIONS_DIR.glob("*.py")
        if any(builds_hnsw_in_parallel(path.read_text(), name) for name in _ENTRYPOINTS)
    }


def test_every_hnsw_build_after_the_rule_disables_parallel_workers() -> None:
    new = _flagged_revisions() - _PARALLEL_HNSW_BUILDS_BEFORE_THE_RULE
    assert not new, (
        f"upgrade() or downgrade() of {sorted(new)} builds an HNSW index without "
        "SET max_parallel_maintenance_workers = 0"
    )


def test_the_registry_matches_the_corpus() -> None:
    assert _flagged_revisions() == _PARALLEL_HNSW_BUILDS_BEFORE_THE_RULE


def test_the_revision_of_the_baseline_file_is_0001() -> None:
    assert {_revision_of(path) for path in _VERSIONS_DIR.glob("0001_*.py")} == {"0001"}


_BUILD = (
    'f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {NAME} " '
    '"ON t USING hnsw (embedding vector_cosine_ops)"'
)
_SET = '"SET max_parallel_maintenance_workers = 0"'
_SERIAL_CONTEXT = f"""
@contextmanager
def _serial():
    op.execute({_SET})
    yield
"""

# (source, upgrade is flagged, downgrade is flagged)
_GUARD_CASES = {
    "build_without_setting": (f"def upgrade():\n    op.execute({_BUILD})\n", True, False),
    "setting_before_build": (
        f"def upgrade():\n    op.execute({_SET})\n    op.execute({_BUILD})\n",
        False,
        False,
    ),
    "setting_after_build": (
        f"def upgrade():\n    op.execute({_BUILD})\n    op.execute({_SET})\n",
        True,
        False,
    ),
    "build_in_module_constant": (
        f"BUILD = {_BUILD}\ndef upgrade():\n    op.execute(BUILD)\n",
        True,
        False,
    ),
    "build_in_helper": (
        f"def _build():\n    op.execute({_BUILD})\ndef upgrade():\n    _build()\n",
        True,
        False,
    ),
    "setting_in_context_helper_before_build": (
        f"{_SERIAL_CONTEXT}def upgrade():\n    with _serial():\n        op.execute({_BUILD})\n",
        False,
        False,
    ),
    "setting_in_context_helper_after_build": (
        f"{_SERIAL_CONTEXT}def upgrade():\n    op.execute({_BUILD})\n"
        "    with _serial():\n        pass\n",
        True,
        False,
    ),
    "build_in_constant_after_context_helper": (
        f"BUILD = {_BUILD}\n{_SERIAL_CONTEXT}"
        "def upgrade():\n    with _serial():\n        op.execute(BUILD)\n",
        False,
        False,
    ),
    "setting_and_build_in_one_helper_in_order": (
        f"def _run():\n    op.execute({_SET})\n    op.execute({_BUILD})\n"
        "def upgrade():\n    _run()\n",
        False,
        False,
    ),
    "setting_and_build_in_one_helper_reversed": (
        f"def _run():\n    op.execute({_BUILD})\n    op.execute({_SET})\n"
        "def upgrade():\n    _run()\n",
        True,
        False,
    ),
    "setting_only_in_downgrade": (
        f"def upgrade():\n    op.execute({_BUILD})\ndef downgrade():\n    op.execute({_SET})\n",
        True,
        False,
    ),
    "set_local_only": (
        'def upgrade():\n    op.execute("SET LOCAL max_parallel_maintenance_workers = 0")\n'
        f"    op.execute({_BUILD})\n",
        True,
        False,
    ),
    "build_only_in_downgrade": (
        f"def upgrade():\n    pass\ndef downgrade():\n    op.execute({_BUILD})\n",
        False,
        True,
    ),
    "downgrade_with_setting_before_build": (
        f"def downgrade():\n    op.execute({_SET})\n    op.execute({_BUILD})\n",
        False,
        False,
    ),
    "downgrade_through_context_helper": (
        f"{_SERIAL_CONTEXT}def downgrade():\n    with _serial():\n        op.execute({_BUILD})\n",
        False,
        False,
    ),
    "setting_only_in_upgrade_docstring": (
        f'def upgrade():\n    """Runs {_SET[1:-1]}."""\n    op.execute({_BUILD})\n',
        True,
        False,
    ),
    "build_text_only_in_module_docstring": (
        f'"""Builds with {_BUILD[2:-1]}."""\ndef upgrade():\n    pass\n',
        False,
        False,
    ),
    "no_entrypoint": (f"def _build():\n    op.execute({_BUILD})\n", False, False),
}


@pytest.mark.parametrize(
    ("source", "upgrade_flagged", "downgrade_flagged"),
    [pytest.param(*case, id=name) for name, case in _GUARD_CASES.items()],
)
def test_the_guard_detects_a_parallel_hnsw_build(
    source: str, upgrade_flagged: bool, downgrade_flagged: bool
) -> None:
    source = textwrap.dedent(source)
    assert builds_hnsw_in_parallel(source, "upgrade") is upgrade_flagged
    assert builds_hnsw_in_parallel(source, "downgrade") is downgrade_flagged
