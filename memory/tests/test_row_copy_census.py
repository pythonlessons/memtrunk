"""Each code that makes, copies or moves a row of the three tables that hold a stored place says
what it does with the place.

A new such code fails the test until it has an entry. ``copies`` means that the new row gets the
stored place. ``drops`` means that it gets none on purpose, and the entry says why.

The scan reads the source of the package, without the migrations. It finds these forms: a call of
a model or of ``insert_memories`` or ``insert_turns``, an ``insert`` of a model, an ``update`` of
a model that names a project, a session, a user or a place, or that takes its values as data, a
text with ``INSERT INTO``, and a walk over ``table.columns``.

The scan cannot find these copies:

- SQL that code builds with no ``INSERT INTO`` in one piece of text.
- An insert or an update of a model that a variable with another name than ``model`` holds.
- An attribute that is set on a loaded row, and ``Session.merge``.
- A copy of the database file, or of the database with a tool of the server.
- Rows that leave the database and come back, such as an export and then an import. No export
  holds the place (``test_stored_place_visibility.py``), so an import makes rows with none.
- Code outside this package, such as a host or an extension.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

import memtrunk_memory

_ROOT = Path(memtrunk_memory.__file__).parent
_MODELS = {"SessionMemory", "SessionMemoryArchive", "MemoryCaptureTurn"}
_MAKERS = _MODELS | {"insert_memories", "insert_turns"}
_INSERTS = {"insert", "pg_insert", "sqlite_insert"}
_PLACING = {"project", "placedProject", "userId", "sessionId"}

_DERIVED = ("drops", "a row that a model call or a sweep merge derived. It has its own project")
_NEW = ("drops", "a new turn from a client. No sweep has deleted an earlier turn of it")
_OTHER_TABLE = ("drops", "it writes a table that holds no turn")
_NO_PLACE = ("drops", "the update names no project and no place")

CENSUS: dict[str, dict[str, tuple[str, str]]] = {
    "_facade/capture.py": {"capture_turns": _NEW},
    "clients/embedding_cache.py": {"<module>": _OTHER_TABLE},
    "ingestion/consolidation.py": {"_insert_derived_row._write": _DERIVED},
    "ingestion/direct_ingest.py": {"_capture": _NEW, "_remember": _NEW},
    "ingestion/doc_sync.py": {"_apply": ("drops", "a row of a document, with its own project")},
    "ingestion/enrichment.py": {
        "enrich_batch": ("copies", "insert_memories takes the place of the captured turn")
    },
    "ingestion/ingest_apply.py": {"apply_ingest_plan._write_new_rows": _DERIVED},
    "ingestion/subagent_turn_facts.py": {"_write": _DERIVED},
    "repositories/agent_report.py": {"persist": _DERIVED},
    "repositories/capture_inbox.py": {"insert_turns": _NEW},
    "repositories/erased_turns.py": {
        "_write": ("copies", "the erase claim and the retention write, also to the captured turn"),
        "claim_loose_turns": (
            "copies",
            "the stored place of a captured turn becomes its project before the delete takes it",
        ),
    },
    "repositories/restatement.py": {"place_claim": _DERIVED, "hand_over": _DERIVED},
    "repositories/session_memory.py": {
        "_archive_deleted": ("copies", "the archive row takes the place of the memory row"),
        "apply_decay": _NO_PLACE,
        "insert_memories": ("copies", "carry_places reads the captured turn after the insert"),
        "reinforce_fact": _NO_PLACE,
        "supersede_memory": _NO_PLACE,
    },
    "repositories/stored_places.py": {
        "carry_places": ("copies", "from the captured turn to the memory row"),
        "forget_places": ("drops", "the delete of a project clears the place"),
    },
    "shared/data_migration.py": {
        "_PostgresBackend.import_window": (
            "drops",
            "it copies the columns of _copy_columns, which leave the place out",
        ),
        "_PostgresBackend.write_record": _OTHER_TABLE,
        "_copy_columns": (
            "drops",
            "the source is an older database with no such column (TARGET_ONLY_COLUMNS)",
        ),
        "_vector_columns": ("drops", "it names the vector columns and copies no row"),
    },
    "shared/models.py": {
        "_create_session_memory_fts": ("drops", "the full-text index holds the text only")
    },
    "shared/platform/migrations.py": {
        "_add_missing_sqlite_columns": ("copies", "it adds each new column to an older file")
    },
    "shared/platform/sqlite_ids.py": {
        "_replace_table": ("copies", "the rebuild copies each stored column of the file"),
        "_start_above_the_known_ids": _OTHER_TABLE,
    },
}


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else None


def _values_calls(call: ast.AST, parents: dict[ast.AST, ast.AST]) -> Iterator[ast.Call]:
    """The ``.values(...)`` calls of the statement that *call* starts."""
    node = call
    while isinstance(step := parents.get(node), ast.Attribute):
        outer = parents[step]
        if step.attr == "values" and isinstance(outer, ast.Call):
            yield outer
        node = outer


def _is_copy(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and bool(re.search(r"\bINSERT INTO\b", node.value))
    if isinstance(node, ast.Attribute):
        return node.attr == "columns" and _name(node.value) == "table"
    if not isinstance(node, ast.Call):
        return False
    callee, first = _name(node.func), _name(node.args[0]) if node.args else None
    if callee in _MAKERS:
        return True
    if callee in _INSERTS:
        return first in _MODELS | {"model"}
    if callee != "update" or first not in _MODELS | {"model"}:
        return False
    values = list(_values_calls(node, parents))
    # With no values the statement takes its rows as data.
    return not values or any(
        value.args or any(k.arg is None or k.arg in _PLACING for k in value.keywords)
        for value in values
    )


def scan(source: str) -> set[str]:
    """The functions of *source* that make, copy or move a row."""
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found = set()
    for node in ast.walk(tree):
        if not _is_copy(node, parents):
            continue
        names, step = [], node
        while (step := parents.get(step)) is not None:
            if isinstance(step, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.append(step.name)
        found.add(".".join(reversed(names)) or "<module>")
    return found


def test_each_copy_of_a_row_says_what_happens_to_the_place() -> None:
    found = {
        path.relative_to(_ROOT).as_posix(): functions
        for path in _ROOT.rglob("*.py")
        if "migrations" not in path.relative_to(_ROOT).parts
        and (functions := scan(path.read_text(encoding="utf-8")))
    }

    assert found == {path: set(entries) for path, entries in CENSUS.items()}


def test_each_entry_says_copies_or_drops_and_why() -> None:
    entries = [entry for functions in CENSUS.values() for entry in functions.values()]

    assert all(kind in ("copies", "drops") and reason for kind, reason in entries)


@pytest.mark.parametrize(
    "source",
    [
        "def f(row):\n    return SessionMemory(project=row.project)\n",
        "async def f(s, rows):\n    await insert_memories(s, rows)\n",
        "async def f(s, rows):\n    await s.execute(insert(SessionMemoryArchive), rows)\n",
        "async def f(s, rows):\n    await s.execute(update(MemoryCaptureTurn), rows)\n",
        "async def f(s):\n    await s.execute(update(SessionMemory).values(project='/p'))\n",
        "async def f(s, v):\n    await s.execute(update(model).where(x).values(v))\n",
        "def f(c):\n    c.execute('INSERT INTO session_memory SELECT * FROM old')\n",
        "def f(table):\n    return [c.name for c in table.columns]\n",
    ],
)
def test_the_scan_finds_a_new_copy(source: str) -> None:
    assert scan(source) == {"f"}


def test_the_scan_passes_an_update_of_another_column() -> None:
    source = "async def f(s):\n    await s.execute(update(SessionMemory).values(tier='x'))\n"

    assert scan(source) == set()
