"""Isolation proof for the stored recall-query text (``memory_injection_query``).

A planted marker in a query is user content: it must live in the query table alone. The runtime
tests plant it through the repository, then sweep every other table (generic, so a future table
is covered automatically) and every sink the erasure paths write to: logs, the admin results and
the audit events. The structural tests pin, by AST, which modules may name the model, import the
repository, or read its content columns, so a new reader of the text has to be added here on
purpose.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path

from sqlalchemy import select

import memtrunk_memory
from memtrunk_memory import service_workers
from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.repositories import memory_injection_query as store
from memtrunk_memory.repositories import purge
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryInjectionEvent,
    MemoryInjectionQuery as Row,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

MARKER = "QUERY-ISOLATION-MARKER-3d8e-heron-basalt-7712"
TS = "2026-10-15T10:00:00.000Z"
QUERY_TABLE = Row.__tablename__
MODEL = Row.__name__
CONTENT_COLUMNS = frozenset({"text", "sha256"})
PACKAGE = Path(memtrunk_memory.__file__).parent

MODEL_USERS = frozenset(
    {
        "shared/models.py",
        "repositories/memory_injection_query.py",
        "repositories/principals.py",
        "repositories/purge.py",
        "shared/data_migration.py",
    }
)
REPOSITORY_USERS = frozenset(
    {
        "admin/projects.py",
        "injection/recall_injection.py",
        "repositories/principals.py",
        "repositories/session_erasure.py",
        "service_workers.py",
    }
)
TEXT_REFERENCES = (
    MODEL_USERS
    | REPOSITORY_USERS
    | {
        "migrations/versions/0007_memory_injection_query.py",
        "migrations/versions/0008_admin_memory_layers.py",
        "repositories/injection_event.py",
    }
)


def package_logs(caplog) -> str:
    """The package's own log lines: the SQL driver loggers echo bound parameters at DEBUG."""
    return "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("memtrunk_memory"))


def actor(user_id: str = "a") -> MemoryActor:
    return MemoryActor(
        user_id=user_id,
        role="member",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


async def plant(event_id: int = 1) -> None:
    async with get_memory_sessionmaker()() as session:
        session.add_all(
            [
                SessionMemory(
                    userId="a",
                    project="/p",
                    sessionId="s",
                    ts=TS,
                    role="user",
                    content="m",
                    enrichedAt=TS,
                ),
                MemoryInjectionEvent(
                    id=event_id, userId="a", project="/p", sessionId="s", ts=TS, outcome="injected"
                ),
            ]
        )
        await store.record(
            session,
            event_id=event_id,
            user_id="a",
            session_id="s",
            project="/p",
            correlation_id="c1",
            rec={
                "text": f"deploy {MARKER}",
                "chars": 10,
                "rawChars": 10,
                "capChars": 100,
                "truncated": False,
                "sha256": "0" * 64,
                "version": 1,
                "path": "eager",
                "multiHop": False,
                "timeWindow": False,
            },
        )
        await session.commit()


async def test_the_marker_is_stored_in_the_query_table_and_nowhere_else(db_engine):
    await plant()
    async with get_memory_sessionmaker()() as session:
        assert MARKER in (await session.scalar(select(Row.text)))
        for table in MemoryBase.metadata.sorted_tables:
            if table.name == QUERY_TABLE:
                continue
            rows = (await session.execute(select(table))).all()
            assert MARKER not in repr(rows), f"marker leaked into {table.name}"


async def test_erasure_results_audit_events_and_logs_carry_counts_never_the_text(db_engine, caplog):
    caplog.set_level(logging.DEBUG, logger="memtrunk_memory")
    await plant()
    session_result = await memory_admin_call(
        "sessions.erase", actor(), body={"project": "/p", "sessionIds": ["s"]}
    )
    await plant(2)
    project_result = await memory_admin_call("projects.delete", actor(), body={"project": "/p"})
    await plant(3)
    report = await purge.purge_user(get_memory_sessionmaker(), "a")
    seen = [repr(session_result), repr(project_result), repr(report)]
    assert session_result.body["deleted"]["memory_injection_query"] == 1
    assert project_result.body["deletedRecallQueries"] == 1
    assert report.deleted["memory_injection_query"] == 1
    assert MARKER not in " ".join(seen)
    assert MARKER not in package_logs(caplog)


async def test_the_sweep_logs_never_carry_the_text(db_engine, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG, logger="memtrunk_memory")
    monkeypatch.setattr(
        knob_store,
        "_cache",
        {"memoryInjectionEventRetentionDays": 1, "memoryCaptureRetentionDays": 1},
    )
    await plant()
    async with get_memory_sessionmaker()() as session:
        (row,) = await session.scalars(select(Row))
        row.createdAt = "2020-01-01T00:00:00.000Z"
        await session.commit()
    await service_workers._prune_recall_queries()
    async with get_memory_sessionmaker()() as session:
        assert await session.scalar(select(Row.id)) is None
    assert MARKER not in package_logs(caplog)


def sources() -> dict[str, tuple[Path, ast.Module]]:
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        found[path.relative_to(PACKAGE).as_posix()] = (
            path,
            ast.parse(path.read_text(encoding="utf-8")),
        )
    return found


def names_model(tree: ast.Module) -> bool:
    return any(
        (isinstance(n, ast.ImportFrom) and any(a.name == MODEL for a in n.names))
        or (isinstance(n, ast.ClassDef) and n.name == MODEL)
        or (isinstance(n, ast.Name) and n.id == MODEL)
        or (isinstance(n, ast.Attribute) and n.attr == MODEL)
        for n in ast.walk(tree)
    )


def imports_repository(tree: ast.Module) -> bool:
    return any(
        isinstance(n, ast.ImportFrom)
        and (
            n.module is not None
            and n.module.rsplit(".", 1)[-1] == QUERY_TABLE
            or any(a.name == QUERY_TABLE for a in n.names)
        )
        for n in ast.walk(tree)
    )


def model_aliases(tree: ast.Module) -> set[str]:
    return {MODEL} | {
        a.asname
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom)
        for a in n.names
        if a.name == MODEL and a.asname
    }


def reads_content(tree: ast.Module) -> bool:
    aliases = model_aliases(tree)
    return any(
        isinstance(n, ast.Attribute)
        and n.attr in CONTENT_COLUMNS
        and isinstance(n.value, ast.Name)
        and n.value.id in aliases
        for n in ast.walk(tree)
    )


def test_only_the_allowlisted_modules_name_the_query_model():
    found = {rel for rel, (_path, tree) in sources().items() if names_model(tree)}
    assert found <= MODEL_USERS
    assert "repositories/memory_injection_query.py" in found


def test_only_the_allowlisted_modules_import_the_query_repository():
    found = {rel for rel, (_path, tree) in sources().items() if imports_repository(tree)}
    assert found <= REPOSITORY_USERS
    assert {"admin/projects.py", "repositories/session_erasure.py"} <= found


def test_only_the_allowlisted_modules_mention_the_query_table_at_all():
    found = {
        rel
        for rel, (path, _tree) in sources().items()
        if QUERY_TABLE in path.read_text(encoding="utf-8") or MODEL in path.read_text("utf-8")
    }
    assert found <= TEXT_REFERENCES


def test_no_module_reads_the_query_content_columns():
    assert {rel for rel, (_p, tree) in sources().items() if reads_content(tree)} == set()


def test_the_content_column_detector_fires_on_a_planted_read():
    planted = ast.parse(f"from x import {MODEL} as Q\nvalue = Q.text\n")
    assert reads_content(planted)
    assert not reads_content(ast.parse(f"from x import {MODEL}\nvalue = {MODEL}.userId\n"))


def test_the_query_repository_never_selects_a_content_column():
    tree = sources()["repositories/memory_injection_query.py"][1]
    assert not reads_content(tree)
    selected = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "select"
    ]
    assert all(
        isinstance(arg, ast.Attribute) and arg.attr == "id"
        for call in selected
        for arg in call.args
    ), "the repository stays write-and-erase only: its one select is the pk subselect"
