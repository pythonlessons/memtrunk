"""``entities prune``: the dry run, the delete, the user limit and the exit codes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import __main__ as cli
from memtrunk_memory.repositories import entity_cleanup
from memtrunk_memory.shared.models import (
    MemoryBase,
    MemoryEntity,
    MemoryEntityMention,
    MemoryRelation,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches
from tests.test_entity_orphan_cleanup import _entity, _memory, _mention, _relation, _store

_GONE = 900  # no memory row has this id
_DAY = "2026-03-0{}T00:00:00.000Z"


async def _seed() -> dict[str, int]:
    """One used and one unused row of each kind for the user "a", and an unused entity of "b".
    Return the ids of the entities by name."""
    live, theirs = await _store(_memory(ts=_DAY.format(3)), _memory(userId="b"))
    names = (
        "dead-source", "dead-target", "mixed-source", "mixed-target", "live-source",
        "live-target", "empty-source", "empty-target", "idle", "dead-mention", "half-dead",
        "used", "foreign",
    )  # fmt: skip
    ids = dict(zip(names, await _store(*(_entity(name) for name in names)), strict=True))
    _, other_used = await _store(
        _entity("other-idle", user_id="b"), _entity("other-used", user_id="b")
    )
    await _store(_mention(other_used, theirs, user_id="b"))
    mixed = _relation(ids["mixed-source"], ids["mixed-target"], live)
    mixed.sourceMemoryIds = [live, _GONE]
    empty = _relation(ids["empty-source"], ids["empty-target"], live)
    empty.sourceMemoryIds = []
    await _store(
        _relation(ids["dead-source"], ids["dead-target"], _GONE),
        mixed,
        _relation(ids["live-source"], ids["live-target"], live),
        empty,
        _mention(ids["dead-mention"], _GONE),
        _mention(ids["half-dead"], _GONE + 1),
        _mention(ids["half-dead"], live),
        _mention(ids["used"], live),
        _mention(ids["foreign"], theirs),  # the memory of another user
        _mention(10_000, _GONE + 2),  # an entity that has no row
    )
    return ids


_KEPT = {
    "mixed-source", "mixed-target", "live-source", "live-target", "empty-source",
    "empty-target", "half-dead", "used",
}  # fmt: skip
_UNUSED = (1, 4, 5)  # relations, mentions, entities of "a"


async def _rows() -> dict[str, list[tuple[Any, ...]]]:
    async with get_memory_sessionmaker()() as session:
        return {
            table.name: sorted(
                (tuple(row) for row in await session.execute(select(table))), key=repr
            )
            for table in MemoryBase.metadata.sorted_tables
        }


async def _entities(user: str = "a") -> dict[str, tuple[int, str, str]]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(select(MemoryEntity).where(MemoryEntity.userId == user))
        return {r.normalizedName: (r.mentionCount, r.firstSeenTs, r.lastSeenTs) for r in rows}


async def _ids(user: str) -> dict[str, int]:
    async with get_memory_sessionmaker()() as session:
        rows = await session.scalars(select(MemoryEntity).where(MemoryEntity.userId == user))
        return {r.normalizedName: r.id for r in rows}


async def _prune(*, users: list[str] | None = None, delete: bool = False) -> dict[str, tuple]:
    results = await entity_cleanup.prune(get_memory_sessionmaker(), users=users, delete=delete)
    return {r.user_id: (r.relations, r.mentions, r.entities) for r in results}


async def test_the_dry_run_counts_and_changes_no_row(db_engine):
    await _seed()
    before = await _rows()

    assert await _prune() == {"a": _UNUSED, "b": (0, 0, 1)}

    assert await _rows() == before


@pytest.mark.parametrize("batch", [1, 500])
async def test_delete_removes_the_unused_rows_only(db_engine, monkeypatch, batch):
    monkeypatch.setattr(entity_cleanup, "_BATCH", batch)
    ids = await _seed()
    used = await _entities()

    assert await _prune(delete=True) == {"a": _UNUSED, "b": (0, 0, 1)}

    entities = await _entities()
    assert set(entities) == _KEPT
    assert set(await _entities("b")) == {"other-used"}
    # A used row does not change, not even its wrong count.
    assert {name: entities[name] for name in _KEPT - {"half-dead"}} == {
        name: used[name] for name in _KEPT - {"half-dead"}
    }
    # An entity that lost a dead mention gets the values of its memory.
    assert entities["half-dead"] == (1, _DAY.format(3), _DAY.format(3))
    async with get_memory_sessionmaker()() as session:
        sources = await session.scalars(select(MemoryRelation.sourceMemoryIds))
        assert sorted(map(len, sources)) == [0, 1, 2]
        mentions = await session.scalars(select(MemoryEntityMention.entityId))
        kept = [ids["half-dead"], ids["used"]]
        assert sorted(mentions) == sorted([*kept, (await _ids("b"))["other-used"]])
    after = await _rows()
    assert await _prune(delete=True) == {"a": (0, 0, 0), "b": (0, 0, 0)}
    assert await _rows() == after


@pytest.mark.parametrize("delete", [False, True])
async def test_the_user_option_limits_the_scope(db_engine, delete):
    await _seed()

    results = await entity_cleanup.prune(get_memory_sessionmaker(), users=["b", "b"], delete=delete)

    assert [(r.user_id, r.entities) for r in results] == [("b", 1)]
    assert set(await _entities()) > _KEPT
    assert ("other-idle" in await _entities("b")) is not delete


@pytest.mark.parametrize("delete", [False, True])
async def test_a_user_with_only_a_mention_or_only_a_relation_is_found(db_engine, delete):
    await _store(_mention(1, _GONE, user_id="mentions-only"))
    await _store(_relation(1, 2, _GONE, user_id="relations-only"))

    assert await _prune(delete=delete) == {
        "mentions-only": (0, 1, 0),
        "relations-only": (1, 0, 0),
    }


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()


def _main(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


def test_the_command_prints_counts_and_no_name(database, capsys):
    assert _main("db", "upgrade") == 0
    capsys.readouterr()

    assert _main("entities", "prune", "--user", "a") == 0

    out = capsys.readouterr().out
    assert "relations=0 mentions=0 entities=0" in out
    assert "dry run: nothing changed" in out
    assert _main("entities", "prune", "--delete") == 0
    assert "deleted" in capsys.readouterr().out


def test_the_command_passes_its_options(database, monkeypatch, capsys):
    seen: list[dict[str, Any]] = []

    async def prune(_sm: Any, **kwargs: Any) -> list[entity_cleanup.Unused]:
        seen.append(kwargs)
        return [
            entity_cleanup.Unused("a", 1, 2, 3),
            entity_cleanup.Unused("user-b", skipped=True),
            entity_cleanup.Unused("user-c"),
        ]

    monkeypatch.setattr(entity_cleanup, "prune", prune)

    assert _main("entities", "prune") == 2
    assert _main("entities", "prune", "--user", "a", "--user", "b", "--delete") == 2

    assert seen == [{"users": None, "delete": False}, {"users": ["a", "b"], "delete": True}]
    out = capsys.readouterr().out
    assert "skipped: an erase of this user runs" in out
    assert "user-c" not in out
    assert "relations=1 mentions=2 entities=3" in out


def test_the_command_names_a_database_error_by_type_only(database, capsys):
    assert _main("entities", "prune") == 2
    assert "OperationalError" in capsys.readouterr().err


async def test_a_user_with_a_running_erase_keeps_each_row(db_engine, monkeypatch):
    await _seed()
    before = await _rows()

    async def refused(*_args: Any) -> bool:
        return False

    monkeypatch.setattr(entity_cleanup, "try_writer_lock", refused)

    results = await entity_cleanup.prune(get_memory_sessionmaker(), users=["a"], delete=True)

    assert [(r.skipped, r.relations, r.mentions, r.entities) for r in results] == [(True, 0, 0, 0)]
    assert await _rows() == before
