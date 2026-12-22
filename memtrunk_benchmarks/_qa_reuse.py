"""Import one case from a finished store into a new store, and prove that the rows stayed the same.

The import copies the rows of one ``store_user`` from the SQLite file of a source into the SQLite
file of the destination run. It uses SQL text only. It reads the source file read-only and never
writes to it. The destination already has its schema, and the import never creates it.

Every id of the source gets a new id in the destination. The new id is the highest id that the
destination table holds, plus the rank of the old id among the rows of the user. A reference to an
id gets the new id of the row it names. One transaction covers all tables.

Inside the transaction the import computes a digest of the new rows. It compares the digest with the
digest of the source rows. The digest uses the rank of an id, never the id itself. So it does not
depend on the ids that the destination had before. A difference rolls the transaction back and
leaves the destination unchanged.

The digest leaves out the state that recall writes: the ``accessCount`` and ``lastAccessedAt``
columns of ``session_memory`` and the table ``memory_recall_stat``. A recall after the ingest
changes them, so a digest that included them would refuse a later copy of the same case. The copy
still carries them unchanged, and the row counts of the result still list ``memory_recall_stat``.

A source that has a recorded ``corpusSha256`` must match it. A source without one gets only a check
of the copy: the source digest must equal the destination digest. A corrupt source passes this
check.

The JSONL rows of the run directory follow the commit: the summarizer calls, the gold map and, last,
the ingest row. A crash before the ingest row leaves a state that a new import repairs.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NamedTuple
from urllib.parse import quote

from . import _qa_catalog, _qa_store

BUSY_TIMEOUT_S: Final = 60
_ADDED_KEYS: Final = ("reusedFrom", "corpusSha256")


class ReuseRefused(Exception):
    """The import stops and the destination stays unchanged. The message is safe to print."""


@dataclass(frozen=True)
class _Table:
    name: str
    scope: str
    order: str
    id: str | None = None
    refs: tuple[tuple[str, str], ...] = ()
    json_refs: tuple[tuple[str, str], ...] = ()


_OWNER = '"userId" = :su'
# The tables that the import copies, parents first. A scope names its schema with {schema}, so one
# text serves the source and the destination. The mention table has no index on its userId column,
# so its scope goes through the entity index.
TABLES: Final = (
    _Table("memory_capture_turn", _OWNER, "id", id="id"),
    _Table(
        "session_memory",
        _OWNER,
        "id",
        id="id",
        refs=(("sessionContentId", "memory_capture_turn"), ("supersededBy", "session_memory")),
        json_refs=(("sourceIds", "session_memory"),),
    ),
    _Table("memory_entity", _OWNER, "id", id="id"),
    _Table("memory_concept", _OWNER, "id", id="id", refs=(("memoryId", "session_memory"),)),
    _Table(
        "memory_entity_mention",
        '"entityId" IN (SELECT id FROM {schema}.memory_entity WHERE "userId" = :su)',
        "id",
        id="id",
        refs=(("entityId", "memory_entity"), ("memoryId", "session_memory")),
    ),
    _Table(
        "memory_relation",
        _OWNER,
        "id",
        id="id",
        refs=(
            ("sourceEntityId", "memory_entity"),
            ("targetEntityId", "memory_entity"),
            ("supersededBy", "memory_relation"),
        ),
        json_refs=(("sourceMemoryIds", "session_memory"),),
    ),
    _Table("consolidation_job", _OWNER, "id", id="id"),
    _Table(
        "consolidation_job_progress",
        '"jobId" IN (SELECT id FROM {schema}.consolidation_job WHERE "userId" = :su)',
        '"jobId"',
        refs=(("jobId", "consolidation_job"),),
    ),
    _Table("memory_principal_project", _OWNER, '"userId", project'),
    _Table("digest_spend_daily", _OWNER, '"userId", "bucketDay"'),
    _Table("memory_recall_stat", _OWNER, 'bucket, "userId", project, metric, "key"'),
)
COPIED: Final = tuple(table.name for table in TABLES)

# What recall writes after the ingest. ``record_access`` bumps the two columns, and
# ``recall_stat.record_summary`` adds to the table. A recall with a session id also writes
# ``memory_injection_event``, but ``_EMPTY_SCOPES`` refuses a source that holds such rows. The
# other writers of a copied table belong to enrichment, consolidation and the dedup sweep, which
# end with the ingest.
_RECALL_COLUMNS: Final = {"session_memory": frozenset({"accessCount", "lastAccessedAt"})}
_RECALL_TABLES: Final = frozenset({"memory_recall_stat"})

# The user scoped tables of the memory purge that the import does not copy. A case must hold no row
# in them, because the import does not know how to map such a row.
_EMPTY_SCOPES: Final = (
    *(
        (name, _OWNER)
        for name in (
            "memory_agent_report",
            "memory_usefulness_crosscheck",
            "memory_usefulness_backfill_item",
            "session_memory_chunk",
            "session_memory_archive",
            "usefulness_tool_excerpt",
            "memory_dedup_label",
            "subagent_turn_fact_run",
            "project_memory_source",
            "memory_project_share",
            "user_summarizer_config",
            "memory_service_api_key",
            "memory_injection_event",
            "memory_injection_query",
            "memory_label_stat",
            "memory_recall_total",
            "usefulness_settlement",
            "memory_usefulness_label",
            "memory_usefulness_judgement",
        )
    ),
    ("memory_event", '"subjectUserId" = :su'),
    (
        "memory_injection_signal",
        '"eventId" IN (SELECT id FROM {schema}.memory_injection_event WHERE "userId" = :su)',
    ),
)
MUST_BE_EMPTY: Final = tuple(name for name, _ in _EMPTY_SCOPES)


class TableDigest(NamedTuple):
    rows: int
    sha256: str


@dataclass(frozen=True, slots=True)
class CaseDigest:
    """The digest of the rows of one case: one for each table and one for all tables.

    ``fts_rows`` counts the full text index entries of the session memory rows. It is set only for
    a destination check."""

    tables: dict[str, TableDigest]
    sha256: str
    fts_rows: int | None = None


@dataclass(frozen=True, slots=True)
class ImportResult:
    case_id: str
    store_user: str
    rows: dict[str, int]
    digest: str
    summarizer_rows: int
    gold_copied: bool
    fts_rows: int | None
    seconds: float


def _uri(path: Path, mode: str) -> str:
    return f"file:{quote(str(path))}?mode={mode}"


def _frozen_uri(path: Path) -> str:
    """The URI that opens a finished store read-only and immutable.

    An immutable open ignores the write-ahead log. A log with content holds commits that the file
    lacks, so the import refuses such a source."""
    wal = path.with_name(f"{path.name}-wal")
    if wal.is_file() and wal.stat().st_size:
        raise ReuseRefused(f"{path}: the write-ahead log holds data, so the source is not final")
    return _uri(path, "ro&immutable=1")


def _fetch(
    conn: sqlite3.Connection, schema: str, table: _Table, store_user: str
) -> tuple[list[str], list[tuple[Any, ...]]]:
    scope = table.scope.format(schema=schema)
    try:
        cursor = conn.execute(
            f"SELECT * FROM {schema}.{table.name} WHERE {scope} ORDER BY {table.order}",
            {"su": store_user},
        )
        return [column[0] for column in cursor.description], cursor.fetchall()
    except sqlite3.OperationalError as exc:
        raise ReuseRefused(f"{table.name}: the rows cannot be read ({exc})") from exc


def _resolve(ids: dict[int, int], value: Any, table: str, column: str) -> int:
    if type(value) is not int or (new := ids.get(value)) is None:
        raise ReuseRefused(f"{table}.{column}: the id {value!r} names no row of the case")
    return new


def _id_list(text: Any, table: str, column: str) -> Any:
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        raise ReuseRefused(f"{table}.{column}: the value is not a JSON list") from None
    if parsed is not None and not isinstance(parsed, list):
        raise ReuseRefused(f"{table}.{column}: the value is not a JSON list")
    return parsed


def _translated(
    conn: sqlite3.Connection,
    schema: str,
    store_user: str,
    base: Callable[[str], int],
    maps: dict[str, dict[int, int]],
) -> Iterator[tuple[_Table, list[str], list[tuple[Any, ...]]]]:
    """The rows of each table with every id and reference moved to ``base + rank``.

    A parent table comes before its children, so the map of a parent is ready for them. The caller
    can insert the rows of one table before it asks for the next. *maps* fills with the new id of
    each old id for every table that has an id column."""
    for table in TABLES:
        columns, rows = _fetch(conn, schema, table, store_user)
        position = columns.index(table.id) if table.id else None
        if position is not None:
            offset = base(table.name)
            maps[table.name] = {row[position]: offset + n for n, row in enumerate(rows, 1)}
        refs = [(columns.index(name), parent, name) for name, parent in table.refs]
        json_refs = [(columns.index(name), parent, name) for name, parent in table.json_refs]
        moved = []
        for row in rows:
            new = list(row)
            if position is not None:
                new[position] = maps[table.name][row[position]]
            for index, parent, name in refs:
                if row[index] is not None:
                    new[index] = _resolve(maps[parent], row[index], table.name, name)
            for index, parent, name in json_refs:
                if row[index] is not None and (ids := _id_list(row[index], table.name, name)):
                    new[index] = json.dumps(
                        [_resolve(maps[parent], value, table.name, name) for value in ids]
                    )
            moved.append(tuple(new))
        yield table, columns, moved


def _encode(value: Any) -> str:
    """A text for one value that names its type, so 1, 1.0, "1" and b"1" never meet."""
    if value is None:
        return "n"
    if isinstance(value, bytes):
        return f"b:{value.hex()}"
    if isinstance(value, float):
        return f"f:{value!r}"
    if isinstance(value, int):
        return f"i:{value}"
    return f"s:{value}"


def _fts_rows(conn: sqlite3.Connection, schema: str, store_user: str) -> int | None:
    if not conn.execute(
        f"SELECT 1 FROM {schema}.sqlite_master WHERE name = 'session_memory_fts_docsize'"
    ).fetchone():
        return None
    (count,) = conn.execute(
        f"SELECT count(*) FROM {schema}.session_memory_fts_docsize "
        f'WHERE id IN (SELECT id FROM {schema}.session_memory WHERE "userId" = :su)',
        {"su": store_user},
    ).fetchone()
    return count


def _digest(
    conn: sqlite3.Connection, schema: str, store_user: str, *, fts: bool = False
) -> CaseDigest:
    tables: dict[str, TableDigest] = {}
    for table, columns, rows in _translated(conn, schema, store_user, lambda _: 0, {}):
        sha = hashlib.sha256(f"{table.name}\n{len(rows)}\n".encode())
        if table.name not in _RECALL_TABLES:
            skipped = _RECALL_COLUMNS.get(table.name, frozenset())
            kept = [i for i, name in enumerate(columns) if name not in skipped]
            for row in rows:
                line = json.dumps([_encode(row[i]) for i in kept], separators=(",", ":"))
                sha.update(line.encode() + b"\n")
        tables[table.name] = TableDigest(len(rows), sha.hexdigest())
    entries = "".join(
        f"{name}:{t.rows}:{t.sha256}\n"
        for name, t in sorted(tables.items())
        if name not in _RECALL_TABLES
    )
    return CaseDigest(
        tables,
        hashlib.sha256(entries.encode()).hexdigest(),
        _fts_rows(conn, schema, store_user) if fts else None,
    )


def case_digest(db_path: Path, store_user: str, *, read_only: bool = True) -> CaseDigest:
    """The digest of the rows of *store_user* in the database file *db_path*.

    With *read_only* the file opens read-only and immutable, which suits a finished store. Without
    it the file opens in its normal mode, which suits a database that other code can write."""
    uri = _frozen_uri(db_path) if read_only else _uri(db_path, "rw")
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
        return _digest(conn, "main", store_user)


def _same(expected: CaseDigest, actual: CaseDigest) -> None:
    for name, digest in expected.tables.items():
        if actual.tables.get(name) != digest:
            raise ReuseRefused(
                f"{name}: the imported rows differ from the source rows "
                f"({digest.rows} source rows, {actual.tables[name].rows} imported)"
            )
    if expected.sha256 != actual.sha256:
        raise ReuseRefused("the digest of the imported rows differs from the digest of the source")
    if actual.fts_rows is not None and actual.fts_rows != actual.tables["session_memory"].rows:
        raise ReuseRefused(
            f"session_memory_fts: {actual.fts_rows} index entries for "
            f"{actual.tables['session_memory'].rows} rows"
        )


def _check_schema(conn: sqlite3.Connection) -> None:
    for table in TABLES:
        columns = {
            schema: [row[1] for row in conn.execute(f'PRAGMA {schema}.table_info("{table.name}")')]
            for schema in ("main", "src")
        }
        if not columns["main"] or not columns["src"]:
            raise ReuseRefused(f"{table.name}: the source or the destination has no such table")
        if columns["main"] != columns["src"]:
            raise ReuseRefused(
                f"{table.name}: the columns of the source and the destination differ"
            )


def _check_no_other_rows(conn: sqlite3.Connection, schema: str, store_user: str) -> None:
    for name, scope in _EMPTY_SCOPES:
        if not conn.execute(
            f"SELECT 1 FROM {schema}.sqlite_master WHERE type = 'table' AND name = ?", (name,)
        ).fetchone():
            continue
        (count,) = conn.execute(
            f"SELECT count(*) FROM {schema}.{name} WHERE {scope.format(schema=schema)}",
            {"su": store_user},
        ).fetchone()
        if count:
            raise ReuseRefused(
                f"{name}: the case has {count} rows in a table that the import does not copy"
            )


def _delete_user(conn: sqlite3.Connection, store_user: str) -> None:
    """Remove what an earlier import of this user left. Children go before their parents."""
    for table in reversed(TABLES):
        conn.execute(
            f"DELETE FROM main.{table.name} WHERE {table.scope.format(schema='main')}",
            {"su": store_user},
        )


def _copy(
    entry: _qa_catalog.Entry, dest_db: Path, expected: CaseDigest, gold: dict[str, Any] | None
) -> tuple[CaseDigest, dict[str, Any] | None]:
    """Copy the rows in one transaction. Return the digest of the new rows and the new gold row.

    The gold row is ready before the commit, so a gold map that does not fit stops the import."""
    if not dest_db.is_file():
        raise ReuseRefused(f"{dest_db}: the destination store has no database file")
    user = entry.store_user
    conn = sqlite3.connect(
        _uri(dest_db, "rw"), uri=True, timeout=BUSY_TIMEOUT_S, isolation_level=None
    )
    with contextlib.closing(conn):
        conn.execute("ATTACH DATABASE ? AS src", (_frozen_uri(entry.db_path),))
        _check_schema(conn)
        _check_no_other_rows(conn, "src", user)
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise ReuseRefused(
                f"{dest_db}: the destination database is locked, nothing changed ({exc})"
            ) from exc
        try:
            _delete_user(conn, user)
            maps: dict[str, dict[int, int]] = {}

            def highest(name: str) -> int:
                return conn.execute(f"SELECT COALESCE(MAX(id), 0) FROM main.{name}").fetchone()[0]

            for table, columns, rows in _translated(conn, "src", user, highest, maps):
                if rows:
                    names = ", ".join(f'"{column}"' for column in columns)
                    marks = ", ".join("?" * len(columns))
                    conn.executemany(
                        f"INSERT INTO main.{table.name} ({names}) VALUES ({marks})", rows
                    )
            new_gold = None if gold is None else _remap_gold(entry, gold, maps["session_memory"])
            actual = _digest(conn, "main", user, fts=True)
            _same(expected, actual)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    return actual, new_gold


@functools.lru_cache(maxsize=8)
def _cached_rows(path: str, mtime_ns: int, size: int) -> dict[str, dict[str, Any]]:
    return _qa_store.load_rows(Path(path))


def _source_rows(path: Path) -> dict[str, dict[str, Any]]:
    """The rows of a JSONL file of a source. A caller never changes them."""
    if not path.is_file():
        return {}
    stat = path.stat()
    return _cached_rows(str(path), stat.st_mtime_ns, stat.st_size)


def gold_for(entry: _qa_catalog.Entry) -> dict[str, Any] | None:
    """The gold row of the case in the source run directory, or None when it holds none."""
    return _source_rows(entry.run_dir / "gold.jsonl").get(entry.store_user)


def _canonical(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _remap_gold(
    entry: _qa_catalog.Entry, gold: dict[str, Any], ids: dict[int, int]
) -> dict[str, Any]:
    try:
        refs = {str(ids[int(key)]): ref for key, ref in gold["refs"].items()}
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ReuseRefused(
            f"{entry.case_id}: the gold map names a memory id that the case does not hold ({exc})"
        ) from exc
    return {**gold, "refs": refs}


def _without_added(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in _ADDED_KEYS}


def _write_rows(
    run: _qa_store.RunDir,
    entry: _qa_catalog.Entry,
    summarizer: list[dict[str, Any]],
    gold: dict[str, Any] | None,
    digest: str,
) -> None:
    """Write the JSONL rows. A stale row of an earlier try goes first, the ingest row comes last."""
    case = entry.case_id
    run.discard("summarizer_calls", lambda row: row.get("case") == case)
    run.discard("gold", lambda row: row["id"] == entry.store_user)
    for row in summarizer:
        run.append("summarizer_calls", row)
    if gold is not None:
        run.append("gold", gold)
    written = [row for row in run.rows("summarizer_calls").values() if row.get("case") == case]
    if list(map(_canonical, written)) != list(map(_canonical, summarizer)):
        raise ReuseRefused(
            f"{case}: the summarizer rows in the run directory differ from the source"
        )
    ingest = {
        **entry.ingest_row,
        "reusedFrom": {
            "runDir": _qa_catalog.label(entry.run_dir, entry.kind),
            "manifestSha256": entry.manifest_sha256,
            "storeUser": entry.store_user,
        },
        "corpusSha256": digest,
    }
    run.append("ingest", ingest)
    if _canonical(_without_added(run.rows("ingest")[case])) != _canonical(
        _without_added(entry.ingest_row)
    ):
        run.discard("ingest", lambda row: row["id"] == case)
        raise ReuseRefused(f"{case}: the ingest row in the run directory differs from the source")


def import_case(
    entry: _qa_catalog.Entry, dest_dir: Path, *, run: _qa_store.RunDir | None = None
) -> ImportResult:
    """Copy one case of a finished store into the store of the run directory *dest_dir*.

    Pass *run* when the caller already holds the run directory, because it takes an exclusive lock.
    Raise ReuseRefused when the source does not match its recorded digest, when the destination
    already has the case, or when the copied rows differ from the source rows. The destination
    database stays unchanged in each of these cases."""
    started = time.perf_counter()
    source_digest = case_digest(entry.db_path, entry.store_user)
    if not source_digest.tables["session_memory"].rows:
        raise ReuseRefused(f"{entry.case_id}: the source database holds no row of this case")
    if entry.digest is not None and entry.digest != source_digest.sha256:
        raise ReuseRefused(
            f"{entry.case_id}: the source rows do not match the digest that the build recorded"
        )
    summarizer = [
        row
        for row in _source_rows(entry.run_dir / "summarizer_calls.jsonl").values()
        if row.get("case") == entry.case_id
    ]
    with contextlib.ExitStack() as stack:
        held = run or stack.enter_context(_qa_store.RunDir(dest_dir))
        if entry.case_id in held.rows("ingest"):
            raise ReuseRefused(f"{entry.case_id}: the run directory already holds an ingest row")
        gold = gold_for(entry)
        actual, new_gold = _copy(entry, dest_dir / "store" / "benchmark.db", source_digest, gold)
        _write_rows(held, entry, summarizer, new_gold, actual.sha256)
    return ImportResult(
        case_id=entry.case_id,
        store_user=entry.store_user,
        rows={name: digest.rows for name, digest in actual.tables.items()},
        digest=actual.sha256,
        summarizer_rows=len(summarizer),
        gold_copied=gold is not None,
        fts_rows=actual.fts_rows,
        seconds=round(time.perf_counter() - started, 3),
    )
