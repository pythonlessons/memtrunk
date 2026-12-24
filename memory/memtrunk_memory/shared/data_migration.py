"""Copy memory's rows out of a gateway database into memory's own, and prove the copy.

Memory's tables used to live in the gateway's database. ``dry_run`` reports what a copy would do
and writes nothing; ``apply`` copies, verifies and records the verified checksums in the target;
``verify`` re-checks source against target without copying; ``finalize`` erases the source copies
once the record exists and the source still matches it.

Exactness comes first. PostgreSQL to PostgreSQL moves each window through ``COPY ... (FORMAT
text)`` on asyncpg DIRECT connections (never PgBouncer: COPY and the advisory lock need a stable
backend), so ``json``, ``vector`` and ``numeric`` values travel as their server text and are never
round-tripped through Python types. SQLite to SQLite copies through the stdlib driver. Mixed
dialects are refused. Columns are always named, in model order; the generated ``content_tsv``
column exists only in the database, so it is never copied and regenerates itself.

Every comparison is a per-table row count plus an order-independent checksum computed by the same
rule on both sides: the sum of the first 60 bits of the md5 of each row, a row being its columns'
text, length-prefixed so no two rows share a text. ``apply`` is idempotent (``ON CONFLICT DO
NOTHING`` on the primary key, resumable window by window); a source row changed after it was copied
is not updated, so run it while the gateway that wrote the source is stopped, and let ``verify``
catch drift.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import asyncpg
from sqlalchemy import Table
from sqlalchemy.engine import make_url

from alembic.script import ScriptDirectory

from .models import (
    MemoryBase,
    MemoryDataMigration,
    MemoryDedupLabel,
    MemoryFallbackSummarizer,
    MemoryInjectionQuery,
    MemoryRecallTotal,
    MemoryServiceApiKey,
    SessionMemoryArchive,
    SubagentTurnFactRun,
    UsefulnessToolExcerpt,
)
from .platform.logs import logger
from .platform.migrations import (
    MEMORY_MIGRATION_ADVISORY_LOCK_KEY,
    MEMORY_VERSION_TABLE,
    make_memory_alembic_config,
)
from .platform.vector_type import Vector
from .settings import is_reserved_database_name, reachable_database_names
from .vector_codec import decode_json_vector, pack_vector

MARKER_TABLE = MemoryDataMigration.__tablename__

# Tables only the target holds: the marker, the standalone service's own API keys, the instance
# fallback summarizer, the judge tool-excerpt store, the recall-query store, the dedup-label store,
# the session-memory archive, the subagent turn-facts ledger and the recall totals. None ever
# existed in a gateway database, so none has a source to copy from or to erase.
TARGET_ONLY_TABLES = frozenset(
    {
        MARKER_TABLE,
        MemoryServiceApiKey.__tablename__,
        MemoryFallbackSummarizer.__tablename__,
        UsefulnessToolExcerpt.__tablename__,
        MemoryInjectionQuery.__tablename__,
        MemoryDedupLabel.__tablename__,
        SessionMemoryArchive.__tablename__,
        SubagentTurnFactRun.__tablename__,
        MemoryRecallTotal.__tablename__,
    }
)

# Columns a copied table gained after the hand-off. A gateway source never held them, so they are
# neither read from it nor checksummed: the target keeps their closed server defaults.
TARGET_ONLY_COLUMNS = frozenset(
    {
        ("memory_principal", "summarizerFallbackAllowed"),
        ("memory_usefulness_judgement", "samplingDesign"),
        ("memory_usefulness_label", "poolEligible"),
        ("memory_principal", "memoryGrants"),
        ("memory_principal", "memorySelf"),
        ("memory_principal_org", "memoryDefaults"),
        ("memory_principal_project", "judgeAdminValue"),
        ("memory_principal_project", "judgeEnabled"),
        ("memory_principal_project", "judgeDisabled"),
        ("memory_principal_project", "judgeGrantedAt"),
        ("memory_injection_event", "inblockDedup"),
        ("memory_injection_event", "subagentRecallMode"),
        ("memory_injection_event", "recallOrigin"),
        ("memory_usefulness_label", "value"),
        ("memory_usefulness_label", "alreadyKnown"),
        ("memory_usefulness_label", "usefulShare"),
        ("memory_usefulness_label", "possiblyOutdated"),
        ("memory_usefulness_label", "hasDuplicate"),
        ("memory_usefulness_label", "duplicateOfMemoryId"),
        ("memory_usefulness_judgement", "blockEffect"),
        ("session_memory", "agentId"),
        ("consolidation_job", "reviveCount"),
        ("consolidation_job", "deadAt"),
        ("consolidation_job", "reviveNotBefore"),
    }
)

# Tables whose rows are copied: every memory table a gateway database held. ``sorted_tables`` is
# dependency order, so a table's foreign-key parent is always copied first (the backfill run before
# its items).
COPIED_TABLES: tuple[Table, ...] = tuple(
    table for table in MemoryBase.metadata.sorted_tables if table.name not in TARGET_ONLY_TABLES
)

# A sequence is never left below its floor: memory_capture_turn ids start above every id the
# gateway-side table ever issued (the same floor memory's baseline sets).
SEQUENCE_FLOORS = {"memory_capture_turn": 1_000_000_000}
DEFAULT_WINDOW_ROWS = 1000

_SOURCE_VERSION_TABLE = "alembic_version"
_NULL = "∅"


class MigrationRefused(RuntimeError):
    """A guard stopped the command before it changed anything (exit 3)."""


@dataclass(frozen=True, slots=True)
class TableMismatch:
    table: str
    source_count: int
    target_count: int
    source_checksum: str
    target_checksum: str
    first_differing_window: str | None


class MigrationMismatch(RuntimeError):
    """The target does not hold what the source holds (exit 2)."""

    def __init__(self, mismatches: Sequence[TableMismatch]) -> None:
        self.mismatches = tuple(mismatches)
        super().__init__("; ".join(self._describe(m) for m in self.mismatches))

    @staticmethod
    def _describe(m: TableMismatch) -> str:
        window = (
            f", first differing window {m.first_differing_window}"
            if m.first_differing_window
            else ""
        )
        return (
            f"{m.table}: source {m.source_count} rows / {m.source_checksum}, "
            f"target {m.target_count} rows / {m.target_checksum}{window}"
        )


@dataclass(frozen=True, slots=True)
class TableChecksum:
    count: int
    checksum: str


@dataclass(frozen=True, slots=True)
class TableStatus:
    name: str
    source_count: int
    target_count: int | None  # None: the table does not exist in the target yet

    @property
    def rows_to_copy(self) -> int:
        return max(0, self.source_count - (self.target_count or 0))


@dataclass(frozen=True, slots=True)
class MigrationRecord:
    source_fingerprint: str
    source_head: str
    verified_at: str
    tables: dict[str, TableChecksum]

    def as_json(self) -> dict[str, dict[str, Any]]:
        return {name: {"count": t.count, "checksum": t.checksum} for name, t in self.tables.items()}


def database_label(url: str) -> str:
    """The database a URL names: PostgreSQL's database name, SQLite's file name without suffix."""
    parsed = make_url(url)
    if parsed.get_backend_name().startswith("postgresql"):
        return parsed.database or ""
    return Path(parsed.database).stem if parsed.database else ""


def _endpoint_identity(url: str) -> tuple[str, str, int | None, str]:
    parsed = make_url(url)
    if parsed.get_backend_name().startswith("postgresql"):
        return ("postgresql", parsed.host or "", parsed.port or 5432, parsed.database or "")
    return ("sqlite", "", None, str(Path(parsed.database or "").resolve()))


def check_endpoints(source_url: str, target_url: str) -> None:
    """Refuse before any connection: an earlier-product database on either side (additive only: a
    prefix match, so no later derived name slips through), source and target being the same
    database, or two different dialects."""
    for role, url in (("source", source_url), ("target", target_url)):
        for label in (database_label(url), *reachable_database_names(url)):
            if is_reserved_database_name(label):
                raise MigrationRefused(
                    f"refusing {role} database {label!r}: this database name is "
                    f"reserved and off-limits"
                )
    source, target = _endpoint_identity(source_url), _endpoint_identity(target_url)
    if source == target:
        raise MigrationRefused(
            "refusing: source and target are the same database; set MEMORY_DATABASE_URL (or pass "
            "--target-url) to a separate database"
        )
    if source[0] != target[0]:
        raise MigrationRefused(f"refusing: source is {source[0]} but target is {target[0]}")


def source_fingerprint(source_url: str, source_head: str) -> str:
    """Identity of one source: its host, port and database plus its Alembic head."""
    kind, host, port, database = _endpoint_identity(source_url)
    return hashlib.sha256(f"{kind}|{host}|{port}|{database}|{source_head}".encode()).hexdigest()


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _copy_columns(table: Table) -> list[str]:
    return [c.name for c in table.columns if (table.name, c.name) not in TARGET_ONLY_COLUMNS]


def _copy_window_ddl(table: Table) -> str:
    """The staging table holds only the copied columns, with no constraints and no defaults.

    ``LIKE`` would carry a target-only column's NOT NULL into the staging table, where the copy never
    fills it; leaving it out lets the INSERT into the real table apply that column's server default.
    """
    columns = ", ".join(_quote(c) for c in _copy_columns(table))
    return (
        f"CREATE TEMP TABLE memory_copy_window ON COMMIT DROP AS "
        f"SELECT {columns} FROM {_quote(table.name)} WITH NO DATA"
    )


def _primary_key(table: Table) -> list[str]:
    return [column.name for column in table.primary_key.columns]


def _vector_columns(table: Table) -> frozenset[str]:
    return frozenset(c.name for c in table.columns if isinstance(c.type, Vector))


def canonical_vector(value: Any) -> str | None:
    """The hex of the float32 bytes that ``Vector`` stores for *value*, for the SQLite checksum.

    A float32 BLOB is that form already. JSON text from an older file goes through the same
    scaling and rounding as a write (``pack_vector``), so a file converted by ``db upgrade``
    checksums like the copy it came from. A value that is no vector raises ``ValueError``.
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        if len(value) % 4:
            raise ValueError(f"a {len(value)}-byte value is not a float32 vector")
        return value.hex()
    if isinstance(value, str):
        try:
            return pack_vector(decode_json_vector(value)).hex()
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"the text is not a JSON vector: {exc}") from exc
    raise ValueError(f"a {type(value).__name__} value is not a vector")


def row_digest(values: Sequence[str | None]) -> int:
    """The 60-bit digest one row contributes to a table checksum (PostgreSQL computes the same
    number in SQL: ``('x' || substr(md5(...), 1, 15))::bit(60)::bigint``)."""
    text = "|".join(_NULL if v is None else f"{len(v)}:{v}" for v in values)
    return int(hashlib.md5(text.encode()).hexdigest()[:15], 16)


class _Backend(Protocol):
    async def close(self) -> None: ...

    async def version(self, version_table: str) -> str | None: ...

    async def table_exists(self, table: str) -> bool: ...

    async def count(self, table: Table) -> int: ...

    async def checksum(self, table: Table, lo: tuple | None, hi: tuple | None) -> TableChecksum: ...

    def windows(self, table: Table, size: int) -> AsyncIterator[tuple[tuple | None, tuple]]: ...

    async def export_window(self, table: Table, lo: tuple | None, hi: tuple) -> Any: ...

    async def import_window(self, table: Table, payload: Any) -> int: ...

    async def finish_copy(self) -> None: ...

    async def try_lock(self) -> bool: ...

    async def write_record(self, record: MigrationRecord, command_version: str) -> None: ...

    async def read_record(self, fingerprint: str) -> dict[str, TableChecksum] | None: ...

    async def erase(self, tables: Sequence[Table]) -> None: ...


def _range_clause(pk: Sequence[str], lo: tuple | None, hi: tuple | None, *, numbered: bool) -> str:
    columns = ", ".join(_quote(c) for c in pk)
    parts: list[str] = []
    position = 0
    for bound, operator in ((lo, ">"), (hi, "<=")):
        if bound is None:
            continue
        marks = ", ".join(f"${position + i + 1}" if numbered else "?" for i in range(len(pk)))
        position += len(pk)
        parts.append(f"({columns}) {operator} ({marks})")
    return f" WHERE {' AND '.join(parts)}" if parts else ""


def _bound_args(lo: tuple | None, hi: tuple | None) -> list[Any]:
    return [*(lo or ()), *(hi or ())]


class _PostgresBackend:
    def __init__(self, connection: asyncpg.Connection, *, read_only: bool) -> None:
        self._conn = connection
        self._transaction = connection.transaction(readonly=True) if read_only else None

    @classmethod
    async def open(cls, url: str, *, read_only: bool) -> _PostgresBackend:
        parsed = make_url(url)
        connection = await asyncpg.connect(
            host=parsed.host,
            port=parsed.port,
            user=parsed.username,
            password=parsed.password,
            database=parsed.database,
        )
        # The checksum compares float text; fix its precision identically on both sides.
        await connection.execute("SET extra_float_digits = 3")
        backend = cls(connection, read_only=read_only)
        if backend._transaction is not None:
            await backend._transaction.start()
        return backend

    async def close(self) -> None:
        if self._transaction is not None:
            await self._transaction.rollback()
        await self._conn.close()

    async def version(self, version_table: str) -> str | None:
        if not await self.table_exists(version_table):
            return None
        return await self._conn.fetchval(f"SELECT version_num FROM {_quote(version_table)}")

    async def table_exists(self, table: str) -> bool:
        return await self._conn.fetchval("SELECT to_regclass($1) IS NOT NULL", _quote(table))

    async def count(self, table: Table) -> int:
        return await self._conn.fetchval(f"SELECT count(*) FROM {_quote(table.name)}")

    async def checksum(self, table: Table, lo: tuple | None, hi: tuple | None) -> TableChecksum:
        cells = ", ".join(
            f"coalesce(length({_quote(c)}::text)::text || ':' || {_quote(c)}::text, '{_NULL}')"
            for c in _copy_columns(table)
        )
        where = _range_clause(_primary_key(table), lo, hi, numbered=True)
        count, total = await self._conn.fetchrow(
            f"SELECT count(*), coalesce(sum(('x' || substr(md5(concat_ws('|', {cells})), 1, 15))"
            f"::bit(60)::bigint::numeric), 0)::text FROM {_quote(table.name)}{where}",
            *_bound_args(lo, hi),
        )
        return TableChecksum(count, total)

    async def windows(self, table: Table, size: int) -> AsyncIterator[tuple[tuple | None, tuple]]:
        pk = _primary_key(table)
        columns = ", ".join(_quote(c) for c in pk)
        lo: tuple | None = None
        while rows := await self._conn.fetch(
            f"SELECT {columns} FROM {_quote(table.name)}{_range_clause(pk, lo, None, numbered=True)} "
            f"ORDER BY {columns} LIMIT {size}",
            *_bound_args(lo, None),
        ):
            hi = tuple(rows[-1])
            yield lo, hi
            lo = hi

    async def export_window(self, table: Table, lo: tuple | None, hi: tuple) -> bytes:
        pk = _primary_key(table)
        columns = ", ".join(_quote(c) for c in _copy_columns(table))
        buffer = io.BytesIO()
        await self._conn.copy_from_query(
            f"SELECT {columns} FROM {_quote(table.name)}{_range_clause(pk, lo, hi, numbered=True)} "
            f"ORDER BY {', '.join(_quote(c) for c in pk)}",
            *_bound_args(lo, hi),
            output=buffer,
            format="text",
        )
        return buffer.getvalue()

    async def import_window(self, table: Table, payload: bytes) -> int:
        columns = _copy_columns(table)
        quoted = ", ".join(_quote(c) for c in columns)
        pk = ", ".join(_quote(c) for c in _primary_key(table))
        async with self._conn.transaction():
            await self._conn.execute(_copy_window_ddl(table))
            await self._conn.copy_to_table(
                "memory_copy_window", source=io.BytesIO(payload), columns=columns, format="text"
            )
            status = await self._conn.execute(
                f"INSERT INTO {_quote(table.name)} ({quoted}) SELECT {quoted} FROM "
                f"memory_copy_window ON CONFLICT ({pk}) DO NOTHING"
            )
        return int(status.rsplit(" ", 1)[-1])

    async def finish_copy(self) -> None:
        for table in COPIED_TABLES:
            pk = _primary_key(table)
            if len(pk) == 1 and (
                sequence := await self._conn.fetchval(
                    "SELECT pg_get_serial_sequence($1, $2)", _quote(table.name), pk[0]
                )
            ):
                top = await self._conn.fetchval(
                    f"SELECT coalesce(max({_quote(pk[0])}), 0) FROM {_quote(table.name)}"
                )
                last, called = await self._conn.fetchrow(
                    f"SELECT last_value, is_called FROM {sequence}"
                )
                value = max(top, SEQUENCE_FLOORS.get(table.name, 1), last if called else 0)
                await self._conn.execute(
                    "SELECT setval($1::text::regclass, $2, $3)",
                    sequence,
                    value,
                    value > 1 or top > 0 or called,
                )
            await self._conn.execute(f"ANALYZE {_quote(table.name)}")

    async def try_lock(self) -> bool:
        return await self._conn.fetchval(
            "SELECT pg_try_advisory_lock($1)", MEMORY_MIGRATION_ADVISORY_LOCK_KEY
        )

    async def write_record(self, record: MigrationRecord, command_version: str) -> None:
        await self._conn.execute(
            f"INSERT INTO {_quote(MARKER_TABLE)} "
            '("sourceFingerprint", "sourceHead", "verifiedAt", "commandVersion", tables) '
            "VALUES ($1, $2, $3, $4, $5::json) "
            'ON CONFLICT ("sourceFingerprint") DO UPDATE SET "sourceHead" = excluded."sourceHead", '
            '"verifiedAt" = excluded."verifiedAt", "commandVersion" = excluded."commandVersion", '
            "tables = excluded.tables",
            record.source_fingerprint,
            record.source_head,
            record.verified_at,
            command_version,
            json.dumps(record.as_json()),
        )

    async def read_record(self, fingerprint: str) -> dict[str, TableChecksum] | None:
        if not await self.table_exists(MARKER_TABLE):
            return None
        raw = await self._conn.fetchval(
            f'SELECT tables::text FROM {_quote(MARKER_TABLE)} WHERE "sourceFingerprint" = $1',
            fingerprint,
        )
        return None if raw is None else _decode_record(raw)

    async def erase(self, tables: Sequence[Table]) -> None:
        names = ", ".join(_quote(t.name) for t in tables)
        async with self._conn.transaction():
            await self._conn.execute(f"TRUNCATE {names}")


class _SqliteBackend:
    def __init__(self, path: str, *, read_only: bool) -> None:
        self._conn = sqlite3.connect(path)
        if read_only:
            self._conn.execute("PRAGMA query_only = ON")

    @classmethod
    async def open(cls, url: str, *, read_only: bool) -> _SqliteBackend:
        path = make_url(url).database
        if not path or path == ":memory:" or not Path(path).is_file():
            raise MigrationRefused(f"SQLite database {path!r} does not exist")
        return cls(path, read_only=read_only)

    async def close(self) -> None:
        self._conn.close()

    async def version(self, version_table: str) -> str | None:
        if not await self.table_exists(version_table):
            return None
        row = self._conn.execute(f"SELECT version_num FROM {_quote(version_table)}").fetchone()
        return row[0] if row else None

    async def table_exists(self, table: str) -> bool:
        return (
            self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
            ).fetchone()
            is not None
        )

    async def count(self, table: Table) -> int:
        return self._conn.execute(f"SELECT count(*) FROM {_quote(table.name)}").fetchone()[0]

    def _text_rows(self, table: Table, lo: tuple | None, hi: tuple | None) -> sqlite3.Cursor:
        """Every copied column as text, except a vector column, which comes back as stored."""
        pk = _primary_key(table)
        vectors = _vector_columns(table)
        cells = ", ".join(
            _quote(c) if c in vectors else f"CAST({_quote(c)} AS TEXT)"
            for c in _copy_columns(table)
        )
        return self._conn.execute(
            f"SELECT {cells} FROM {_quote(table.name)}{_range_clause(pk, lo, hi, numbered=False)} "
            f"ORDER BY {', '.join(_quote(c) for c in pk)}",
            _bound_args(lo, hi),
        )

    async def checksum(self, table: Table, lo: tuple | None, hi: tuple | None) -> TableChecksum:
        count = total = 0
        columns = _copy_columns(table)
        vectors = [i for i, name in enumerate(columns) if name in _vector_columns(table)]
        keys = [columns.index(name) for name in _primary_key(table)]
        for row in self._text_rows(table, lo, hi):
            count += 1
            if vectors:
                cells = list(row)
                for i in vectors:
                    try:
                        cells[i] = canonical_vector(cells[i])
                    except ValueError as exc:
                        where = ", ".join(f"{columns[k]}={row[k]}" for k in keys)
                        raise MigrationRefused(
                            f"refusing: {table.name} {columns[i]} cannot be checked for "
                            f"{where}: {exc}"
                        ) from exc
                row = tuple(cells)
            total += row_digest(row)
        return TableChecksum(count, str(total))

    async def windows(self, table: Table, size: int) -> AsyncIterator[tuple[tuple | None, tuple]]:
        pk = _primary_key(table)
        columns = ", ".join(_quote(c) for c in pk)
        lo: tuple | None = None
        while rows := self._conn.execute(
            f"SELECT {columns} FROM {_quote(table.name)}{_range_clause(pk, lo, None, numbered=False)} "
            f"ORDER BY {columns} LIMIT {size}",
            _bound_args(lo, None),
        ).fetchall():
            hi = tuple(rows[-1])
            yield lo, hi
            lo = hi

    async def export_window(self, table: Table, lo: tuple | None, hi: tuple) -> list[tuple]:
        columns = ", ".join(_quote(c) for c in _copy_columns(table))
        pk = _primary_key(table)
        return self._conn.execute(
            f"SELECT {columns} FROM {_quote(table.name)}{_range_clause(pk, lo, hi, numbered=False)} "
            f"ORDER BY {', '.join(_quote(c) for c in pk)}",
            _bound_args(lo, hi),
        ).fetchall()

    async def import_window(self, table: Table, payload: list[tuple]) -> int:
        columns = _copy_columns(table)
        before = self._conn.total_changes
        with self._conn:
            self._conn.executemany(
                f"INSERT OR IGNORE INTO {_quote(table.name)} ({', '.join(map(_quote, columns))}) "
                f"VALUES ({', '.join('?' * len(columns))})",
                payload,
            )
        return self._conn.total_changes - before

    async def finish_copy(self) -> None:
        self._conn.execute("ANALYZE")

    async def try_lock(self) -> bool:
        return True

    async def write_record(self, record: MigrationRecord, command_version: str) -> None:
        with self._conn:
            self._conn.execute(
                f"INSERT OR REPLACE INTO {_quote(MARKER_TABLE)} "
                '("sourceFingerprint", "sourceHead", "verifiedAt", "commandVersion", tables) '
                "VALUES (?, ?, ?, ?, ?)",
                (
                    record.source_fingerprint,
                    record.source_head,
                    record.verified_at,
                    command_version,
                    json.dumps(record.as_json()),
                ),
            )

    async def read_record(self, fingerprint: str) -> dict[str, TableChecksum] | None:
        if not await self.table_exists(MARKER_TABLE):
            return None
        row = self._conn.execute(
            f'SELECT tables FROM {_quote(MARKER_TABLE)} WHERE "sourceFingerprint" = ?',
            (fingerprint,),
        ).fetchone()
        return None if row is None else _decode_record(row[0])

    async def erase(self, tables: Sequence[Table]) -> None:
        with self._conn:
            for table in reversed(tables):
                self._conn.execute(f"DELETE FROM {_quote(table.name)}")


def _decode_record(raw: str) -> dict[str, TableChecksum]:
    return {
        name: TableChecksum(int(entry["count"]), str(entry["checksum"]))
        for name, entry in json.loads(raw).items()
    }


async def _open(url: str, *, read_only: bool) -> _Backend:
    if make_url(url).get_backend_name().startswith("postgresql"):
        return await _PostgresBackend.open(url, read_only=read_only)
    return await _SqliteBackend.open(url, read_only=read_only)


def memory_schema_head() -> str:
    """The Alembic head of memory's own history: what a target must be at before it is written."""
    head = ScriptDirectory.from_config(make_memory_alembic_config()).get_current_head()
    assert head is not None
    return head


async def _require_source_head(source: _Backend, expected_head: str) -> None:
    actual = await source.version(_SOURCE_VERSION_TABLE)
    if actual != expected_head:
        raise MigrationRefused(
            f"refusing: the source is at revision {actual!r}, not the gateway head "
            f"{expected_head!r}; upgrade it first (python -m memtrunk db upgrade)"
        )


async def _require_target_ready(target: _Backend, url: str) -> None:
    if make_url(url).get_backend_name().startswith("postgresql"):
        actual = await target.version(MEMORY_VERSION_TABLE)
        if actual != (head := memory_schema_head()):
            raise MigrationRefused(
                f"refusing: the target is at memory revision {actual!r}, not {head!r}; run "
                f"python -m memtrunk db upgrade first"
            )
    elif not await target.table_exists(MARKER_TABLE):
        raise MigrationRefused("refusing: the target has no memory schema; run db upgrade first")


async def dry_run(source_url: str, target_url: str, *, source_head: str) -> list[TableStatus]:
    """Per-table source and target row counts. Strictly read-only: both sides sit inside a
    read-only transaction."""
    check_endpoints(source_url, target_url)
    source = await _open(source_url, read_only=True)
    try:
        await _require_source_head(source, source_head)
        target = await _open(target_url, read_only=True)
        try:
            return [
                TableStatus(
                    table.name,
                    await source.count(table),
                    await target.count(table) if await target.table_exists(table.name) else None,
                )
                for table in COPIED_TABLES
            ]
        finally:
            await target.close()
    finally:
        await source.close()


async def _first_differing_window(
    source: _Backend, target: _Backend, table: Table, size: int
) -> str | None:
    async for lo, hi in source.windows(table, size):
        if await source.checksum(table, lo, hi) != await target.checksum(table, lo, hi):
            return f"{_primary_key(table)} in ({lo}, {hi}]"
    return None


async def _compare(
    source: _Backend, target: _Backend, size: int
) -> tuple[dict[str, TableChecksum], list[TableMismatch]]:
    verified: dict[str, TableChecksum] = {}
    mismatches: list[TableMismatch] = []
    for table in COPIED_TABLES:
        wanted = await source.checksum(table, None, None)
        found = await target.checksum(table, None, None)
        verified[table.name] = wanted
        if wanted != found:
            mismatches.append(
                TableMismatch(
                    table.name,
                    wanted.count,
                    found.count,
                    wanted.checksum,
                    found.checksum,
                    await _first_differing_window(source, target, table, size),
                )
            )
    return verified, mismatches


async def apply(
    source_url: str,
    target_url: str,
    *,
    source_head: str,
    command_version: str,
    window_rows: int = DEFAULT_WINDOW_ROWS,
) -> MigrationRecord:
    """Copy every memory table, verify it and record the verified checksums in the target.

    Raises MigrationMismatch (and records nothing) when the target does not match the source
    afterwards.
    """
    check_endpoints(source_url, target_url)
    source = await _open(source_url, read_only=True)
    try:
        await _require_source_head(source, source_head)
        target = await _open(target_url, read_only=False)
        try:
            await _require_target_ready(target, target_url)
            if not await target.try_lock():
                raise MigrationRefused("refusing: a memory migration is already running")
            for table in COPIED_TABLES:
                inserted = 0
                async for lo, hi in source.windows(table, window_rows):
                    inserted += await target.import_window(
                        table, await source.export_window(table, lo, hi)
                    )
                logger.info(f"memory data migration: {table.name}: {inserted} rows copied")
            await target.finish_copy()
            verified, mismatches = await _compare(source, target, window_rows)
            if mismatches:
                raise MigrationMismatch(mismatches)
            record = MigrationRecord(
                source_fingerprint(source_url, source_head),
                source_head,
                datetime.now(UTC).isoformat(),
                verified,
            )
            await target.write_record(record, command_version)
            return record
        finally:
            await target.close()
    finally:
        await source.close()


async def verify(
    source_url: str, target_url: str, *, source_head: str, window_rows: int = DEFAULT_WINDOW_ROWS
) -> dict[str, TableChecksum]:
    """Compare source and target table by table without copying; raises MigrationMismatch.

    A point-in-time check: once the target is live, rows memory keeps writing differ by design.
    """
    check_endpoints(source_url, target_url)
    source = await _open(source_url, read_only=True)
    try:
        await _require_source_head(source, source_head)
        target = await _open(target_url, read_only=True)
        try:
            verified, mismatches = await _compare(source, target, window_rows)
        finally:
            await target.close()
    finally:
        await source.close()
    if mismatches:
        raise MigrationMismatch(mismatches)
    return verified


async def finalize(source_url: str, target_url: str, *, source_head: str) -> list[str]:
    """Erase the source's copies of memory's tables, and return their names.

    Refuses unless the target holds the verified record of THIS source and the source still
    matches it table by table: what is erased is exactly what was verified copied. The target is
    not re-compared: it is live by now, and rows memory has written or retired since differ from
    the record by design.
    """
    check_endpoints(source_url, target_url)
    source = await _open(source_url, read_only=False)
    try:
        await _require_source_head(source, source_head)
        target = await _open(target_url, read_only=True)
        try:
            recorded = await target.read_record(source_fingerprint(source_url, source_head))
        finally:
            await target.close()
        if recorded is None:
            raise MigrationRefused(
                "refusing: no verified migration record for this source in the target; run "
                "--apply first"
            )
        drifted = [
            table.name
            for table in COPIED_TABLES
            if recorded.get(table.name) != await source.checksum(table, None, None)
        ]
        if drifted:
            raise MigrationRefused(
                f"refusing: the source changed after it was verified ({', '.join(drifted)}); "
                f"run --apply and --verify again"
            )
        await source.erase(COPIED_TABLES)
        return [table.name for table in COPIED_TABLES]
    finally:
        await source.close()
