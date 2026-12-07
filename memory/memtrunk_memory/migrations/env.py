"""Alembic environment for memory's own history: memory's database, memory's tables only.

Runs on memory's DIRECT (non-PgBouncer) URL: the migration holds a session-level advisory lock
across the whole upgrade, which PgBouncer transaction pooling would silently drop. Alembic loads
this file by path, not as a package module, so imports are absolute.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from alembic import context
from memtrunk_memory.shared.models import MemoryBase
from memtrunk_memory.shared.platform.migrations import (
    MEMORY_VERSION_TABLE,
    acquire_memory_migration_lock,
    is_postgres_url,
    release_memory_migration_lock,
)
from memtrunk_memory.shared.settings import get_memory_settings

target_metadata = MemoryBase.metadata

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

_url = get_memory_settings().effective_memory_direct_database_url


def include_object(object, name, type_, reflected, compare_to):  # type: ignore[no-untyped-def]
    """Autogenerate filter, allow-only: memory's own tables and their indexes and constraints.

    Anything else in the database (the version table, another history's leftovers) is not this
    history's to create, alter or drop.
    """
    if type_ == "table":
        return name in target_metadata.tables
    table = getattr(object, "table", None)
    return table is None or table.name in target_metadata.tables


def do_run_migrations(connection) -> None:  # type: ignore[no-untyped-def]
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=include_object,
        version_table=MEMORY_VERSION_TABLE,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_offline() -> None:
    """Emit SQL without a live database connection."""
    context.configure(
        url=_url,
        target_metadata=target_metadata,
        include_object=include_object,
        version_table=MEMORY_VERSION_TABLE,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run the migrations over an async connection holding memory's advisory lock.

    A second process booting concurrently WAITS on the lock, then finds the database at head and
    no-ops. The lock opens an implicit transaction, so the migration is committed explicitly; the
    session-level lock survives the commit and the rollback in ``finally`` (which must run before
    the unlock, or an aborted transaction would mask the original migration error).
    """
    connectable = create_async_engine(_url, echo=False, poolclass=NullPool)
    async with connectable.connect() as connection:
        await acquire_memory_migration_lock(connection)
        try:
            await connection.run_sync(do_run_migrations)
            await connection.commit()
        finally:
            await connection.rollback()
            await release_memory_migration_lock(connection)
    await connectable.dispose()


def run_migrations_online() -> None:
    if not is_postgres_url(_url):
        raise RuntimeError(
            "memory's Alembic history is PostgreSQL-only; SQLite builds its schema with create_all"
        )
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
