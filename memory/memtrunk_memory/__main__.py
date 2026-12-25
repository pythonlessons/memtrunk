"""``memtrunk-memory`` command line: serve, migrate, mint keys, copy data in.

Usage:
  python -m memtrunk_memory                       # serve (HOST, MEMORY_SERVICE_PORT or PORT)
  python -m memtrunk_memory mcp [--http]          # MCP over stdio (or --http: the service)
  python -m memtrunk_memory hook capture-turn|consolidate|recall
  python -m memtrunk_memory hooks install --client claude-code|cursor|codex|gemini
  python -m memtrunk_memory service stop          # stop the warm local service of the hooks
  python -m memtrunk_memory db upgrade            # create memory's database if missing, migrate it
  python -m memtrunk_memory db current            # print memory's schema revision
  python -m memtrunk_memory keys create --user-id U [--name N] [--scope mcp] [--scope ingest]
  python -m memtrunk_memory keys list
  python -m memtrunk_memory keys revoke ID
  python -m memtrunk_memory subagent-turn-facts purge [--user-id U ...] [--approve HASH]
  python -m memtrunk_memory subagent-turn-facts backfill [--user-id U ...] [--max-runs N] [--approve HASH]
  python -m memtrunk_memory entities prune [--user ID ...] [--delete]
  python -m memtrunk_memory migrate-from-gateway [--dry-run | --apply | --verify | --finalize]
                                                 [--source-url URL] [--target-url URL] [--yes]

The server always runs one worker: the model caches, the recall executor, the worker singleton lock
and the metrics registry are per-process state.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

import asyncpg
import uvicorn
from alembic.util import CommandError
from sqlalchemy import JSON, column, inspect, table, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from . import __version__, hooks_cli
from .api import (
    MemoryDataMigrationMismatch,
    MemoryDataMigrationRefused,
    apply_memory_data_migration,
    check_memory_data_migration_endpoints,
    dispose_memory_engine,
    dry_run_memory_data_migration,
    ensure_memory_database,
    finalize_memory_data_migration,
    init_memory_engine,
    memory_current_revision,
    memory_database_label,
    memory_direct_database_url,
    run_memory_migrations_upgrade_head,
    verify_memory_data_migration,
)
from .auth import (
    KEY_SCOPES,
    create_service_api_key,
    list_service_api_keys,
    revoke_service_api_key,
)
from .ingestion import entity_cleanup
from .ingestion.subagent_turn_facts_backfill import BackfillError, run_backfill, warm_caches
from .ingestion.subagent_turn_facts_purge import PurgeError, run_purge
from .shared import extensions
from .shared.platform.engine import get_memory_sessionmaker
from .shared.platform.logs import LOGGER_NAME
from .shared.platform.migrations import convert_sqlite_vectors
from .shared.request_context import get_request_id
from .shared.settings import get_memory_settings

_GRACEFUL_SHUTDOWN_SEC = 30

# The marker a later gateway release's guarded drop reads from its own database, so it needs no
# cross-database read. Opaque names: the gateway table is addressed, never imported.
_VERIFIED_SETTING_TABLE = "server_setting"
_VERIFIED_SETTING_KEY = "memoryDataMigrationVerifiedAt"


def _port() -> int:
    """MEMORY_SERVICE_PORT when set, else a platform-injected PORT, else the 8084 default."""
    settings = get_memory_settings()
    if os.environ.get("MEMORY_SERVICE_PORT") or not os.environ.get("PORT"):
        return settings.memory_service_port
    return settings.port


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


def configure_logging() -> None:
    """Send memory's log lines to stderr: the package attaches no handler of its own."""
    package_logger = logging.getLogger(LOGGER_NAME)
    if package_logger.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s [rid=%(request_id)s] %(message)s")
    )
    handler.setLevel(logging.INFO)
    package_logger.addHandler(handler)
    package_logger.propagate = False


def _serve(host: str | None = None, port: int | None = None) -> None:
    if (workers := int(os.environ.get("WEB_CONCURRENCY") or 1)) > 1:
        print(
            f"memtrunk-memory refuses WEB_CONCURRENCY={workers}: its caches, worker lock and "
            "metrics are per-process state. Set WEB_CONCURRENCY=1.",
            file=sys.stderr,
        )
        sys.exit(1)
    configure_logging()
    uvicorn.run(
        "memtrunk_memory.app:create_app",
        factory=True,
        workers=1,
        host=host or os.environ.get("HOST") or "127.0.0.1",
        port=port or _port(),
        log_level="warning",
        timeout_graceful_shutdown=_GRACEFUL_SHUTDOWN_SEC,
    )


def _db(args: argparse.Namespace) -> int:
    if args.db_command == "upgrade":
        try:
            extensions.run_config_validators()
        except Exception as exc:  # noqa: BLE001 - any failed check refuses the upgrade, by type name only
            raise CommandError(f"configuration check failed ({type(exc).__name__})") from exc
        ensure_memory_database()
        try:
            run_memory_migrations_upgrade_head(rebuild_any_size=True)
        except sqlite3.Error as exc:
            raise CommandError(
                f"the SQLite file could not be rebuilt ({type(exc).__name__}). Stop each process "
                "that uses it, and check the free disk space. Then run db upgrade again"
            ) from exc
        print(f"memory: {memory_current_revision()}")
        converted = convert_sqlite_vectors()
        if count := sum(converted.values()):
            detail = ", ".join(f"{table} {n}" for table, n in converted.items())
            print(
                f"memory: converted {count} SQLite vectors to float32 ({detail}). "
                "The conversion is one-way: the previous release cannot read this file."
            )
    else:
        print(f"memory: {memory_current_revision()}")
    return 0


async def _keys_async(args: argparse.Namespace) -> int:
    await init_memory_engine()
    try:
        match args.keys_command:
            case "create":
                created = await create_service_api_key(
                    user_id=args.user_id, name=args.name, scopes=tuple(args.scope or KEY_SCOPES)
                )
                print(
                    f"key {created.record.id} for {created.record.user_id}: shown once, store it now",
                    file=sys.stderr,
                )
                print(created.key)
            case "list":
                for key in await list_service_api_keys():
                    state = f"revoked {key.revoked_at}" if key.revoked_at else "active"
                    print(
                        f"{key.id}\t{key.key_prefix}\t{key.user_id}\t{','.join(key.scopes)}\t"
                        f"{key.name}\t{state}\tlast used {key.last_used_at or 'never'}"
                    )
            case _:
                if not await revoke_service_api_key(args.key_id):
                    print(
                        f"key {args.key_id} does not exist or is already revoked", file=sys.stderr
                    )
                    return 1
                print(f"key {args.key_id} revoked")
    finally:
        await dispose_memory_engine()
    return 0


def _keys(args: argparse.Namespace) -> int:
    try:
        return asyncio.run(_keys_async(args))
    except ValueError as exc:
        print(f"keys {args.keys_command}: {exc}", file=sys.stderr)
        return 1


async def _turn_facts_async(args: argparse.Namespace) -> None:
    await init_memory_engine()
    try:
        match args.turn_facts_command:
            case "purge":
                await run_purge(get_memory_sessionmaker(), users=args.users, approve=args.approve)
            case "backfill":
                await warm_caches()
                await run_backfill(
                    get_memory_sessionmaker(),
                    users=args.users,
                    max_runs=args.max_runs,
                    approve=args.approve,
                )
    finally:
        await dispose_memory_engine()


def _turn_facts(args: argparse.Namespace) -> int:
    """``subagent-turn-facts``: exit 0 ok, 2 a refused or failed purge or backfill."""
    try:
        asyncio.run(_turn_facts_async(args))
    except (PurgeError, BackfillError) as exc:
        print(f"subagent-turn-facts {args.turn_facts_command}: {exc}", file=sys.stderr)
        return 2
    except (OSError, asyncpg.PostgresError, SQLAlchemyError) as exc:
        print(
            f"subagent-turn-facts {args.turn_facts_command}: {type(exc).__name__}", file=sys.stderr
        )
        return 2
    return 0


async def _entities_async(args: argparse.Namespace) -> int:
    await init_memory_engine()
    try:
        results = await entity_cleanup.prune(
            get_memory_sessionmaker(), users=args.users, delete=args.delete
        )
    finally:
        await dispose_memory_engine()
    print(entity_cleanup.render(results, delete=args.delete))
    return 2 if any(result.skipped for result in results) else 0


def _entities(args: argparse.Namespace) -> int:
    """``entities prune``: exit 0 ok, 2 a failed run or a skipped user. A second run goes on."""
    try:
        return asyncio.run(_entities_async(args))
    except (OSError, asyncpg.PostgresError, SQLAlchemyError) as exc:
        print(f"entities {args.entities_command}: {type(exc).__name__}", file=sys.stderr)
        return 2


async def _source_head(source_url: str) -> str:
    """The revision the source database records: the head it is already at, which is the only
    gateway head this process can know. The copy fails loudly on a column the source lacks."""
    engine = create_async_engine(source_url, poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            return str(
                (
                    await connection.execute(text("SELECT version_num FROM alembic_version"))
                ).scalar_one()
            )
    finally:
        await engine.dispose()


async def _mark_source_verified(source_url: str, verified_at: str) -> None:
    """Record the verification time in the source's ``server_setting`` table, when it has one (a
    gateway database does; a bare copy source does not)."""
    insert = (
        postgresql.insert
        if make_url(source_url).get_backend_name().startswith("postgresql")
        else sqlite.insert
    )
    settings = table(_VERIFIED_SETTING_TABLE, column("key"), column("value", JSON))
    statement = insert(settings).values(key=_VERIFIED_SETTING_KEY, value=verified_at)
    statement = statement.on_conflict_do_update(
        index_elements=["key"], set_={"value": statement.excluded.value}
    )
    engine = create_async_engine(source_url, poolclass=NullPool)
    try:
        async with engine.begin() as connection:
            if await connection.run_sync(lambda c: inspect(c).has_table(_VERIFIED_SETTING_TABLE)):
                await connection.execute(statement)
    finally:
        await engine.dispose()


def _confirm(action: str, source_url: str, target_url: str, *, assume_yes: bool) -> bool:
    """Name both databases, then require --yes or a typed confirmation of the target's name."""
    source, target = memory_database_label(source_url), memory_database_label(target_url)
    print(f"{action}: source database {source!r} -> target database {target!r}")
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print("refusing: pass --yes to confirm", file=sys.stderr)
        return False
    return input("Type the target database name to continue: ").strip() == target


async def _migrate_async(args: argparse.Namespace, source_url: str, target_url: str) -> int:
    check_memory_data_migration_endpoints(source_url, target_url)
    source_head = args.source_head or await _source_head(source_url)
    mode = next((m for m in ("apply", "verify", "finalize") if getattr(args, m)), "dry_run")
    if mode == "dry_run":
        statuses = await dry_run_memory_data_migration(
            source_url, target_url, source_head=source_head
        )
        print(f"{'table':<40}{'source':>10}{'target':>10}{'to copy':>10}")
        for status in statuses:
            target = "missing" if status.target_count is None else status.target_count
            print(
                f"{status.name:<40}{status.source_count:>10}{target:>10}{status.rows_to_copy:>10}"
            )
        print("dry run: nothing was written")
    elif mode == "verify":
        checked = await verify_memory_data_migration(
            source_url, target_url, source_head=source_head
        )
        print(f"verified: {len(checked)} tables match")
    elif not _confirm(mode, source_url, target_url, assume_yes=args.yes):
        return 3
    elif mode == "apply":
        record = await apply_memory_data_migration(
            source_url, target_url, source_head=source_head, command_version=__version__
        )
        await _mark_source_verified(source_url, record.verified_at)
        print(f"applied and verified: {len(record.tables)} tables")
    else:
        erased = await finalize_memory_data_migration(
            source_url, target_url, source_head=source_head
        )
        print(f"finalized: erased {len(erased)} memory tables from the source")
    return 0


def _migrate(args: argparse.Namespace) -> int:
    """``migrate-from-gateway``: exit 0 ok, 1 error, 2 source/target mismatch, 3 refused."""
    settings = get_memory_settings()
    if not (source_url := args.source_url or settings.database_direct_url or settings.database_url):
        print(
            "migrate-from-gateway: pass --source-url (or set DATABASE_DIRECT_URL)", file=sys.stderr
        )
        return 1
    target_url = args.target_url or memory_direct_database_url()
    try:
        return asyncio.run(_migrate_async(args, source_url, target_url))
    except MemoryDataMigrationRefused as exc:
        print(f"migrate-from-gateway: {exc}", file=sys.stderr)
        return 3
    except MemoryDataMigrationMismatch as exc:
        print(f"migrate-from-gateway: mismatch: {exc}", file=sys.stderr)
        return 2
    except (OSError, asyncpg.PostgresError, SQLAlchemyError) as exc:
        print(f"migrate-from-gateway: {type(exc).__name__}", file=sys.stderr)
        return 1


def _positive_int(value: str) -> int:
    if (number := int(value)) < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def _parser() -> argparse.ArgumentParser:
    prog = "memtrunk" if Path(sys.argv[0]).stem == "memtrunk" else "memtrunk-memory"
    parser = argparse.ArgumentParser(prog=prog, description="MemTrunk memory service")
    commands = parser.add_subparsers(dest="command")

    db = commands.add_parser("db", help="memory's database schema")
    db.add_argument("db_command", choices=["upgrade", "current"])

    keys = commands.add_parser("keys", help="service API keys for standalone callers")
    key_commands = keys.add_subparsers(dest="keys_command", required=True)
    create = key_commands.add_parser("create", help="mint a key; it is printed once")
    create.add_argument("--user-id", required=True, help="the user the key acts as")
    create.add_argument("--name", help="a label for listings (default: the user id)")
    create.add_argument(
        "--scope", action="append", choices=KEY_SCOPES, help="repeatable (default: all scopes)"
    )
    key_commands.add_parser("list", help="every key, never the key itself")
    revoke = key_commands.add_parser("revoke", help="stop a key working")
    revoke.add_argument("key_id", type=int)

    turn_facts = commands.add_parser(
        "subagent-turn-facts", help="tools for the subagent turn-facts stage"
    )
    turn_facts_commands = turn_facts.add_subparsers(dest="turn_facts_command", required=True)
    purge = turn_facts_commands.add_parser(
        "purge",
        help="delete the hidden rows of the shadow and holdout arms (prints the plan unless approved)",
    )
    purge.add_argument(
        "--user-id",
        action="append",
        dest="users",
        help="only this user, repeatable (default: every user with a hidden run)",
    )
    purge.add_argument("--approve", metavar="HASH", help="apply the plan with this hash")
    backfill = turn_facts_commands.add_parser(
        "backfill",
        help="mine the turn facts of reported runs that have no run row (prints the plan unless approved)",
    )
    backfill.add_argument(
        "--user-id",
        action="append",
        dest="users",
        help="only this user, repeatable (default: every user on the stage allowlist)",
    )
    backfill.add_argument(
        "--max-runs", type=_positive_int, metavar="N", help="mine at most this many runs"
    )
    backfill.add_argument(
        "--approve", metavar="HASH", help="mine the runs of the plan with this hash"
    )

    entities = commands.add_parser("entities", help="tools for the memory graph")
    entity_commands = entities.add_subparsers(dest="entities_command", required=True)
    prune = entity_commands.add_parser(
        "prune",
        help="remove graph rows that no stored memory supports (counts only without --delete)",
    )
    prune.add_argument(
        "--user", action="append", dest="users", help="only this user id, repeatable"
    )
    prune.add_argument("--delete", action="store_true", help="delete the rows")

    hooks_cli.add_commands(commands)

    migrate = commands.add_parser(
        "migrate-from-gateway", help="copy memory's rows out of a gateway database"
    )
    mode = migrate.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report only (default)")
    mode.add_argument("--apply", action="store_true", help="copy, then verify")
    mode.add_argument("--verify", action="store_true", help="compare only")
    mode.add_argument("--finalize", action="store_true", help="erase the verified source rows")
    migrate.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    migrate.add_argument("--source-url", help="the gateway database (default: DATABASE_DIRECT_URL)")
    migrate.add_argument("--target-url", help="memory's database (default: its direct URL)")
    migrate.add_argument(
        "--source-head",
        help="the gateway Alembic revision the source must be at (default: whatever it records)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command in {"mcp", "hook", "status", "service"}:
        hooks_cli.use_data_dir(args.data_dir)
    try:
        match args.command:
            case "db":
                sys.exit(_db(args))
            case "keys":
                sys.exit(_keys(args))
            case "subagent-turn-facts":
                sys.exit(_turn_facts(args))
            case "entities":
                sys.exit(_entities(args))
            case "migrate-from-gateway":
                sys.exit(_migrate(args))
            case "mcp" if (args.http or not args.url) and (problem := hooks_cli.settings_problem()):
                print(f"memtrunk mcp: {problem}", file=sys.stderr)
                sys.exit(1)
            case "mcp" if args.http:
                _serve(args.host, args.port)
            case "mcp":
                sys.exit(hooks_cli.run_mcp(args))
            case "hook":
                sys.exit(hooks_cli.run_hook(args))
            case "hooks":
                sys.exit(hooks_cli.run_hooks_install(args))
            case "status":
                sys.exit(hooks_cli.run_status(args))
            case "service":
                sys.exit(hooks_cli.run_service(args))
            case "model":
                sys.exit(hooks_cli.run_model_fetch(args))
            case _:
                _serve()
    except CommandError as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
