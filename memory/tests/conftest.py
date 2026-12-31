"""Shared fixtures for memory's own suite.

Self-contained by construction: nothing here imports the application that hosts memory. The
database fixtures build ``MemoryBase.metadata`` on SQLite and register the engine through
memory's own ``use_memory_engine``, the same seam the application borrows.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import math
import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from sqlalchemy import create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from memtrunk_memory.shared.models import MemoryBase
from memtrunk_memory.shared.platform.engine import (
    dispose_memory_engine,
    get_memory_engine,
    get_memory_sessionmaker,
    reset_memory_engine_for_testing,
    use_memory_engine,
)
from tests.attempt_fence_support import clock, fence_db  # noqa: F401 — fixtures for the attempt-fence tests
from tests.agent_report_support import selector_db  # noqa: F401 — fixture for the agent-report selector tests
from tests.environment_support import environment_is_restored_after_each_module  # noqa: F401 — autouse fixture: no module sees the environment changes of an earlier one
from tests.local_service_support import (  # noqa: F401
    _no_service_outlives_the_session,
    data_dir,
    rejected,
    rejection_dir,
    rejection_service,
)
from tests.pinned_day_support import _pin_the_day_of_listed_modules, pinned_day  # noqa: F401 — keeps one day in the modules that compare day buckets
from tests.recall_block_support import recall_env  # noqa: F401 — fixture for the recall block tests
from tests.recall_session_support import recall_session  # noqa: F401 — fixture for the session cases
from tests.service_support import make_service  # noqa: F401 — fixture for the standalone-service tests
from tests.settings_support import reset_settings_caches
from tests.subagent_recall_support import subagent_recall_env  # noqa: F401 — fixture for the subagent recall tests

# These modules run benchmark code in a subprocess, which can take minutes on a loaded machine.
# A slow module fixture counts against the limit of the first test that uses it. Add each new
# module of this kind here. A file name pattern would also match modules that start no benchmark.
BENCHMARK_SUBPROCESS_MODULES = frozenset({
    "test_benchmark_empty_store.py",
    "test_benchmark_gate_run.py",
    "test_benchmark_recall_deadline.py",
    "test_benchmark_reuse_passthrough.py",
    "test_benchmark_verify_hardening.py",
    "test_locomo_benchmark_fetch.py",
    "test_locomo_benchmark_hardening.py",
    "test_locomo_benchmark_histogram.py",
    "test_locomo_benchmark_interrupt.py",
    "test_locomo_benchmark_metrics.py",
    "test_locomo_benchmark_run.py",
    "test_longmemeval_benchmark.py",
    "test_merge_shards_partial.py",
    "test_public_benchmarks.py",
    "test_public_qa_arms.py",
    "test_public_qa_consolidation.py",
    "test_public_qa_controls.py",
    "test_public_qa_reuse_launcher.py",
    "test_public_qa_runner.py",
    "test_public_qa_shards.py",
    "test_public_retrieval_run.py",
})  # fmt: skip
BENCHMARK_SECONDS = 300


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Give each test of a benchmark subprocess module a longer limit, unless it sets its own."""
    for item in items:
        benchmark = item.path.name in BENCHMARK_SUBPROCESS_MODULES
        if benchmark and not item.get_closest_marker("timeout"):
            item.add_marker(pytest.mark.timeout(BENCHMARK_SECONDS))


@pytest.fixture(scope="session", autouse=True)
def _isolate_config_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Point MEMTRUNK_CONFIG_DIR at a per-worker temp dir for the whole session.

    Without this the suite reads and writes ``./data`` under whatever directory it runs from.
    Serially that is only untidy; under pytest-xdist every worker is a separate process sharing
    that one state dir, so N workers contend on one SQLite file. ``getbasetemp()`` is already
    xdist-worker-unique, so this one fixture is the whole parallel-safety story. It is a
    session-scoped default: tests that monkeypatch MEMTRUNK_CONFIG_DIR per test still win.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path_factory.getbasetemp() / "memory-state"))
        yield


@pytest.fixture(scope="session", autouse=True)
def _empty_bench_stores(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Point MEMTRUNK_BENCH_STORES at an empty directory for the whole session.

    The QA runner loads finished cases from the stores directory by default. Without this, the
    stores in ~/memtrunk-bench/stores of a developer would change what a test builds. The fixture
    has session scope so that a module fixture that records the environment sees the variable."""
    empty = tmp_path_factory.mktemp("no-stores")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MEMTRUNK_BENCH_STORES", str(empty))
        yield


@pytest.fixture(scope="session", autouse=True)
def _no_warm_service_by_default() -> Iterator[None]:
    """Turn the warm local service off for the whole session, so a hook that a test runs never
    starts a background process, even on a machine that has the model cached. The tests of the
    service set the value they need."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MEMORY_LOCAL_SERVICE_IDLE_MINUTES", "0")
        yield


@pytest.fixture(scope="session", autouse=True)
def _memory_endpoint_secret() -> Iterator[None]:
    """A synthetic MEMORY_ENDPOINT_ENCRYPTION_KEY for the whole session, so saving a summarizer
    endpoint key works wherever a test does not care about key storage. A test about storage
    with the secret unset deletes it and clears the settings caches itself."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MEMORY_ENDPOINT_ENCRYPTION_KEY", Fernet.generate_key().decode())
        yield


@pytest.fixture(autouse=True)
def _isolate_settings_cache() -> Iterator[None]:
    """Isolate every test from ambient process-global memory state: the settings cache, the knob
    and gateway-policy stores, the engine singletons, and the module caches below.

    - the memory settings lru_cache
    - the knob store's cached snapshot and the gateway-policy row cache
    - the embedder client's lazy singletons (_embedder/_reranker + their loaded flags): the first
      resolution is cached for the process lifetime, so a file that resolves the embedder to None
      would otherwise poison a later test that sets MEMORY_EMBEDDING_PROVIDER=fake
    - the memory engine singletons, so a testing engine left over from another fixture never
      bleeds into the next test
    - the HNSW iterative-scan capability probe, cached for the process lifetime by design
    - the enrichment backlog count (60 s TTL) and the consolidation digest rate limiter, whose
      shipped pacing would otherwise make every test driving a real tick sleep for real
    - live-session awareness's per-(userId, sessionId) block cache (30 s TTL)
    - the local selection provider cache and its once-only log notes
    - the once-only log note of the selection health block
    - the injection-signal scorer's adaptive batch size and quarantine tracking
    - the unflushed recall totals
    - the rows that the daily access write knows as stamped
    - the lines of the users and of the pairs that wait for the retention sweep, and the plan of
      an early sweep
    - the standalone-service flag and the service's last embedder-dimension verdict
    - the enrichment worker's adaptive batch size, so no test starts at a size that an earlier
      test shrank
    - the recall thread pool: each recall starts it and the test that recalled must stop it, or its
      non-daemon thread outlives the test and blocks the end of the test process
    """
    from memtrunk_memory.clients.embedder_client import reset_models_for_testing
    from memtrunk_memory.ingestion import (
        backlog_cursor,
        consolidation_throttle,
        early_sweep,
        enrichment,
        enrichment_backlog_cache,
        parked_expiry,
        scope_expiry,
    )
    from memtrunk_memory.injection import live_sessions, local_selection
    from memtrunk_memory.observability import injection_signal_worker, recall_totals
    from memtrunk_memory.repositories import dense_scope, retention_skip
    from memtrunk_memory.repositories.session_memory import reset_hnsw_capability_for_testing
    from memtrunk_memory.retrieval import access_write
    from memtrunk_memory import service_workers
    from memtrunk_memory.shared import gateway_policy, knob_store, recall_places, selection_health
    from memtrunk_memory.shared._recall_executor import reset_recall_executor_for_testing
    from memtrunk_memory.shared.process import mark_standalone_service

    def reset() -> None:
        service_workers.reset_embedder_dim()
        mark_standalone_service(False)
        reset_settings_caches()
        knob_store.reset_for_testing()
        gateway_policy.reset_for_testing()
        reset_models_for_testing()
        reset_memory_engine_for_testing()
        reset_hnsw_capability_for_testing()
        dense_scope.reset_for_testing()
        enrichment_backlog_cache.reset_for_testing()
        consolidation_throttle.reset_for_testing()
        enrichment._reset_batch_state_for_testing()
        backlog_cursor.reset()
        retention_skip.forget()
        parked_expiry.reset_for_testing()
        scope_expiry.reset_for_testing()
        early_sweep.reset_for_testing()
        live_sessions._reset_state()
        local_selection.reset_for_testing()
        selection_health.reset_for_testing()
        recall_places.reset_for_testing()
        injection_signal_worker._reset_state()
        recall_totals.reset_for_testing()
        access_write.reset_for_testing()
        reset_recall_executor_for_testing()

    reset()
    yield
    reset()
    assert not [t.name for t in threading.enumerate() if t.name.startswith("memtrunk-recall")]


@pytest_asyncio.fixture(autouse=True)
async def _isolate_http_client():
    """Reset memory's shared httpx.AsyncClient singletons around every test, on the test's own
    (still-live) event loop.

    ``memtrunk_memory.shared.platform.http`` keeps module-global AsyncClients built lazily on
    whichever loop first calls them; each pool holds connections whose transports bind to THAT
    loop. A test that builds one and never closes it leaves the singleton set after its loop is
    torn down, and a later test hitting ``aclose`` fails with "Event loop is closed". Which test
    that lands on is collection-order luck, so close and null both around each test. The aclose
    is best-effort so a client bound to a dead loop is simply dropped.
    """
    from memtrunk_memory.shared.platform import http as memory_http

    async def drop_shared_clients() -> None:
        for name in ("_client", "_single_attempt_client"):
            if (client := getattr(memory_http, name)) is not None:
                with contextlib.suppress(Exception):
                    await client.aclose()
                setattr(memory_http, name, None)

    await drop_shared_clients()
    yield
    await drop_shared_clients()


@pytest_asyncio.fixture(autouse=True)
async def _no_reranker_push_outlives_the_test() -> AsyncIterator[None]:
    """Cancel the background reranker pushes that a test left running, and give the next test a
    lock that no earlier event loop has used."""
    from memtrunk_memory.admin import settings as settings_admin

    yield
    await settings_admin.cancel_reranker_pushes()
    settings_admin._reranker_push_lock = asyncio.Lock()


@pytest_asyncio.fixture(autouse=True)
async def _no_spend_buffering_outlives_the_test() -> AsyncIterator[None]:
    """Turn the digest spend buffer off after every test and drop what it still holds.

    The buffer is process-wide state. A test that left it on would make the next test's charges
    stay in memory, and the flush loop of an earlier event loop would outlive it."""
    from memtrunk_memory.repositories import digest_spend

    yield
    digest_spend._pending.clear()
    await digest_spend.stop_buffering()


@pytest.fixture
def drain_reranker_pushes():
    """Wait for the background reranker pushes that the settings saves of a test scheduled."""
    from memtrunk_memory.admin import settings as settings_admin

    async def drain() -> None:
        while tasks := list(settings_admin._reranker_push_tasks):
            await asyncio.gather(*tasks)

    return drain


def _apply_sqlite_concurrent_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
    """Set WAL + busy_timeout, and disable pysqlite/aiosqlite's own implicit BEGIN, on every new
    db_engine_concurrent DBAPI connection.

    ``isolation_level=None`` disables the driver's legacy implicit-BEGIN heuristic (it only
    auto-BEGINs before INSERT/UPDATE/DELETE, never before SELECT, and does not reliably tell
    SQLAlchemy when a transaction is open) — paired with ``_emit_sqlite_begin``, which makes
    SQLAlchemy emit BEGIN IMMEDIATE explicitly. Without the pair a session can be left holding a
    stale pre-existing DBAPI-level transaction, so a reader permanently misses another session's
    already-committed write. busy_timeout does not make IMMEDIATE optional: it retries while a
    lock is held, but cannot help a session that began DEFERRED, took its read snapshot, and only
    later attempts its first write after a sibling committed (SQLITE_BUSY with no retry).
    """
    dbapi_conn.isolation_level = None
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def _emit_sqlite_begin(conn: Any) -> None:
    """Emit an explicit BEGIN IMMEDIATE on every SQLAlchemy-level transaction start, paired with
    ``_apply_sqlite_concurrent_pragmas``. IMMEDIATE takes the write lock and the read snapshot
    atomically at BEGIN, before any sibling session's write can land in between."""
    conn.exec_driver_sql("BEGIN IMMEDIATE")


def _register_sqlite_transaction_fix(engine: AsyncEngine) -> None:
    """Register the pragma + BEGIN IMMEDIATE event pair on a SQLite async engine. Applied to
    db_engine_concurrent only: db_engine's :memory: + StaticPool single shared connection cannot
    take an eager BEGIN IMMEDIATE once two sessions genuinely overlap."""
    event.listen(engine.sync_engine, "connect", _apply_sqlite_concurrent_pragmas)
    event.listen(engine.sync_engine, "begin", _emit_sqlite_begin)


@functools.cache
def _schema_template() -> sqlite3.Connection:
    """One in-process in-memory SQLite DB holding memory's full ORM schema, built once.

    create_all over aiosqlite costs ~60-400 ms per test; sqlite3's online backup copies these
    finished pages in under a millisecond. Built through SQLAlchemy (not hand-written DDL) so
    dialect hooks such as SessionMemory's FTS5 virtual table and triggers fire exactly as they do
    in create_all.
    """
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    engine = create_engine("sqlite://", creator=lambda: conn, poolclass=StaticPool)
    MemoryBase.metadata.create_all(engine)
    return conn


async def _drain_recall_writes() -> None:
    """Drain the producers BEFORE the engine is disposed ("stop producers -> flush buffers ->
    dispose resources"): recall schedules fire-and-forget summary and access-bump writes that no
    test awaits, and disposing StaticPool's single shared connection while one is mid-checkout
    closes it twice and raises "KeyError: 'connection'" from the pool, failing teardown of a test
    whose body passed. Bounded because a hung teardown is strictly worse than a noisy one."""
    from memtrunk_memory.injection.recall_injection import drain_pending_writes

    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(drain_pending_writes(), timeout=5)


async def _sqlite_engine_fixture(
    url: str, *, apply_transaction_fix: bool
) -> AsyncIterator[AsyncEngine]:
    """Shared body for db_engine / db_engine_concurrent / db_file: build an engine against *url*,
    optionally register the transaction fix, clone the schema template into it, point memory's
    engine singletons at it for the test, then dispose and reset on teardown.

    apply_transaction_fix is False for db_engine: the fix's eager BEGIN IMMEDIATE is only safe
    when at most one session is open on the connection at a time, and under StaticPool's single
    shared connection a second session's eager BEGIN can land inside a first, still-open
    transaction ("cannot start a transaction within a transaction"). db_engine's consumers are
    single-session or sequential. db_engine_concurrent passes True: real separate connections
    have no shared-connection state to corrupt, and genuinely overlapping sessions need BEGIN
    IMMEDIATE for correct read-your-own-write visibility.
    """
    database = make_url(url).database
    assert database is not None
    in_memory = database == ":memory:"
    if not in_memory:
        # Cloned before the engine exists: with apply_transaction_fix the engine's first
        # transaction is BEGIN IMMEDIATE, and backup() cannot run inside an open one.
        with contextlib.closing(sqlite3.connect(database)) as dst:
            _schema_template().backup(dst)
    engine = create_async_engine(url, echo=False)
    if apply_transaction_fix:
        _register_sqlite_transaction_fix(engine)
    sm = async_sessionmaker(engine, expire_on_commit=False)
    use_memory_engine(engine, sm)
    if in_memory:
        # StaticPool: this is the one shared connection every later checkout reuses. The driver
        # connection is aiosqlite's wrapper; _conn is the sqlite3 handle backup needs.
        async with engine.connect() as conn:
            await conn.run_sync(
                lambda sc: _schema_template().backup(
                    sc.connection.driver_connection._conn  # type: ignore[union-attr]
                )
            )
    yield engine
    await _drain_recall_writes()
    # reset in finally so a dispose() that raises (e.g. "Event loop is closed" on a torn-down
    # loop) cannot leak this engine into the next test.
    try:
        await engine.dispose()
    finally:
        reset_memory_engine_for_testing()


@pytest_asyncio.fixture
async def db_engine():
    """Function-scoped in-memory SQLite engine (StaticPool) with memory's schema created.

    :memory: databases are per-connection, so SQLAlchemy forces StaticPool (one shared physical
    connection) to give every checkout the same data. Fine for tests that use one session at a
    time or strictly sequential sessions. Tests that need two sessions to genuinely overlap (a
    background subscriber writing while a request handler reads, concurrent asyncio.gather
    callers) must use db_engine_concurrent: a single shared connection cannot give two
    simultaneously-open sessions independent transaction state. Use install_engine when a second
    session writes while a recall or a hop waits with its read session open.
    """
    async for engine in _sqlite_engine_fixture(
        "sqlite+aiosqlite:///:memory:", apply_transaction_fix=False
    ):
        yield engine


@pytest_asyncio.fixture
async def db_engine_concurrent(tmp_path):
    """Function-scoped file-backed SQLite engine (in tmp_path) with schema created.

    File-backed so SQLAlchemy uses its normal pool (real separate connections against the same
    file) instead of StaticPool's single shared connection, and with the transaction fix
    registered so genuinely overlapping sessions get correct read-your-own-write visibility.
    """
    async for engine in _sqlite_engine_fixture(
        f"sqlite+aiosqlite:///{tmp_path}/test.db", apply_transaction_fix=True
    ):
        yield engine


@pytest_asyncio.fixture
async def db_file(tmp_path):
    """Function-scoped file-backed SQLite engine (in tmp_path) with schema created.

    Like db_engine_concurrent but WITHOUT the transaction fix: for tests that want a real file
    (ON CONFLICT/rowcount semantics, cross-connection singleton visibility) but never open two
    genuinely overlapping sessions.
    """
    async for engine in _sqlite_engine_fixture(
        f"sqlite+aiosqlite:///{tmp_path}/test_file.db", apply_transaction_fix=False
    ):
        yield engine


@pytest_asyncio.fixture
async def install_engine(tmp_path):
    """The connection setup of a real SQLite install: a file, and the engine that memory builds
    from its settings, with its own pragmas and pool. Each session gets its own connection, and a
    transaction does not start with BEGIN IMMEDIATE. Use it when a second session runs while a
    recall or a hop waits."""
    database = tmp_path / "memtrunk.db"
    with contextlib.closing(sqlite3.connect(database)) as dst:
        _schema_template().backup(dst)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{database}")
        mp.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
        reset_settings_caches()
        yield get_memory_engine()
        await _drain_recall_writes()
        await dispose_memory_engine()
    reset_settings_caches()


@pytest_asyncio.fixture
async def install_session(install_engine):
    """Yield a single AsyncSession on the engine of ``install_engine``."""
    async with get_memory_sessionmaker()() as session:
        yield session


@pytest_asyncio.fixture
async def db_session(db_engine):
    """Yield a single AsyncSession bound to the test engine."""
    async with get_memory_sessionmaker()() as session:
        yield session


@pytest.fixture(autouse=True)
def _no_time_limit_on_a_count() -> Iterator[None]:
    """A slow runner must not end a count. A test of the time limit sets its own value.
    The shared ``monkeypatch`` fixture would change the teardown order of each test."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("memtrunk_memory.repositories.erased_turns._COUNT_SECONDS", math.inf)
        yield
