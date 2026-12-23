"""The opt-in limits of one recall: the settings, the maximum time and the lexical caps.

The time tests drive each entry point against a real SQLite store, so ``recall()`` itself runs.
The disconnect tests are in ``test_recall_disconnect``. The tests of the places of recalls that
run at the same time are in ``test_recall_places``. The PostgreSQL tests of the caps are in
``test_nearest_semantic_facts_pg``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select

from memtrunk_memory.admin import settings_view
from memtrunk_memory.api import MemoryActor, MemoryAdminError, memory_admin_call
from memtrunk_memory.injection import recall_injection as ri
from memtrunk_memory.injection.ledger import peek_ledger
from memtrunk_memory.injection.ledger import reset_for_testing as reset_ledgers
from memtrunk_memory.repositories.lexical_query import _first_words, lexical_statement
from memtrunk_memory.retrieval import recall as recall_mod
from memtrunk_memory.shared import knob_store, recall_limits
from memtrunk_memory.shared.knob_defaults import MEMORY_ENV_SEEDED, MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.knob_registry import KNOBS_BY_KEY
from memtrunk_memory.shared.memory_service_wire import RecallServiceRequest
from memtrunk_memory.shared.models import (
    MemoryInjectionEvent,
    MemoryInjectionQuery,
    MemoryRecallStat,
    SessionMemory,
)
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import get_memory_settings
from tests.settings_support import reset_settings_caches
from tests.test_recall_timing_line import (
    ENTRIES,
    ENTRY_IDS,
    QUERY,
    _admin,
    _block,
    _block_the_search,
    _direct,
    _flags,
    _hop,
    _mcp,
    _only_line,
    _providers,  # noqa: F401 - an autouse fixture
    open_gates,  # noqa: F401 - a fixture
    store,  # noqa: F401 - a fixture
)

# Columns: setting, variable, reader, default, variable text, its parsed value, a stored value.
CASES: tuple[tuple[str, str, Callable[[], Any], Any, str, Any, Any], ...] = (
    (
        "memoryRecallMaxMs",
        "MEMORY_RECALL_MAX_MS",
        recall_limits.recall_max_ms,
        0,
        "7000",
        7000,
        0,
    ),
    (
        "memoryRecallStopOnDisconnect",
        "MEMORY_RECALL_STOP_ON_DISCONNECT",
        recall_limits.recall_stop_on_disconnect,
        False,
        "true",
        True,
        False,
    ),
    (
        "memoryLexicalMaxTerms",
        "MEMORY_LEXICAL_MAX_TERMS",
        recall_limits.lexical_max_terms,
        0,
        "12",
        12,
        0,
    ),
    (
        "memoryLexicalMaxRows",
        "MEMORY_LEXICAL_MAX_ROWS",
        recall_limits.lexical_max_rows,
        0,
        "500",
        500,
        0,
    ),
    (
        "memoryRecallMaxConcurrent",
        "MEMORY_RECALL_MAX_CONCURRENT",
        recall_limits.recall_max_concurrent,
        0,
        "4",
        4,
        0,
    ),
    (
        "memoryRecallMaxWaitMs",
        "MEMORY_RECALL_MAX_WAIT_MS",
        recall_limits.recall_max_wait_ms,
        0,
        "3000",
        3000,
        0,
    ),
)
KEYS = tuple(case[0] for case in CASES)
RANGES = (
    ("memoryRecallMaxMs", recall_limits.recall_max_ms, 60_000),
    ("memoryLexicalMaxTerms", recall_limits.lexical_max_terms, 200),
    ("memoryLexicalMaxRows", recall_limits.lexical_max_rows, 100_000),
    ("memoryRecallMaxConcurrent", recall_limits.recall_max_concurrent, 1000),
    ("memoryRecallMaxWaitMs", recall_limits.recall_max_wait_ms, 60_000),
)


@pytest.fixture(autouse=True)
def _no_saved_blocks() -> Iterator[None]:
    reset_ledgers()
    yield
    reset_ledgers()


def _store(**values: Any) -> None:
    knob_store._cache = values
    knob_store._normalized_cache = None


async def _put(**updates: Any) -> Any:
    admin = MemoryActor(
        user_id="admin-1",
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )
    body = {"updates": updates, "resetKeys": []}
    return await memory_admin_call("settings.put", admin, body=body)


# --- settings ------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=KEYS)
def test_default_env_and_stored_value(
    case: tuple[Any, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    key, env, read, default, text, env_value, stored = case
    _store()
    monkeypatch.setenv(env, "")
    reset_settings_caches()
    assert read() == default

    monkeypatch.setenv(env, text)
    reset_settings_caches()
    assert read() == env_value

    # The store has priority over the environment, even when it holds False or 0.
    _store(**{key: stored})
    assert read() == stored


@pytest.mark.parametrize(("key", "read", "hi"), RANGES, ids=[r[0] for r in RANGES])
def test_a_stored_number_out_of_range_is_clamped(
    key: str, read: Callable[[], int], hi: int
) -> None:
    _store(**{key: hi + 1})
    assert read() == hi

    _store(**{key: -1})
    assert read() == 0


@pytest.mark.parametrize(("key", "read", "hi"), RANGES, ids=[r[0] for r in RANGES])
def test_an_env_number_out_of_range_is_refused(
    key: str, read: Callable[[], int], hi: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    for text in (str(hi + 1), "-1"):
        monkeypatch.setenv(KNOBS_BY_KEY[key].env_var, text)
        reset_settings_caches()
        with pytest.raises(ValidationError):
            get_memory_settings()
    reset_settings_caches()


@pytest.mark.parametrize(("key", "read", "hi"), RANGES, ids=[r[0] for r in RANGES])
async def test_the_put_refuses_a_bad_number(
    db_engine: Any, key: str, read: Callable[[], int], hi: int
) -> None:
    for bad in (hi + 1, -1, True, "5", 1.5):
        with pytest.raises(MemoryAdminError) as refused:
            await _put(**{key: bad})
        assert refused.value.status_code == 422
        assert read() == 0
    for good in (hi, 0, None):
        await _put(**{key: good})
        assert read() == (good or 0)


async def test_the_put_refuses_a_disconnect_switch_that_is_not_a_boolean(db_engine: Any) -> None:
    for bad in (1, "true"):
        with pytest.raises(MemoryAdminError) as refused:
            await _put(memoryRecallStopOnDisconnect=bad)
        assert refused.value.status_code == 422
    for good in (True, False, None):
        await _put(memoryRecallStopOnDisconnect=good)
        assert recall_limits.recall_stop_on_disconnect() is bool(good)


def test_each_key_is_a_tri_state_knob_that_the_env_does_not_seed() -> None:
    assert all(KNOBS_BY_KEY[key].tri_state for key in KEYS)
    assert all(MEMORY_KNOB_DEFAULTS[key] is None for key in KEYS)
    assert not set(KEYS) & set(MEMORY_ENV_SEEDED)
    assert {key: KNOBS_BY_KEY[key].env_var for key in KEYS} == {c[0]: c[1] for c in CASES}


def test_the_settings_view_reports_the_value_in_effect() -> None:
    server = {"memoryRecallMaxMs": 90_000, "memoryRecallStopOnDisconnect": True}
    _store(**server)

    view = settings_view.memory_settings_view(server)

    assert view["memoryRecallMaxMs"] == 60_000
    assert view["memoryRecallStopOnDisconnect"] is True
    assert view["memoryLexicalMaxTerms"] == view["memoryLexicalMaxRows"] == 0
    status = view["settingStatus"]
    assert status["memoryRecallMaxMs"] == {"effective": 60_000, "inherited": False}
    assert status["memoryLexicalMaxRows"] == {"effective": 0, "inherited": True}
    assert status["memoryRecallDeadlineMs"]["inherited"] is True


# --- the maximum recall time ----------------------------------------------------------------------

MAX_MS = 1000


def _limit(monkeypatch: pytest.MonkeyPatch, max_ms: int) -> None:
    monkeypatch.setenv("MEMORY_RECALL_MAX_MS", str(max_ms))
    reset_settings_caches()


def _count_timers(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    started: list[float] = []

    def timeout(seconds: float) -> Any:
        started.append(seconds)
        return asyncio.timeout(seconds)

    fake = SimpleNamespace(timeout=timeout, current_task=asyncio.current_task)
    monkeypatch.setattr(recall_limits, "asyncio", fake)
    return started


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "recall shed" in r.getMessage()]


@pytest.mark.parametrize(("label", "call"), ENTRIES, ids=ENTRY_IDS)
async def test_with_no_maximum_only_a_caller_deadline_starts_a_timer(
    store: None,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _count_timers(monkeypatch)
    # The second block entry of the shared list passes a deadline of 60 seconds.
    expected = [60.0] if call is ENTRIES[1][1] else []

    assert await call()

    assert started == expected


@pytest.mark.parametrize(("label", "call"), ENTRIES, ids=ENTRY_IDS)
async def test_one_request_starts_one_timer(
    store: None,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _limit(monkeypatch, 30_000)
    started = _count_timers(monkeypatch)

    assert await call()

    assert started == [30.0]
    assert _flags(_only_line(caplog)[1]) == (0, 0, 0)


EMPTY_RESULTS: dict[str, Callable[[Any], bool]] = {
    "block": lambda result: result is None,
    "hop": lambda result: result is None,
    "mcp": lambda result: (
        result == {"items": [], "formatted": "", "project": None, "scopeBlocked": False}
    ),
    "admin": lambda result: result.body == {"rows": []},
    "recall": lambda result: result == [],
}


@pytest.mark.parametrize(
    ("label", "call"),
    [("block", _block), ("hop", _hop), ("mcp", _mcp), ("admin", _admin), ("recall", _direct)],
    ids=["block", "hop", "mcp", "admin", "recall"],
)
async def test_each_entry_point_stops_at_the_maximum(
    store: None,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _limit(monkeypatch, MAX_MS)
    entered = _block_the_search(monkeypatch)

    result = await asyncio.wait_for(call(), 20)

    assert entered.is_set() and EMPTY_RESULTS[label](result)
    entry, fields = _only_line(caplog)
    assert (entry, fields["recalls"]) == (label, 1)
    assert _flags(fields) == (0, 1, 0)
    assert _warnings(caplog) == [f"[memory] recall shed: exceeded {MAX_MS}ms deadline"]
    assert await _writes() == NO_WRITES


@pytest.mark.parametrize(
    ("caller_ms", "max_ms"),
    [(0, MAX_MS), (MAX_MS, 0), (MAX_MS, 60_000), (60_000, MAX_MS)],
    ids=["maximum-only", "caller-only", "caller-smaller", "maximum-smaller"],
)
async def test_the_smaller_positive_limit_wins(
    store: None,  # noqa: F811
    caller_ms: int,
    max_ms: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _limit(monkeypatch, max_ms)
    _block_the_search(monkeypatch)
    shed: list[bool] = []

    result = _block(deadline_ms=caller_ms, on_shed=lambda: shed.append(True))

    assert await asyncio.wait_for(result, 20) is None
    assert shed == [True]
    assert _warnings(caplog) == [f"[memory] recall shed: exceeded {MAX_MS}ms deadline"]


async def test_the_service_reply_of_a_stopped_recall_says_shed(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limit(monkeypatch, MAX_MS)
    _block_the_search(monkeypatch)
    request = RecallServiceRequest(user_id="u1", query_text=QUERY, attribution_session_id="a")

    response = await asyncio.wait_for(ri.execute_service_recall(request), 20)

    assert (response.shed, response.block, response.note_arm) == (True, None, "off")


@pytest.mark.parametrize(("label", "call"), ENTRIES, ids=ENTRY_IDS)
async def test_a_timeout_error_of_the_search_is_a_failure(
    store: None,  # noqa: F811
    label: str,
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _limit(monkeypatch, 30_000)
    monkeypatch.setattr(recall_mod, "_recall_candidates", AsyncMock(side_effect=TimeoutError()))

    await call()

    assert _flags(_only_line(caplog)[1]) == (1, 0, 0)
    assert _warnings(caplog) == []


@pytest.mark.parametrize("call", [_block, _mcp], ids=["block", "mcp"])
async def test_a_timeout_error_that_leaves_the_work_is_not_the_maximum(
    store: None,  # noqa: F811
    call: Callable[[], Awaitable[Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _limit(monkeypatch, 30_000)
    monkeypatch.setattr(ri, "open_principal", AsyncMock(side_effect=TimeoutError()))

    with pytest.raises(TimeoutError):
        await call()

    assert _flags(_only_line(caplog)[1]) == (1, 0, 0)
    assert _warnings(caplog) == []


async def test_a_timeout_error_under_a_caller_deadline_sheds_as_before(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(ri, "open_principal", AsyncMock(side_effect=TimeoutError()))

    assert await _block(deadline_ms=30_000) is None

    assert _flags(_only_line(caplog)[1]) == (0, 1, 0)


async def test_a_task_that_starts_inside_a_limited_call_has_its_own_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limit(monkeypatch, 30_000)
    started = _count_timers(monkeypatch)
    later: list[asyncio.Task[int]] = []

    async def inner() -> int:
        return 1

    async def outer() -> int:
        later.append(asyncio.create_task(recall_limits.within_recall_time(inner, int)))
        return await recall_limits.within_recall_time(inner, int)

    await recall_limits.within_recall_time(outer, int)
    assert await later[0] == 1

    assert started == [30.0, 30.0]


async def test_the_next_call_of_the_same_task_starts_its_own_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limit(monkeypatch, 30_000)
    started = _count_timers(monkeypatch)

    for _ in range(2):
        await recall_limits.within_recall_time(AsyncMock(), lambda: None)

    assert started == [30.0, 30.0]


async def test_the_work_keeps_its_context_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    _limit(monkeypatch, 30_000)
    seen: ContextVar[str] = ContextVar("seen", default="unset")

    async def work() -> None:
        seen.set("set by the work")

    await recall_limits.within_recall_time(work, lambda: None)

    assert seen.get() == "set by the work"


# --- no write after a stop ------------------------------------------------------------------------

NO_WRITES = (0, 0, 0, 0)
LEDGER = {
    "pin_key": "pin",
    "session_id": "s",
    "messages": [{"role": "user", "content": QUERY}],
}


async def _writes() -> tuple[int, int, int, int]:
    await ri.drain_pending_writes()
    async with get_memory_sessionmaker()() as session:
        events, queries, stats = [
            await session.scalar(select(func.count()).select_from(model))
            for model in (MemoryInjectionEvent, MemoryInjectionQuery, MemoryRecallStat)
        ]
        accessed = await session.scalar(select(func.sum(SessionMemory.accessCount)))
    return events, queries, stats, accessed or 0


async def test_a_block_that_ends_in_time_writes(store: None) -> None:  # noqa: F811
    assert await _block(**LEDGER)

    events, _queries, stats, accessed = await _writes()
    assert events == 1 and stats > 0 and accessed == 1


async def test_a_stop_after_the_recall_writes_nothing(
    store: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limit(monkeypatch, MAX_MS)
    monkeypatch.setattr(ri, "memory_ledger_enabled", lambda: True)
    entered = asyncio.Event()

    async def never(**_: Any) -> Any:
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(ri, "_select_and_render_block", never)

    assert await asyncio.wait_for(_block(**LEDGER), 20) is None

    assert entered.is_set() and await _writes() == NO_WRITES
    assert peek_ledger(user_id="u1", pin_key="pin") is None


# --- the lexical caps -----------------------------------------------------------------------------

RAW = 'How does "the Deploy" work -not -"on friday" or the café?'
OWN = '"userId" = :user_id'
FILTERS = " AND tier = 'semantic'"
RANKED = "SELECT id, ts_rank_cd(content_tsv, websearch_to_tsquery('english', :q)) AS rank "
MATCH = f"FROM session_memory WHERE {OWN} AND content_tsv @@ websearch_to_tsquery('english', :q)"


def test_with_no_cap_the_statement_and_its_parameters_do_not_change() -> None:
    _store()

    stmt, params = lexical_statement(RAW, limit=7, ownership=OWN, filters=FILTERS)

    assert str(stmt) == f"{RANKED}{MATCH}{FILTERS} ORDER BY rank DESC LIMIT :limit"
    assert params == {"q": RAW, "limit": 7}


def test_the_row_cap_keeps_each_filter_in_the_inner_query() -> None:
    _store(memoryLexicalMaxRows=500)

    stmt, params = lexical_statement(RAW, limit=7, ownership=OWN, filters=FILTERS)

    assert str(stmt) == (
        f"{RANKED}FROM (SELECT id, content_tsv {MATCH}{FILTERS} ORDER BY id DESC LIMIT :max_rows) "
        "AS newest ORDER BY rank DESC LIMIT :limit"
    )
    assert params == {"q": RAW, "limit": 7, "max_rows": 500}


def test_a_row_cap_below_the_search_limit_gives_way_to_the_limit() -> None:
    _store(memoryLexicalMaxRows=3)

    assert lexical_statement("x", limit=20, ownership=OWN, filters="")[1]["max_rows"] == 20


def test_the_term_cap_changes_the_query_text_only() -> None:
    _store(memoryLexicalMaxTerms=2)

    stmt, params = lexical_statement(RAW, limit=7, ownership=OWN, filters=FILTERS)

    assert str(stmt) == f"{RANKED}{MATCH}{FILTERS} ORDER BY rank DESC LIMIT :limit"
    assert params == {"q": "deploy work", "limit": 7}


@pytest.mark.parametrize(
    ("query", "cap", "words"),
    [
        ("How does the deploy of the gateway work", 2, "deploy gateway"),
        ("deploy Deploy, deploy. gateway", 2, "deploy gateway"),
        ("deploy gateway", 200, "deploy gateway"),
        ("to be or not to be", 3, "to be or not to be"),
        ("what does `-rf` do", 5, "what does `-rf` do"),
        ("why [-Werror]?", 5, "why [-Werror]?"),
        ('say "hello world" now', 5, "say hello world"),
        ("list -la --all files", 5, "list files"),
        ("what does `-rf` do in rm", 5, "rm"),
        ("run grep with '-v' pattern", 5, "run grep pattern"),
        ("why does [-Werror] break the build", 5, "break build"),
        ("now just deploy the gateway", 1, "deploy"),
        ('deploy -("on friday") today', 5, "deploy today"),
        ('deploy -"on friday" today', 5, "deploy today"),
        ('deploy -"an open phrase', 5, "deploy"),
        ("well-known session_memory.py /usr/bin", 5, "well-known session_memory.py /usr/bin"),
        ("café naïve", 5, "café naïve"),
        ("-only", 5, "-only"),
        ("?! ...", 5, "?! ..."),
    ],
)
def test_the_first_words(query: str, cap: int, words: str) -> None:
    assert _first_words(query, cap) == words
