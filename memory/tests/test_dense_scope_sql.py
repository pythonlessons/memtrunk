"""The plan choice of the dense searches, tested with no database.

``test_dense_search_gucs_pg.py`` shows on PostgreSQL that the exact plan returns the true nearest
rows. This module pins the statement texts: both plans keep every filter, the setting 0 keeps the
former recall statement, the fact searches imply the predicate of their partial index, and the
count statement has one capped count for each part of a scope.
"""

from __future__ import annotations

import asyncio
import importlib.util
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from memtrunk_memory.admin import settings_view
from memtrunk_memory.repositories import dense_scope
from memtrunk_memory.repositories import session_memory as sm_repo
from memtrunk_memory.repositories.dense_query import (
    _build_dense_search_sql,
    _build_nearest_semantic_facts_sql,
    _build_top_known_facts_sql,
)
from memtrunk_memory.repositories.dense_scope import _build_scope_count_sql, prefer_exact_scan
from memtrunk_memory.shared import dense_scan, knob_store
from memtrunk_memory.shared.knob_defaults import MEMORY_ENV_SEEDED, MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.knob_registry import KNOBS_BY_KEY
from tests.settings_support import reset_settings_caches
from tests.test_recall_leg_bounds import _fake_sm, _LegSession

_KEY = "memoryDenseExactMaxRows"
_ENV = "MEMORY_DENSE_EXACT_MAX_ROWS"
_HALF_ORDER = "(embedding::halfvec(384)) <=> CAST(CAST(:qvec AS text) AS halfvec(384))"
_FULL_ORDER = "embedding <=> CAST(CAST(:qvec AS text) AS vector(384))"

# The recall statement of a named project with no tier filter, role or cutoff, as it was before
# the exact plan existed.
_FORMER_DENSE_SQL = (
    "WITH ann AS MATERIALIZED (SELECT id, embedding FROM session_memory "
    'WHERE "userId" = :user_id AND embedding IS NOT NULL AND "embeddingModel" = :emb_model '
    "AND tier IN ('working','episodic','semantic','procedural','knowledge') "
    "AND (project = :project OR (project IS NULL AND (tier IN ('semantic','procedural') OR "
    "(\"knowledgeType\" IS NOT NULL AND tier != 'agent_reported')))) "
    'AND NOT coalesce("isLatest" IS FALSE AND "originClass" = \'agent\' '
    'AND "sessionKind" = \'subagent\' AND "supersededBy" IS NULL '
    "AND tier IN ('semantic', 'procedural'), FALSE) "
    "ORDER BY (embedding::halfvec(384)) <=> CAST(CAST(:qvec AS text) AS halfvec(384)) ASC "
    "LIMIT :limit) "
    "SELECT id, 1 - (embedding <=> CAST(CAST(:qvec AS text) AS vector(384))) AS similarity "
    "FROM ann ORDER BY embedding <=> CAST(CAST(:qvec AS text) AS vector(384)) ASC"
)


def _store(values: dict[str, Any]) -> None:
    knob_store._cache = values
    knob_store._normalized_cache = None


class _ScopeSession(_LegSession):
    """A session double whose count statement answers *fits*, or raises it."""

    def __init__(self, fits: bool | BaseException) -> None:
        super().__init__()
        self._fits = fits

    async def execute(self, stmt: Any, params: Any = None) -> Any:
        result = await super().execute(stmt, params)
        if "count(*)" not in str(stmt):
            return result
        if isinstance(self._fits, BaseException):
            raise self._fits
        return type("Scalar", (), {"scalar": lambda _self: self._fits})()

    def begin_nested(self):
        self.savepoints += 1
        return nullcontext()


@pytest.fixture
def no_gucs(monkeypatch) -> list[bool]:
    """Replace the HNSW settings with a record of each call."""
    calls: list[bool] = []

    async def record(session: Any) -> None:
        calls.append(True)

    monkeypatch.setattr(sm_repo, "_apply_hnsw_scan_gucs", record)
    return calls


async def _dense(session: _LegSession, tiers: list[str] | None = None) -> None:
    await sm_repo.dense_search(
        _fake_sm(session),
        user_id="u1",
        query_vector=[0.0] * 384,
        embedding_model="m",
        project="proj-a",
        tiers=tiers,
    )


async def test_the_cap_zero_keeps_the_former_recall_statement_and_parameters(no_gucs) -> None:
    _store({_KEY: 0})
    session = _ScopeSession(True)

    await _dense(session)

    assert session.sql == [_FORMER_DENSE_SQL]
    assert session.params == [
        {
            "qvec": sm_repo._pgvector_literal([0.0] * 384),
            "emb_model": "m",
            "limit": 20,
            "user_id": "u1",
            "project": "proj-a",
        }
    ]
    assert session.savepoints == 0
    assert no_gucs == [True]


async def test_a_narrow_scope_orders_by_the_full_distance_and_skips_the_scan_settings(
    no_gucs,
) -> None:
    session = _ScopeSession(True)

    await _dense(session)

    count, search = session.sql
    assert "count(*)" in count
    assert search == _FORMER_DENSE_SQL.replace(_HALF_ORDER, _FULL_ORDER)
    assert session.params[0]["count_limit"] == 8001
    assert session.savepoints == 1
    assert no_gucs == []


async def test_a_wide_scope_uses_the_former_statement_with_the_scan_settings(no_gucs) -> None:
    session = _ScopeSession(False)

    await _dense(session)

    assert session.sql[1:] == [_FORMER_DENSE_SQL]
    assert no_gucs == [True]


@pytest.mark.parametrize("fits", [True, False], ids=["narrow", "wide"])
@pytest.mark.parametrize("search", ["nearest_semantic_facts", "top_known_facts"])
async def test_each_fact_search_counts_the_fact_tiers_and_follows_the_count(
    no_gucs, search: str, fits: bool
) -> None:
    session = _ScopeSession(fits)

    await getattr(sm_repo, search)(
        _fake_sm(session),
        user_id="u1",
        query_vector=[0.0] * 384,
        embedding_model="m",
        project="proj-a",
    )

    count, statement = session.sql
    assert "AND tier IN ('semantic','procedural') LIMIT :count_limit) AS scope) <" in count
    order = _FULL_ORDER if fits else _HALF_ORDER
    assert f"ORDER BY {order} ASC LIMIT :limit" in statement
    assert no_gucs == ([] if fits else [True])


async def test_a_failed_count_uses_the_index_and_logs_no_bound_value(no_gucs, monkeypatch) -> None:
    logged: list[str] = []
    monkeypatch.setattr(dense_scope.logger, "warn", logged.append)
    session = _ScopeSession(RuntimeError("secret-project-name"))

    await _dense(session)

    assert session.sql[1:] == [_FORMER_DENSE_SQL]
    assert no_gucs == [True]
    assert len(logged) == 1 and "RuntimeError" in logged[0]
    assert "secret-project-name" not in logged[0]


async def test_a_wide_scope_is_counted_again_only_after_its_time(no_gucs, monkeypatch) -> None:
    now = 1000.0
    monkeypatch.setattr(dense_scope.time, "monotonic", lambda: now)
    session = _ScopeSession(False)

    await _dense(session)
    now += dense_scope._WIDE_TTL_SEC - 1
    await _dense(session)
    assert [sql.count("count(*)") for sql in session.sql] == [2, 0, 0]
    now += 1
    await _dense(session)

    assert len(session.sql) == 5 and no_gucs == [True] * 3


async def test_a_narrow_scope_and_a_failed_count_are_counted_each_time(no_gucs) -> None:
    for answer in (True, RuntimeError()):
        session = _ScopeSession(answer)
        await _dense(session)
        await _dense(session)
        assert session.savepoints == 2


@pytest.mark.parametrize(
    "other",
    [
        {"user_id": "u2"},
        {"user_id": ["u1", "u2"]},
        {"project": "/other"},
        {"project": ["/p"]},
        {"project": []},
        {"project": None},
        {"tier_filter": ["semantic"]},
        {"tier_filter": None},
    ],
)
async def test_a_remembered_scope_says_nothing_about_another_one(other: dict[str, Any]) -> None:
    scope: dict[str, Any] = {"user_id": "u1", "project": "/p", "tier_filter": ["working"]}
    assert not await prefer_exact_scan(_ScopeSession(False), **scope)

    assert not await prefer_exact_scan(_ScopeSession(True), **scope)
    assert await prefer_exact_scan(_ScopeSession(True), **scope | other)


async def test_no_project_filter_and_the_scope_of_rows_with_no_project_differ() -> None:
    scope: dict[str, Any] = {"user_id": "u1", "tier_filter": None}
    assert not await prefer_exact_scan(_ScopeSession(False), project=None, **scope)

    assert await prefer_exact_scan(_ScopeSession(True), project=[], **scope)


async def test_a_new_cap_counts_a_remembered_scope_again() -> None:
    scope: dict[str, Any] = {"user_id": "u1", "project": "/p", "tier_filter": None}
    assert not await prefer_exact_scan(_ScopeSession(False), **scope)
    _store({_KEY: 9000})

    assert await prefer_exact_scan(_ScopeSession(True), **scope)


async def test_the_remembered_scopes_have_a_size_limit(monkeypatch) -> None:
    monkeypatch.setattr(dense_scope, "_WIDE_MAX_SCOPES", 3)
    for number in range(10):
        await prefer_exact_scan(
            _ScopeSession(False), user_id=f"u{number}", project=None, tier_filter=None
        )

    assert 0 < len(dense_scope._wide_until) <= 3


@pytest.mark.parametrize("remembered", [False, True])
@pytest.mark.parametrize("tiers", [None, ["agent_reported"]], ids=["recall", "reports"])
async def test_a_full_pool_ends_the_search_after_one_wait(
    no_gucs, tiers: list[str] | None, remembered: bool
) -> None:
    if remembered:
        await _dense(_ScopeSession(False), tiers)
        no_gucs.clear()
    session = _ScopeSession(True)
    session.connection = AsyncMock(side_effect=PoolTimeoutError())

    with pytest.raises(PoolTimeoutError):
        await _dense(session, tiers)

    assert session.connection.await_count == 1
    assert session.sql == [] and no_gucs == []


async def test_a_cancel_of_the_count_ends_the_search(no_gucs) -> None:
    session = _ScopeSession(asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await _dense(session)

    assert len(session.sql) == 1 and no_gucs == []


_BUILDERS = {
    "dense": lambda exact: _build_dense_search_sql(
        384,
        ["semantic"],
        "proj-a",
        user_id=["u1", "u2"],
        role_filter=["user"],
        subagent_working_before="x",
        digested_raw_before="y",
        exact=exact,
    ),
    "nearest": lambda exact: _build_nearest_semantic_facts_sql(
        384, ["semantic"], "proj-a", user_id="u1", exact=exact
    ),
    "top_known": lambda exact: _build_top_known_facts_sql(384, "proj-a", user_id="u1", exact=exact),
}
_COMMON_FILTERS = ('"embeddingModel" = :emb_model', "embedding IS NOT NULL", "project = :project")
_FILTERS = {
    "dense": (
        '"userId" IN (:user_id_0, :user_id_1)',
        "tier IN ('semantic')",
        "role IN (:role_0)",
        ":age_sw_cutoff",
        ":age_dr_cutoff",
        sm_repo._and_not_hidden_sql(),
        *_COMMON_FILTERS,
    ),
    "nearest": ('"userId" = :user_id', "tier IN ('semantic')", '"isLatest" IS TRUE')
    + _COMMON_FILTERS,
    "top_known": ('"userId" = :user_id', "tier IN ('semantic','procedural')", '"isLatest" IS TRUE')
    + _COMMON_FILTERS,
}


@pytest.mark.parametrize("name", list(_BUILDERS))
def test_the_exact_plan_keeps_every_filter_and_changes_only_the_scan_order(name: str) -> None:
    index_sql, exact_sql = _BUILDERS[name](False), _BUILDERS[name](True)

    assert f"ORDER BY {_HALF_ORDER} ASC LIMIT :limit" in index_sql
    assert index_sql.replace(_HALF_ORDER, _FULL_ORDER) == exact_sql
    assert "halfvec" not in exact_sql
    scan = exact_sql.split(" ORDER BY ")[0]
    assert [f for f in _FILTERS[name] if f not in scan] == []


def _fact_index_predicate() -> tuple[str, set[str]]:
    """(the first condition of the index predicate, the tiers of the index predicate)."""
    path = Path(sm_repo.__file__).parents[1] / "migrations/versions/0025_facts_hnsw_index.py"
    spec = importlib.util.spec_from_file_location("_mig_0025_predicate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    latest, tiers = module.PREDICATE.split(" AND ")
    return latest, set(re.findall(r"'(\w+)'", tiers))


@pytest.mark.parametrize("tiers", [["semantic", "procedural"], ["semantic"], ["procedural"]])
@pytest.mark.parametrize("name", ["nearest", "top_known"])
def test_a_fact_statement_implies_the_predicate_of_the_fact_index(
    name: str, tiers: list[str]
) -> None:
    latest, indexed_tiers = _fact_index_predicate()
    sql = (
        _build_nearest_semantic_facts_sql(384, tiers, "proj-a", user_id="u1")
        if name == "nearest"
        else _build_top_known_facts_sql(384, "proj-a", user_id="u1")
    )
    scan = sql.split(" ORDER BY ")[0]

    assert latest == '"isLatest" IS TRUE'
    assert f" AND {latest} AND tier IN (" in scan
    listed = re.search(rf"{latest} AND tier IN \(([^)]*)\)", scan)
    assert listed is not None
    assert set(re.findall(r"'(\w+)'", listed[1])) <= indexed_tiers


@pytest.mark.parametrize(
    ("project", "own", "durable_counts"),
    [
        ("proj-a", "AND project = :project LIMIT", 1),
        (["a", "b"], "AND project IN (:project_0, :project_1) LIMIT", 1),
        ([], "AND project IS NULL LIMIT", 0),
        (None, '"userId" = :user_id LIMIT', 0),
    ],
    ids=["one", "linked", "null-only", "no-filter"],
)
def test_the_count_covers_each_part_of_a_scope(
    project: str | list[str] | None, own: str, durable_counts: int
) -> None:
    sql = _build_scope_count_sql("u1", project, None)

    durable = (
        "AND project IS NULL AND \"isLatest\" IS TRUE AND tier IN ('semantic','procedural') LIMIT"
    )
    assert own in sql
    assert sql.count(durable) == durable_counts
    assert sql.count("LIMIT :count_limit) AS scope") == 1 + durable_counts
    assert sql.count("< :count_limit") == 1
    assert sql.count('"userId" = :user_id') == 1 + durable_counts


@pytest.mark.parametrize(
    ("tiers", "counted"),
    [
        (["semantic"], True),
        (["semantic", "procedural"], True),
        (["working", "episodic", "semantic"], False),
        (None, False),
    ],
)
def test_a_tier_filter_of_one_or_two_names_adds_a_count_of_its_own(
    tiers: list[str] | None, counted: bool
) -> None:
    sql = _build_scope_count_sql(["u1", "u2"], "proj-a", tiers)

    assert (" OR (SELECT count(*)" in sql) is counted
    if counted:
        names = ",".join(f"'{tier}'" for tier in tiers or [])
        assert f'"userId" IN (:user_id_0, :user_id_1) AND tier IN ({names}) LIMIT' in sql


async def test_the_count_binds_each_owner_and_project_key() -> None:
    session = _ScopeSession(True)

    assert await prefer_exact_scan(
        session,  # type: ignore[arg-type]
        user_id=["u1", "u2"],
        project=["a", "b"],
        tier_filter=None,
    )

    assert session.params == [
        {
            "count_limit": 8001,
            "user_id_0": "u1",
            "user_id_1": "u2",
            "project_0": "a",
            "project_1": "b",
        }
    ]


def test_the_default_the_env_value_and_the_stored_value(monkeypatch) -> None:
    _store({})
    monkeypatch.setenv(_ENV, "")
    reset_settings_caches()
    assert dense_scan.dense_exact_max_rows() == 8000

    monkeypatch.setenv(_ENV, "500")
    reset_settings_caches()
    assert dense_scan.dense_exact_max_rows() == 500

    _store({_KEY: 0})
    assert dense_scan.dense_exact_max_rows() == 0


@pytest.mark.parametrize(("stored", "effective"), [(200_000, 100_000), (-5, 0)])
def test_a_stored_cap_out_of_range_is_clamped(stored: int, effective: int) -> None:
    _store({_KEY: stored})

    assert dense_scan.dense_exact_max_rows() == effective


@pytest.mark.parametrize("value", ["-1", "100001"])
def test_an_env_cap_out_of_range_fails_at_load(monkeypatch, value: str) -> None:
    monkeypatch.setenv(_ENV, value)
    reset_settings_caches()

    with pytest.raises(ValueError, match="memory_dense_exact_max_rows"):
        dense_scan.dense_exact_max_rows()


def test_the_key_is_a_tri_state_knob_that_the_settings_view_reports() -> None:
    knob = KNOBS_BY_KEY[_KEY]
    server = {_KEY: 0}
    _store(dict(server))

    view = settings_view.memory_settings_view(server)

    assert knob.tri_state and knob.optional and knob.env_var == _ENV
    assert (knob.lo, knob.hi) == (0, 100_000)
    assert MEMORY_KNOB_DEFAULTS[_KEY] is None and _KEY not in MEMORY_ENV_SEEDED
    assert _KEY in settings_view.MEMORY_SETTING_KEYS
    assert view[_KEY] == 0
    assert view["settingStatus"][_KEY] == {"effective": 0, "inherited": False}
    assert view["settingStatus"]["memoryHnswEfSearch"] == {"effective": 100, "inherited": True}
    assert view["memoryHnswIterativeScan"] == "relaxed_order"
