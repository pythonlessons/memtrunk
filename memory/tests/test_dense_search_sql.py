"""Unit tests for the SQL dense_search emits on its PostgreSQL branch: the pure
string builders and the per-transaction HNSW scan GUCs.

The builder tests assert the query SHAPE for the fixed-width ``vector(384)``
column. Three builders order their scan by the half-precision expression index
(migration 0011_halfvec_parent_hnsw) inside a MATERIALIZED ``ann`` CTE and compute the
similarity from the full-precision column outside it. The chunk builder keeps its own
full-precision index. The ``embeddingModel`` predicate is a plain bound ``:emb_model``
(never an inlined literal — the literal-vs-bind planner foot-gun is gone).
The GUC tests drive ``_apply_hnsw_scan_gucs`` against a recording session double,
so they need no DB either; the one exception is the SQLite-parity test at the
bottom, which runs the real ``dense_search`` on the in-memory test engine to prove
that branch still emits not a single extra statement. The live-Postgres proof that
``SET LOCAL`` is transaction-scoped is test_dense_search_gucs_pg.py.
"""

from __future__ import annotations

import inspect
import re
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import event

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared.settings import MemorySettings
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.repositories import session_memory as sm_repo
from memtrunk_memory.repositories.session_memory import (
    _apply_hnsw_scan_gucs,
    _build_dense_search_chunks_sql,
    _build_dense_search_sql,
    _build_nearest_semantic_facts_sql,
    _build_top_known_facts_sql,
    _iterative_scan_mode,
    _pgvector_at_least,
    dense_search,
    reset_hnsw_capability_for_testing,
)

_DIM = 384
_FULL_QVEC = "CAST(CAST(:qvec AS text) AS vector(384))"
_HALF_QVEC = "CAST(CAST(:qvec AS text) AS halfvec(384))"
_HALF_SCAN = f"ORDER BY (embedding::halfvec(384)) <=> {_HALF_QVEC}"
# The project predicate: own key, plus the NULL-project rows that are durable
# knowledge. Pinned once here — every builder below emits the same _project_sql fragment.
_OWN_PROJECT_OR_DURABLE_NULL = (
    " AND (project = :project OR (project IS NULL AND "
    "(tier IN ('semantic','procedural') OR "
    "(\"knowledgeType\" IS NOT NULL AND tier != 'agent_reported'))))"
)


def test_query_vector_is_cast_but_the_column_is_not():
    sql = _build_dense_search_sql(_DIM, None, None, user_id="u1")
    assert _FULL_QVEC in sql
    assert "embedding::vector(" not in sql  # native vector(384) column takes no cast


def test_orders_by_raw_distance_ascending_not_derived_similarity():
    sql = _build_dense_search_sql(_DIM, None, None, user_id="u1")
    assert f"{_HALF_SCAN} ASC LIMIT :limit" in sql
    assert f"ORDER BY embedding <=> {_FULL_QVEC} ASC" in sql
    assert "similarity DESC" not in sql


def test_similarity_alias_appears_only_in_the_select_list():
    sql = _build_dense_search_sql(_DIM, None, None, user_id="u1")
    assert f"SELECT id, 1 - (embedding <=> {_FULL_QVEC}) AS similarity FROM ann " in sql
    assert sql.count(" AS similarity") == 1


def test_model_predicate_is_a_plain_bound_param_never_an_inlined_literal():
    sql = _build_dense_search_sql(_DIM, None, None, user_id="u1")
    assert '"embeddingModel" = :emb_model' in sql
    # the expression index is not partial, so it is picked regardless of literal-vs-bind, so the
    # model name is NEVER inlined (no injection surface, no _SAFE_MODEL_NAME allowlist)
    assert "'Xenova" not in sql
    assert "'BAAI" not in sql


def test_keeps_embedding_is_not_null_and_the_remaining_bind_params():
    sql = _build_dense_search_sql(_DIM, None, None, user_id="u1")
    assert "embedding IS NOT NULL" in sql
    assert ":qvec" in sql
    assert ":limit" in sql


def test_tier_and_project_filters_still_chain_onto_the_built_sql():
    sql = _build_dense_search_sql(_DIM, ["semantic"], "proj-a", user_id="u1")
    assert " AND tier IN ('semantic')" in sql
    assert _OWN_PROJECT_OR_DURABLE_NULL in sql


# --- _build_dense_search_chunks_sql (per-turn embedding chunking) ----
#
# Same fixed-width-vector cast convention as _build_dense_search_sql, plus a
# DISTINCT ON (memory_id) collapsing every matching chunk to its parent
# memoryId's best (lowest) distance row — anti-dilution: a memory with
# several matching chunks must surface as exactly one row here, never one row
# per chunk. Also carries that winning chunk's own text out as chunk_text
# (for rerank chunk awareness) so recall.py can score chunk-surfaced
# candidates on their matching passage.


def test_chunks_query_vector_is_cast_but_the_column_is_not():
    sql = _build_dense_search_chunks_sql(_DIM, None, user_id="u1")
    assert "CAST(:qvec AS vector(384))" in sql
    assert "embedding::vector(" not in sql


def test_chunks_inner_query_orders_by_raw_distance_ascending_and_is_fanout_bound():
    sql = _build_dense_search_chunks_sql(_DIM, None, user_id="u1")
    assert "ORDER BY embedding <=> CAST(:qvec AS vector(384)) ASC LIMIT :fanout" in sql


def test_chunks_outer_query_dedups_via_distinct_on_taking_the_best_distance():
    sql = _build_dense_search_chunks_sql(_DIM, None, user_id="u1")
    assert sql.startswith("SELECT memory_id, best, chunk_text FROM (")
    assert "DISTINCT ON (memory_id) memory_id, dist AS best, chunk_text" in sql
    assert "ORDER BY memory_id, dist ASC" in sql
    assert sql.rstrip().endswith(") t ORDER BY best ASC LIMIT :limit")


def test_chunks_selects_from_the_chunk_table_aliasing_memoryId_to_memory_id():
    sql = _build_dense_search_chunks_sql(_DIM, None, user_id="u1")
    assert "FROM session_memory_chunk" in sql
    assert 'SELECT "memoryId" AS memory_id' in sql
    assert "text AS chunk_text" in sql


def test_chunks_model_predicate_is_a_plain_bound_param_never_an_inlined_literal():
    sql = _build_dense_search_chunks_sql(_DIM, None, user_id="u1")
    assert '"embeddingModel" = :emb_model' in sql
    assert "'Xenova" not in sql
    assert "'BAAI" not in sql


def test_chunks_keeps_ownership_and_embedding_is_not_null_and_the_remaining_bind_params():
    sql = _build_dense_search_chunks_sql(_DIM, None, user_id="u1")
    assert '"userId" = :user_id' in sql
    assert "embedding IS NOT NULL" in sql
    assert ":qvec" in sql
    assert ":fanout" in sql
    assert ":limit" in sql


def test_chunks_project_filter_chains_onto_the_built_sql():
    """The chunk table carries no tier, so the durability test for the NULL leg is a
    correlated EXISTS back onto the parent memory row."""
    sql = _build_dense_search_chunks_sql(_DIM, "proj-a", user_id="u1")
    assert " AND (project = :project OR (project IS NULL AND EXISTS (" in sql
    assert 'FROM session_memory parent WHERE parent.id = session_memory_chunk."memoryId"' in sql
    assert "parent.tier IN ('semantic','procedural')" in sql


def test_chunks_sql_has_no_tier_predicate():
    """session_memory_chunk carries no tier column — there is no tier_filter param, and an
    unscoped build mentions tier nowhere at all (the only tier reference the builder can
    emit is the parent-durability gate inside the project predicate)."""
    sql = _build_dense_search_chunks_sql(_DIM, None, user_id="u1")
    assert "tier" not in sql


# --- _build_nearest_semantic_facts_sql (cross-tier candidates) --


def _split_ann_cte(sql: str) -> tuple[str, str]:
    """(body of the leading ``ann`` CTE, the SQL after its closing parenthesis)."""
    opening = "WITH ann AS MATERIALIZED ("
    assert sql.startswith(opening)
    level = 1
    for i in range(len(opening), len(sql)):
        level += (sql[i] == "(") - (sql[i] == ")")
        if level == 0:
            return sql[len(opening) : i], sql[i + 1 :]
    raise AssertionError("the ann CTE is not closed")


def test_nearest_semantic_facts_selects_dedup_reinforce_columns_and_similarity():
    """`project` rides in the SELECT list, not just the predicate: the predicate is the
    INCLUSIVE recall scope (own project OR global), so a caller needing exact per-project
    partitioning — the retro dedup sweep, whose clusters must never span projects — narrows
    on the returned value."""
    sql = _build_nearest_semantic_facts_sql(_DIM, None, None, user_id="u1")
    assert sql.startswith("WITH ann AS MATERIALIZED (SELECT id, content, tier, ")
    assert (
        'SELECT id, content, tier, "knowledgeType", confidence, reinforcements, '
        '"sourceIds", importance, ts, project, 1 - distance AS similarity FROM nearest '
    ) in sql
    assert f"embedding <=> {_FULL_QVEC} AS distance FROM ann" in sql


def test_nearest_semantic_facts_tier_filter_is_parameterized_not_hardcoded():
    sql = _build_nearest_semantic_facts_sql(_DIM, ["semantic", "procedural"], None, user_id="u1")
    assert "tier = 'semantic'" not in sql  # the old single-tier hardcode is gone
    assert " AND tier IN ('semantic','procedural')" in sql
    assert '"isLatest" IS TRUE' in sql  # still hardcoded -- retired rows are never candidates


def test_nearest_semantic_facts_with_no_tier_filter_omits_the_tier_predicate():
    sql = _build_nearest_semantic_facts_sql(_DIM, None, None, user_id="u1")
    assert " AND tier IN" not in sql


def test_nearest_semantic_facts_filters_model_via_bound_param_like_dense_search():
    sql = _build_nearest_semantic_facts_sql(_DIM, None, None, user_id="u1")
    assert '"embeddingModel" = :emb_model' in sql
    assert "embedding IS NOT NULL" in sql


def test_nearest_semantic_facts_limit_is_a_bound_param_on_the_ordered_scan():
    sql = _build_nearest_semantic_facts_sql(_DIM, None, None, user_id="u1")
    ann, _ = _split_ann_cte(sql)
    assert ann.endswith(f"{_HALF_SCAN} ASC LIMIT :limit")
    assert "LIMIT 1" not in sql


def test_nearest_semantic_facts_floor_is_applied_outside_the_ordered_scan():
    """A distance filter inside the ordered HNSW scan makes iterative scan run to
    ``hnsw.max_scan_tuples`` whenever fewer than ``limit`` rows clear it."""
    sql = _build_nearest_semantic_facts_sql(_DIM, None, None, user_id="u1")
    ann, rest = _split_ann_cte(sql)
    nearest, outer = rest.removeprefix(", nearest AS MATERIALIZED (").split(") SELECT ", 1)
    assert ":min_similarity" not in ann and ":min_similarity" not in nearest
    assert "WHERE 1 - distance >= :min_similarity ORDER BY distance ASC" in outer
    assert outer.count(":min_similarity") == 1


def test_nearest_semantic_facts_keeps_ownership_bound_param():
    sql = _build_nearest_semantic_facts_sql(_DIM, None, None, user_id="u1")
    assert '"userId" = :user_id' in sql


def test_nearest_semantic_facts_project_filter_still_chains():
    sql = _build_nearest_semantic_facts_sql(_DIM, None, "proj-a", user_id="u1")
    assert _OWN_PROJECT_OR_DURABLE_NULL in sql


def test_nearest_semantic_facts_omits_project_filter_when_absent():
    """No project PREDICATE — asserted on the WHERE clause specifically, since `project` is
    now also a selected column and a bare `"project" not in sql` would fail on the SELECT
    list while proving nothing about the filter."""
    sql = _build_nearest_semantic_facts_sql(_DIM, None, None, user_id="u1")
    ann, _ = _split_ann_cte(sql)
    assert "project" not in ann[ann.index("WHERE") :]
    assert ":project" not in sql


def _ordered_scan_wheres(sql: str) -> list[str]:
    """WHERE text of every SELECT that has an ``ORDER BY ... <=> ... LIMIT``.

    One assumption keeps this simple: a SELECT's WHERE is the last ` WHERE ` before its
    ORDER BY that sits at the same parenthesis depth, so subqueries are skipped."""
    wheres = []
    for order in re.finditer(r"ORDER BY ", sql):
        depth = sql.count("(", 0, order.start()) - sql.count(")", 0, order.start())
        end, level = len(sql), depth
        for i in range(order.start(), len(sql)):
            level += (sql[i] == "(") - (sql[i] == ")")
            if level < depth:
                end = i
                break
        clause = sql[order.start() : end]
        if "LIMIT" not in clause or "<=>" not in clause.split("LIMIT")[0]:
            continue
        same_level = [
            w.start()
            for w in re.finditer(r" WHERE ", sql[: order.start()])
            if sql.count("(", 0, w.start()) - sql.count(")", 0, w.start()) == depth
        ]
        wheres.append(sql[same_level[-1] : order.start()])
    return wheres


def test_the_ordered_scan_where_helper_flags_the_old_floor_in_where_shape():
    old = (
        "SELECT id FROM t WHERE a = 1 AND 1 - (embedding <=> CAST(:q AS vector(384))) "
        ">= :m ORDER BY embedding <=> CAST(:q AS vector(384)) ASC LIMIT :limit"
    )
    nested = f"WITH n AS MATERIALIZED ({old}) SELECT id FROM n"
    assert any("<=>" in where for where in _ordered_scan_wheres(old))
    assert any("<=>" in where for where in _ordered_scan_wheres(nested))


_VECTOR_BUILDERS = {
    _build_dense_search_sql: lambda build, p: build(_DIM, ["semantic"], p, user_id="u1"),
    _build_dense_search_chunks_sql: lambda build, p: build(_DIM, p, user_id="u1"),
    _build_nearest_semantic_facts_sql: lambda build, p: build(_DIM, ["semantic"], p, user_id="u1"),
    _build_top_known_facts_sql: lambda build, p: build(_DIM, p, user_id="u1"),
}


def test_the_distance_guard_covers_every_vector_builder():
    found = {
        name
        for name, fn in vars(sm_repo).items()
        if re.fullmatch(r"_build_\w+_sql", name)
        and inspect.isfunction(fn)
        and "<=>" in inspect.getsource(fn)
    }
    assert found == {fn.__name__ for fn in _VECTOR_BUILDERS}


@pytest.mark.parametrize(
    ("build", "call"), list(_VECTOR_BUILDERS.items()), ids=[fn.__name__ for fn in _VECTOR_BUILDERS]
)
@pytest.mark.parametrize("project", [None, "proj-a"])
def test_no_vector_builder_filters_on_distance_inside_the_ordered_scan(build, call, project):
    wheres = _ordered_scan_wheres(call(build, project))
    assert wheres, "the builder no longer has an ORDER BY <=> ... LIMIT the guard can inspect"
    assert not any("<=>" in where for where in wheres)


_HALF_BUILDERS = {
    "dense": lambda dim, project: _build_dense_search_sql(dim, ["semantic"], project, user_id="u1"),
    "nearest": lambda dim, project: _build_nearest_semantic_facts_sql(
        dim, ["semantic"], project, user_id="u1"
    ),
    "top_known": lambda dim, project: _build_top_known_facts_sql(dim, project, user_id="u1"),
}
_CHUNK_SQL_UNSCOPED = (
    "SELECT memory_id, best, chunk_text FROM (SELECT DISTINCT ON (memory_id) memory_id, "
    'dist AS best, chunk_text FROM (SELECT "memoryId" AS memory_id, '
    "embedding <=> CAST(:qvec AS vector(384)) AS dist, text AS chunk_text "
    'FROM session_memory_chunk WHERE "userId" = :user_id AND embedding IS NOT NULL '
    'AND "embeddingModel" = :emb_model '
    "ORDER BY embedding <=> CAST(:qvec AS vector(384)) ASC LIMIT :fanout) inner_scan "
    "ORDER BY memory_id, dist ASC) t ORDER BY best ASC LIMIT :limit"
)
_CHUNK_SQL_PROJECT = (
    "SELECT memory_id, best, chunk_text FROM (SELECT DISTINCT ON (memory_id) memory_id, "
    'dist AS best, chunk_text FROM (SELECT "memoryId" AS memory_id, '
    "embedding <=> CAST(:qvec AS vector(384)) AS dist, text AS chunk_text "
    'FROM session_memory_chunk WHERE "userId" = :user_id AND embedding IS NOT NULL '
    'AND "embeddingModel" = :emb_model '
    "AND (project = :project OR (project IS NULL AND EXISTS (SELECT 1 FROM session_memory parent "
    "WHERE parent.id = session_memory_chunk.\"memoryId\" AND "
    "(parent.tier IN ('semantic','procedural') OR "
    "(parent.\"knowledgeType\" IS NOT NULL AND parent.tier != 'agent_reported'))))) "
    "ORDER BY embedding <=> CAST(:qvec AS vector(384)) ASC LIMIT :fanout) inner_scan "
    "ORDER BY memory_id, dist ASC) t ORDER BY best ASC LIMIT :limit"
)


@pytest.mark.parametrize("project", [None, "proj-a"])
@pytest.mark.parametrize("name", list(_HALF_BUILDERS))
def test_builders_order_by_the_half_precision_expression(name, project):
    ann, _ = _split_ann_cte(_HALF_BUILDERS[name](_DIM, project))
    assert ann.endswith(f"{_HALF_SCAN} ASC LIMIT :limit")
    assert ann.count("ORDER BY") == 1


@pytest.mark.parametrize("project", [None, "proj-a"])
@pytest.mark.parametrize("name", list(_HALF_BUILDERS))
def test_similarity_is_computed_from_the_full_precision_column(name, project):
    ann, outer = _split_ann_cte(_HALF_BUILDERS[name](_DIM, project))
    assert f"embedding <=> {_FULL_QVEC}" in outer
    assert "halfvec" not in outer
    assert "halfvec" not in ann.split(" ORDER BY ")[0]


@pytest.mark.parametrize("project", [None, "proj-a"])
@pytest.mark.parametrize("name", list(_HALF_BUILDERS))
def test_query_vector_is_cast_through_text_in_each_use(name, project):
    sql = _HALF_BUILDERS[name](_DIM, project)
    assert "CAST(:qvec AS vector" not in sql
    assert "CAST(:qvec AS halfvec" not in sql
    assert sql.count(":qvec") == sql.count("CAST(CAST(:qvec AS text) AS ")


def test_chunk_builder_is_unchanged():
    assert _build_dense_search_chunks_sql(_DIM, None, user_id="u1") == _CHUNK_SQL_UNSCOPED
    assert _build_dense_search_chunks_sql(_DIM, "proj-a", user_id="u1") == _CHUNK_SQL_PROJECT


@pytest.mark.parametrize("name", list(_HALF_BUILDERS))
def test_builders_use_the_schema_vector_dim(name):
    sql = _HALF_BUILDERS[name](7, None)
    widths = re.findall(r"(?:vector|halfvec)\((\d+)\)", sql)
    assert set(widths) == {"7"}
    assert "AS vector(7))" in sql and "(embedding::halfvec(7))" in sql and "AS halfvec(7))" in sql
    assert "384" not in sql


# --- _build_top_known_facts_sql (the <known_facts> digest query) ----


def test_top_known_facts_selects_only_the_three_prompt_fields():
    sql = _build_top_known_facts_sql(_DIM, None, user_id="u1")
    ann, outer = _split_ann_cte(sql)
    assert ann.startswith('SELECT content, tier, "knowledgeType", embedding FROM session_memory ')
    assert outer.startswith(' SELECT content, tier, "knowledgeType" FROM ann ')
    assert "similarity" not in sql
    assert "SELECT id" not in sql


def test_top_known_facts_hardcodes_both_semantic_and_procedural_tiers():
    sql = _build_top_known_facts_sql(_DIM, None, user_id="u1")
    assert " AND tier IN ('semantic','procedural')" in sql


def test_top_known_facts_filters_model_via_bound_param():
    sql = _build_top_known_facts_sql(_DIM, None, user_id="u1")
    assert '"embeddingModel" = :emb_model' in sql
    assert "embedding IS NOT NULL" in sql


def test_top_known_facts_keeps_ownership_bound_param():
    sql = _build_top_known_facts_sql(_DIM, None, user_id="u1")
    assert '"userId" = :user_id' in sql


def test_top_known_facts_limit_is_a_bound_param():
    sql = _build_top_known_facts_sql(_DIM, None, user_id="u1")
    ann, _ = _split_ann_cte(sql)
    assert ann.endswith(f"{_HALF_SCAN} ASC LIMIT :limit")
    assert sql.count("LIMIT") == 1


def test_top_known_facts_project_filter_chains():
    sql = _build_top_known_facts_sql(_DIM, "proj-a", user_id="u1")
    assert _OWN_PROJECT_OR_DURABLE_NULL in sql


def test_top_known_facts_omits_project_filter_when_absent():
    sql = _build_top_known_facts_sql(_DIM, None, user_id="u1")
    assert "project" not in sql


# --- per-transaction HNSW scan GUCs --------------------------------------


class _RecordingSession:
    """Records the SQL of every statement ``_apply_hnsw_scan_gucs`` issues.

    Implements only what that helper touches: ``begin_nested()`` as an async
    context manager (the SAVEPOINT that contains a failing GUC) and ``execute()``,
    whose result answers the capability probe.
    """

    def __init__(self, *, probe: Any = None, fail_on: str | None = None):
        self.statements: list[str] = []
        self.savepoints = 0
        self._probe = probe
        self._fail_on = fail_on

    def begin_nested(self):
        self.savepoints += 1
        return nullcontext()

    async def execute(self, stmt, params=None):
        sql = str(stmt)
        self.statements.append(sql)
        if self._fail_on is not None and self._fail_on in sql:
            raise RuntimeError("unrecognized configuration parameter")
        return SimpleNamespace(first=lambda: self._probe)

    @property
    def guc_statements(self) -> list[str]:
        return [s for s in self.statements if s.startswith("SET LOCAL")]

    @property
    def probe_count(self) -> int:
        return sum("current_setting" in s for s in self.statements)


def _probe_row(*, mode: str | None, version: str | None) -> SimpleNamespace:
    return SimpleNamespace(mode=mode, version=version)


# pgvector already loaded in the backend, so the GUC reports its current value.
_GUC_DEFINED = _probe_row(mode="off", version="0.8.5")
# Cold PgBouncer backend: pgvector's shared library (and so its GUCs) not yet
# loaded, but the catalog still knows the installed version.
_COLD_BACKEND = _probe_row(mode=None, version="0.8.5")
_PRE_080 = _probe_row(mode=None, version="0.7.4")


async def test_ef_search_is_set_local_from_the_configured_int(monkeypatch):
    monkeypatch.setenv("MEMORY_HNSW_EF_SEARCH", "137")
    reset_settings_caches()
    session = _RecordingSession(probe=_GUC_DEFINED)

    await _apply_hnsw_scan_gucs(session)

    assert session.guc_statements[0] == "SET LOCAL hnsw.ef_search = 137"


async def test_iterative_scan_is_set_when_pgvector_defines_the_guc():
    session = _RecordingSession(probe=_GUC_DEFINED)

    await _apply_hnsw_scan_gucs(session)

    assert session.guc_statements == [
        "SET LOCAL hnsw.ef_search = 100",
        "SET LOCAL hnsw.iterative_scan = relaxed_order",
    ]


async def test_a_cold_backend_still_gets_iterative_scan_via_the_catalog_version():
    # The GUC probe returns NULL until pgvector's library loads on the backend's
    # first vector op; extversion needs no load, so it must carry the decision.
    session = _RecordingSession(probe=_COLD_BACKEND)

    await _apply_hnsw_scan_gucs(session)

    assert "SET LOCAL hnsw.iterative_scan = relaxed_order" in session.guc_statements


async def test_a_null_probe_on_pre_080_suppresses_the_set_without_raising():
    session = _RecordingSession(probe=_PRE_080)

    await _apply_hnsw_scan_gucs(session)

    assert session.guc_statements == ["SET LOCAL hnsw.ef_search = 100"]


async def test_no_extension_at_all_suppresses_the_set():
    session = _RecordingSession(probe=_probe_row(mode=None, version=None))

    await _apply_hnsw_scan_gucs(session)

    assert session.guc_statements == ["SET LOCAL hnsw.ef_search = 100"]


async def test_off_skips_the_iterative_scan_set_and_never_probes(monkeypatch):
    monkeypatch.setenv("MEMORY_HNSW_ITERATIVE_SCAN", "off")
    reset_settings_caches()
    session = _RecordingSession(probe=_GUC_DEFINED)

    await _apply_hnsw_scan_gucs(session)

    assert session.guc_statements == ["SET LOCAL hnsw.ef_search = 100"]
    assert session.probe_count == 0


async def test_the_capability_probe_runs_once_per_process():
    first, second = _RecordingSession(probe=_GUC_DEFINED), _RecordingSession(probe=_GUC_DEFINED)

    await _apply_hnsw_scan_gucs(first)
    await _apply_hnsw_scan_gucs(second)

    assert first.probe_count == 1
    assert second.probe_count == 0  # cached per process, not per recall
    assert "SET LOCAL hnsw.iterative_scan = relaxed_order" in second.guc_statements


async def test_reset_hnsw_capability_for_testing_forces_a_reprobe():
    await _apply_hnsw_scan_gucs(_RecordingSession(probe=_GUC_DEFINED))
    reset_hnsw_capability_for_testing()
    session = _RecordingSession(probe=_GUC_DEFINED)

    await _apply_hnsw_scan_gucs(session)

    assert session.probe_count == 1


async def test_the_gucs_are_issued_inside_one_savepoint():
    # A GUC that errors aborts the whole transaction; the SAVEPOINT is what keeps
    # the dense query runnable afterwards (recall is fail-open).
    session = _RecordingSession(probe=_GUC_DEFINED)

    await _apply_hnsw_scan_gucs(session)

    assert session.savepoints == 1


async def test_a_failing_guc_is_swallowed_rather_than_raised_into_recall():
    session = _RecordingSession(probe=_GUC_DEFINED, fail_on="ef_search")

    await _apply_hnsw_scan_gucs(session)  # must not raise

    assert session.guc_statements == ["SET LOCAL hnsw.ef_search = 100"]


@pytest.mark.parametrize(
    "mode", ["relaxed_order; DROP TABLE session_memory", "", "RELAXED_ORDER", "strict order"]
)
async def test_an_unrecognized_mode_can_never_reach_sql(monkeypatch, mode: str):
    # Settings' Literal rejects these at boot; this is the second gate, at the
    # f-string interpolation site itself.
    assert _iterative_scan_mode(mode) is None
    monkeypatch.setattr(
        sm_repo,
        "get_settings",
        lambda: SimpleNamespace(memory_hnsw_ef_search=100, memory_hnsw_iterative_scan=mode),
    )
    session = _RecordingSession(probe=_GUC_DEFINED)

    await _apply_hnsw_scan_gucs(session)

    assert session.guc_statements == ["SET LOCAL hnsw.ef_search = 100"]
    assert not any("DROP" in s for s in session.statements)


async def test_a_non_integer_ef_search_can_never_reach_sql(monkeypatch):
    monkeypatch.setattr(
        sm_repo,
        "get_settings",
        lambda: SimpleNamespace(
            memory_hnsw_ef_search="100; DROP TABLE session_memory",
            memory_hnsw_iterative_scan="relaxed_order",
        ),
    )
    session = _RecordingSession(probe=_GUC_DEFINED)

    await _apply_hnsw_scan_gucs(session)  # int() raises, the helper swallows it

    assert session.statements == []


def test_settings_reject_an_unknown_iterative_scan_mode(monkeypatch):
    monkeypatch.setenv("MEMORY_HNSW_ITERATIVE_SCAN", "relaxed_order; DROP TABLE session_memory")
    with pytest.raises(ValidationError):
        MemorySettings()


@pytest.mark.parametrize("value", ["0", "-1", "1001", "100000"])
def test_settings_reject_an_ef_search_outside_pgvectors_range(monkeypatch, value: str):
    # pgvector accepts hnsw.ef_search in 1..1000; anything else is rejected by
    # Postgres inside _apply_hnsw_scan_gucs' savepoint on EVERY recall, leaving the
    # scan untuned behind one warn per recall. Boot is where that must fail.
    monkeypatch.setenv("MEMORY_HNSW_EF_SEARCH", value)
    with pytest.raises(ValidationError):
        MemorySettings()


@pytest.mark.parametrize("value", ["1", "1000"])
def test_settings_accept_pgvectors_range_endpoints(monkeypatch, value: str):
    monkeypatch.setenv("MEMORY_HNSW_EF_SEARCH", value)
    assert MemorySettings().memory_hnsw_ef_search == int(value)


@pytest.mark.parametrize(
    ("version", "expected"),
    [("0.8.5", True), ("0.8.0", True), ("0.8", True), ("1.0.0", True), ("0.7.4", False)],
)
def test_pgvector_at_least_compares_major_minor(version: str, expected: bool):
    assert _pgvector_at_least(version, (0, 8)) is expected


@pytest.mark.parametrize("version", [None, "", "unknown", "0.x"])
def test_pgvector_at_least_treats_an_unparseable_version_as_too_old(version):
    assert _pgvector_at_least(version, (0, 8)) is False


async def test_sqlite_dense_search_emits_no_hnsw_statements(db_engine):
    """The SQLite path stays byte-identical: no SET LOCAL, no capability probe."""
    statements: list[str] = []

    @event.listens_for(db_engine.sync_engine, "before_cursor_execute")
    def _capture(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        statements.append(statement)

    await dense_search(
        get_memory_sessionmaker(), user_id="u1", query_vector=[0.1] * _DIM, embedding_model="m", limit=5
    )

    assert statements, "the ORM dense path must still have run a query"
    assert not any("hnsw" in s.lower() or "SET LOCAL" in s for s in statements)


class _ChunkLegSession(_RecordingSession):
    """A PostgreSQL-dialect session double that also answers the chunk SELECT with no rows."""

    def get_bind(self) -> SimpleNamespace:
        return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

    async def execute(self, stmt, params=None):
        result = await super().execute(stmt, params)
        if str(stmt).lstrip().startswith("SELECT memory_id"):
            return []
        return result


async def test_dense_search_chunks_sets_the_hnsw_scan_gucs_before_its_select():
    """Without the GUCs the chunk scan stops at pgvector's ef_search and returns fewer than
    ``fanout`` rows whenever the owner or project predicate drops most of the nearest chunks."""
    session = _ChunkLegSession(probe=_GUC_DEFINED)

    class _CM:
        async def __aenter__(self):
            return session

        async def __aexit__(self, *exc_info):
            return False

    result = await sm_repo.dense_search_chunks(
        lambda: _CM(), user_id="u1", query_vector=[0.0] * 384, embedding_model="m"
    )

    assert result == []
    assert session.guc_statements == [
        "SET LOCAL hnsw.ef_search = 100",
        "SET LOCAL hnsw.iterative_scan = relaxed_order",
    ]
    assert session.statements.index(session.guc_statements[0]) < next(
        i for i, sql in enumerate(session.statements) if sql.startswith("SELECT memory_id")
    )
