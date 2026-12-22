"""Repository for SessionMemory and MemoryConcept (hybrid retrieval index).

Enrichment rows
are inserted by the enrichment pipeline; hybrid lexical/dense/concept queries here back
memory/retrieval/recall.py. All read functions are userId-scoped — no cross-user
leakage, ever.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import cache
from itertools import batched
from typing import Any, Final, cast

import asyncpg
import sqlalchemy.exc
from sqlalchemy import (
    ColumnElement,
    CursorResult,
    Text,
    and_,
    any_,
    bindparam,
    case,
    delete,
    false,
    func,
    insert,
    literal,
    literal_column,
    not_,
    or_,
    select,
    text,
    type_coerce,
    union_all,
    update,
)
from sqlalchemy import cast as sql_cast
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import aliased, defer, load_only
from sqlalchemy.sql.expression import FunctionElement
from sqlalchemy.types import Integer, NullType

from ..shared import extensions
from ..shared.fts_terms import FtsQuery, TermStats, build_fts_query, term_stats
from ..shared.platform import clock
from ..shared.models import (
    FTS5_AVAILABLE,
    IMPORTED_SIDECHAIN_AGENT_ID,
    MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES,
    MEMORY_NON_PROMOTABLE_SESSION_KINDS,
    MEMORY_ROLES,
    MEMORY_TIERS,
    MemoryCaptureTurn,
    MemoryConcept,
    MemoryPrincipalProject,
    SessionMemory,
    SessionMemoryArchive,
    SessionMemoryChunk,
)
from ..shared.platform.vector_type import VECTOR_DIM
from ..shared.zstd_codec import compress_text
from ..shared.platform.logs import logger
from ..shared.runtime_config import get_settings, int_setting, str_setting
from ..shared.vector_scan import scan_top_k
from .graph import delete_memory_mentions, reconcile_entities
from .principals import hard_off_exists
from .session_memory_archive import consenting_owners
from .subagent_turn_fact_run import delete_runs_of_reports


def _tier_list(tiers: Sequence[str] | None) -> list[str] | None:
    """Validated tier filter: None (= every tier but agent_reported) or the known subset of *tiers*.

    Unknown names are dropped rather than raised — the filter is a whitelist, and
    recall is fail-open. Returning [] (nothing valid) makes every search yield no
    rows, which is the correct read of an all-invalid filter.
    """
    if tiers is None:
        return [t for t in MEMORY_TIERS if t != "agent_reported"]
    return [t for t in tiers if t in MEMORY_TIERS]


def _tier_sql(tiers: list[str] | None, *, column: str = "tier") -> str:
    """`` AND <column> IN ('a','b')`` fragment for the raw-SQL query paths.

    Values are interpolated literally BUT only ever from the MEMORY_TIERS
    whitelist (enforced by _tier_list) — never from user input.
    """
    if tiers is None:
        return ""
    if not tiers:
        return f" AND {column} IN ('')"  # valid SQL, matches nothing
    return f" AND {column} IN (" + ",".join(f"'{t}'" for t in tiers) + ")"


def _role_list(roles: Sequence[str] | None) -> list[str] | None:
    """Validated role filter: None (= every row class) or the known-role subset of
    *roles* — the row-class narrowing, the sibling of ``_tier_list``.

    Same whitelist-and-drop contract: unknown names are dropped rather than raised,
    and an all-invalid filter collapses to [] (matches nothing), which is the correct
    read of "only row classes that don't exist". Deliberately INCLUSIVE-only: an
    exclude form would WIDEN on a dropped unknown name, while a dropped name here can
    only ever narrow.
    """
    if roles is None:
        return None
    return [r for r in roles if r in MEMORY_ROLES]


def _role_sql(roles: list[str] | None, *, alias: str = "") -> str:
    """`` AND <alias>role IN (:role_0, ...)`` fragment for the raw-SQL query paths
    (bound params from ``_role_sql_params``).

    Bound, not interpolated like ``_tier_sql``: nothing about the planner needs a
    literal here, so the filter carries no interpolation site at all — the whitelist
    in ``_role_list`` is then a vocabulary gate rather than the injection gate.
    """
    if roles is None:
        return ""
    if not roles:
        return f" AND {alias}role IN ('')"  # valid SQL, matches nothing
    return f" AND {alias}role IN (" + ", ".join(f":role_{i}" for i in range(len(roles))) + ")"


def _role_sql_params(roles: list[str] | None) -> dict[str, str]:
    """Bound-param dict matching _role_sql's placeholders."""
    if not roles:
        return {}
    return {f"role_{i}": value for i, value in enumerate(roles)}


_WORKING_TIER: Final = "working"
_EPISODIC_TIER: Final = "episodic"
_SUBAGENT_SESSION_KIND: Final = "subagent"
_VERBATIM_ROLES: Final = ("user", "assistant")
_SUBAGENT_CUTOFF_PARAM: Final = "age_sw_cutoff"
_DIGESTED_RAW_CUTOFF_PARAM: Final = "age_dr_cutoff"


def _age_exclusion_orm(
    subagent_working_before: str | None, digested_raw_before: str | None
) -> ColumnElement[bool] | None:
    """Recall-side age/class exclusion as an ORM predicate over ``SessionMemory``, or
    None when both cutoffs are unset (no predicate at all).

    Each cutoff is an ISO-8601 ``ts`` bound (compared lexicographically, like
    ``_expiry_clause``; a row stamped exactly at the cutoff IS excluded). Written as the
    NULL-safe De Morgan of "excluded": a subagent *working* row (the ``tier`` check keeps
    ``agent_reported`` rows carrying the same sessionKind) or a digested verbatim
    episodic turn (``role`` keeps the digest/fact rows). A NULL ``sessionKind`` is never
    ``subagent``, so it is never excluded.
    """
    conjuncts: list[ColumnElement[bool]] = []
    if subagent_working_before is not None:
        conjuncts.append(
            or_(
                SessionMemory.tier != _WORKING_TIER,
                SessionMemory.sessionKind.is_distinct_from(_SUBAGENT_SESSION_KIND),
                SessionMemory.ts > subagent_working_before,
            )
        )
    if digested_raw_before is not None:
        conjuncts.append(
            or_(
                SessionMemory.tier != _EPISODIC_TIER,
                SessionMemory.role.not_in(_VERBATIM_ROLES),
                SessionMemory.ts > digested_raw_before,
            )
        )
    return and_(*conjuncts) if conjuncts else None


def _age_exclusion_conjuncts(
    subagent_working_before: str | None, digested_raw_before: str | None, *, alias: str = ""
) -> list[str]:
    """Raw-SQL twin of ``_age_exclusion_orm``: one parenthesised conjunct per set
    cutoff (cutoff values come from ``_age_exclusion_sql_params`` as bound params)."""
    verbatim = ", ".join(f"'{r}'" for r in _VERBATIM_ROLES)
    conjuncts = []
    if subagent_working_before is not None:
        conjuncts.append(
            f"({alias}tier <> '{_WORKING_TIER}' "
            f"OR {alias}\"sessionKind\" IS DISTINCT FROM '{_SUBAGENT_SESSION_KIND}' "
            f"OR {alias}ts > :{_SUBAGENT_CUTOFF_PARAM})"
        )
    if digested_raw_before is not None:
        conjuncts.append(
            f"({alias}tier <> '{_EPISODIC_TIER}' OR {alias}role NOT IN ({verbatim}) "
            f"OR {alias}ts > :{_DIGESTED_RAW_CUTOFF_PARAM})"
        )
    return conjuncts


def _age_exclusion_sql(
    subagent_working_before: str | None, digested_raw_before: str | None, *, alias: str = ""
) -> str:
    """`` AND (...) AND (...)`` fragment for the session_memory raw-SQL scans; the empty
    string when both cutoffs are unset, so the emitted text is then unchanged."""
    conjuncts = _age_exclusion_conjuncts(subagent_working_before, digested_raw_before, alias=alias)
    return "".join(f" AND {c}" for c in conjuncts)


def _age_exclusion_sql_params(
    subagent_working_before: str | None, digested_raw_before: str | None
) -> dict[str, str]:
    """Bound-param dict matching the placeholders of ``_age_exclusion_sql``."""
    params = {}
    if subagent_working_before is not None:
        params[_SUBAGENT_CUTOFF_PARAM] = subagent_working_before
    if digested_raw_before is not None:
        params[_DIGESTED_RAW_CUTOFF_PARAM] = digested_raw_before
    return params


def _ownership_clause(user_id: str | list[str], *, alias: str = "") -> str:
    """Raw-SQL ownership predicate: the user's own rows only (no
    cross-user oracle, no shared rows). *alias* prefixes the column reference
    ("sm." for the FTS join). A list scopes to any of several owners (the
    project-sharing widened pool scope; bound params come from
    _ownership_clause_params). Unlike _project_orm there is no None case —
    ownership scoping is never optional.

    An empty list renders the guaranteed-false ``1 = 0`` rather than the
    syntactically invalid ``IN ()`` — matching _ownership_orm's SQLAlchemy
    ``in_([])`` degenerate-false behavior on the ORM side. A share-scope
    resolver bug that produces ``[]`` must fail CLOSED (zero rows) on both
    dialects, never a SQL error and never an accidental full-table match.
    """
    uid = f'{alias}"userId"'
    if isinstance(user_id, str):
        return f"{uid} = :user_id"
    if not user_id:
        return "1 = 0"
    placeholders = ", ".join(f":user_id_{i}" for i in range(len(user_id)))
    return f"{uid} IN ({placeholders})"


def _ownership_clause_params(user_id: str | list[str]) -> dict[str, str]:
    """Bound-param dict matching _ownership_clause's placeholders."""
    if isinstance(user_id, str):
        return {"user_id": user_id}
    return {f"user_id_{i}": value for i, value in enumerate(user_id)}


def _ownership_orm(user_id: str | list[str]):  # noqa: ANN202 — SQLAlchemy expression type
    """ORM twin of _ownership_clause."""
    if isinstance(user_id, str):
        return SessionMemory.userId == user_id
    return SessionMemory.userId.in_(user_id)


_SEMANTIC_PROCEDURAL_TIERS: Final = ("semantic", "procedural")
_TEXT_PREFILTER_MAX_KEYS: Final = 500


def _durable_knowledge_orm():  # noqa: ANN202 — SQLAlchemy expression type
    """The rows whose NULL project makes them GLOBAL rather than merely unattributed:
    consolidated semantic/procedural rows and any typed-knowledge row state
    knowledge that holds whatever the caller is working on. Everything else with a NULL
    project — a working/episodic turn captured before its project could be resolved —
    belongs to that unresolved project alone, so the NULL bucket is not a global bucket
    and admitting all of it into every project's recall was a cross-project leak."""
    return or_(
        SessionMemory.tier.in_(list(_SEMANTIC_PROCEDURAL_TIERS)),
        SessionMemory.knowledgeType.is_not(None),
    )


def _durable_knowledge_sql(alias: str = "") -> str:
    """Raw-SQL twin of _durable_knowledge_orm. Tier values are interpolated literally
    but only ever from the module constant — never from user input (same contract as
    _tier_sql)."""
    tiers = ",".join(f"'{tier}'" for tier in _SEMANTIC_PROCEDURAL_TIERS)
    return f'{alias}tier IN ({tiers}) OR {alias}"knowledgeType" IS NOT NULL'


def _project_equals(project: str | None):  # noqa: ANN202 — SQLAlchemy expression type
    """NULL-safe project equality: project=None matches only NULL-project rows;
    project='x' matches only rows whose project == 'x'. Distinct from
    _project_orm's broader "own project OR global durable knowledge" recall filter —
    this is exact ownership scoping for the per-user/per-project knowledge tier,
    portable across SQLite/PostgreSQL like fetch_embedding_stale's
    embeddingModel.is_distinct_from check further below."""
    return SessionMemory.project.is_not_distinct_from(project)


def _project_exact(project: str | None):  # noqa: ANN202 — SQLAlchemy expression type
    """The same rows as _project_equals, written as `project IS NULL` or `project = $n`.

    PostgreSQL cannot answer IS NOT DISTINCT FROM with a btree on project. It can answer this form."""
    return SessionMemory.project.is_(None) if project is None else SessionMemory.project == project


def _project_orm(project: str | list[str] | None):  # noqa: ANN202 — SQLAlchemy expression type
    """Project-isolation filter. Three scopes, one per distinct meaning — the overload
    that made a resolved and an UNRESOLVED
    project read the same is what leaked one project's turns into another's recall:

    * a str/non-empty list — the request's own project (a list being the
      expanded key set of the project links), plus the NULL-project rows that are
      durable knowledge (_durable_knowledge_orm); an unattributed working/episodic
      turn is NOT admitted.
    * None — no filter at all: cross-project recall, the admin `memoryCrossProject`
      scope.
    * an EMPTY list — the unattributed request's own scope: its rows ARE the
      NULL-project ones, so it reads exactly those (every tier, no durability test)
      and never another of the caller's projects.
    """
    if project is None:
        return None
    if isinstance(project, str):
        own = SessionMemory.project == project
    elif project:
        own = SessionMemory.project.in_(project)
    else:
        return _project_equals(None)
    return or_(own, and_(SessionMemory.project.is_(None), _durable_knowledge_orm()))


def _project_sql(project: str | list[str] | None, *, alias: str = "") -> str:
    """Raw-SQL twin of _project_orm (bound params from _project_sql_params)."""
    if project is None:
        return ""
    col = f"{alias}project"
    if isinstance(project, str):
        own = f"{col} = :project"
    elif project:
        own = f"{col} IN (" + ", ".join(f":project_{i}" for i in range(len(project))) + ")"
    else:
        return f" AND {col} IS NULL"
    return f" AND ({own} OR ({col} IS NULL AND ({_durable_knowledge_sql(alias)})))"


def _chunk_project_orm(project: str | list[str]):  # noqa: ANN202 — SQLAlchemy expression type
    """_project_orm for the session_memory_chunk scan. The chunk table carries neither
    `tier` nor `knowledgeType` (see the model), so the durability test that admits a
    NULL-project row resolves on the PARENT session_memory row through one EXISTS —
    same three scopes, same admitted rows, expressed one join away."""
    if isinstance(project, str):
        own = SessionMemoryChunk.project == project
    elif project:
        own = SessionMemoryChunk.project.in_(project)
    else:
        return SessionMemoryChunk.project.is_(None)
    durable_parent = (
        select(SessionMemory.id)
        .where(SessionMemory.id == SessionMemoryChunk.memoryId, _durable_knowledge_orm())
        .exists()
    )
    return or_(own, and_(SessionMemoryChunk.project.is_(None), durable_parent))


def _chunk_project_sql(project: str | list[str] | None) -> str:
    """Raw-SQL twin of _chunk_project_orm (bound params from _project_sql_params)."""
    if project is None:
        return ""
    if isinstance(project, str):
        own = "project = :project"
    elif project:
        own = "project IN (" + ", ".join(f":project_{i}" for i in range(len(project))) + ")"
    else:
        return " AND project IS NULL"
    durable_parent = (
        "EXISTS (SELECT 1 FROM session_memory parent "
        'WHERE parent.id = session_memory_chunk."memoryId" '
        f"AND ({_durable_knowledge_sql('parent.')}))"
    )
    return f" AND ({own} OR (project IS NULL AND {durable_parent}))"


def _project_sql_params(project: str | list[str] | None) -> dict[str, str]:
    """Bound-param dict matching _project_sql's (and _chunk_project_sql's) placeholders."""
    if project is None:
        return {}
    if isinstance(project, str):
        return {"project": project}
    return {f"project_{i}": value for i, value in enumerate(project)}


def _stored_vector(column: Any) -> Any:
    """*column* as stored, without the ``Vector`` type's decode: ``scan_top_k`` scores the bytes."""
    return type_coerce(column, NullType())


def _pgvector_literal(vector: list[float]) -> str:
    """Format a float list as a pgvector text-input literal: ``'[v1,v2,...]'``."""
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


# pgvector's own enum for hnsw.iterative_scan (src/hnsw.c). The configured mode is
# f-string-interpolated into a SET LOCAL, so it is matched against this whitelist
# before it can reach SQL — the Settings Literal is the boot-time gate, this is the
# gate at the interpolation site.
HNSW_ITERATIVE_SCAN_MODES: Final = frozenset({"off", "relaxed_order", "strict_order"})
# First pgvector release defining hnsw.iterative_scan.
_HNSW_ITERATIVE_SCAN_MIN_VERSION: Final = (0, 8)
_HNSW_CAPABILITY_SQL: Final = (
    "SELECT current_setting('hnsw.iterative_scan', true) AS mode, "
    "(SELECT extversion FROM pg_extension WHERE extname = 'vector') AS version"
)

_iterative_scan_available: bool | None = None


def _iterative_scan_mode(mode: str) -> str | None:
    """The SET-safe iterative-scan mode, or None when it is disabled or unrecognized."""
    return mode if mode != "off" and mode in HNSW_ITERATIVE_SCAN_MODES else None


def effective_hnsw_ef_search() -> int:
    """Effective hnsw.ef_search: admin ``memoryHnswEfSearch`` first, env fallback, clamped to
    pgvector's accepted [1, 1000]. An int, because it is interpolated into a ``SET LOCAL``."""
    return int_setting(
        "memoryHnswEfSearch", env_default=get_settings().memory_hnsw_ef_search, lo=1, hi=1000
    )


def effective_hnsw_iterative_scan() -> str:
    """Effective hnsw.iterative_scan mode: admin ``memoryHnswIterativeScan`` first, env fallback.

    Not whitelisted here — ``_iterative_scan_mode`` is the gate at the interpolation site."""
    return str_setting("memoryHnswIterativeScan", default=get_settings().memory_hnsw_iterative_scan)


def _pgvector_at_least(version: str | None, minimum: tuple[int, int]) -> bool:
    """Whether the pg_extension ``extversion`` string is >= *minimum* (major, minor)."""
    if not version:
        return False
    try:
        return tuple(int(part) for part in version.split(".")[:2]) >= minimum
    except ValueError:
        return False


async def _iterative_scan_supported(session: AsyncSession) -> bool:
    """Whether the live pgvector defines ``hnsw.iterative_scan``, probed once per process.

    Two signals in one error-free round trip, because either alone is blind. The
    2-arg ``current_setting`` returns NULL instead of raising for a parameter the
    server doesn't define (a bare ``SET`` of an undefined GUC would abort the whole
    transaction and take the dense query with it) — but pgvector registers its GUCs
    only once its shared library is loaded into that backend, which happens on the
    backend's first vector operation, i.e. AFTER this probe on a cold PgBouncer
    backend. The catalog's ``extversion`` needs no library load, so it settles that
    cold-start case; either signal alone would produce a permanent, process-wide
    false negative.
    """
    global _iterative_scan_available
    if _iterative_scan_available is None:
        row = (await session.execute(text(_HNSW_CAPABILITY_SQL))).first()
        _iterative_scan_available = row is not None and (
            row.mode is not None
            or _pgvector_at_least(row.version, _HNSW_ITERATIVE_SCAN_MIN_VERSION)
        )
    return _iterative_scan_available


def reset_hnsw_capability_for_testing() -> None:
    """Drop the cached iterative-scan probe result so the next query re-probes."""
    global _iterative_scan_available
    _iterative_scan_available = None


async def _apply_hnsw_scan_gucs(session: AsyncSession) -> None:
    """Tune the HNSW scan for the CURRENT transaction (PostgreSQL callers only).

    HNSW filters on ``"userId"`` AFTER the index scan, so at pgvector's default
    ``ef_search`` of 40 a per-user query returns far fewer rows than its LIMIT (see the
    ``memory_hnsw_*`` settings). Raising ``ef_search`` fills the pool of the user with the most
    rows but not the pool of a user with fewer rows. ``iterative_scan`` keeps scanning until
    the LIMIT is met.

    Both GUCs are issued with ``SET LOCAL`` inside the caller's own
    transaction, exactly like ``_MemoryPoolSession``'s ``statement_timeout`` — under
    PgBouncer transaction pooling the server backend is un-pinned between
    transactions, so a session-level or connect-time GUC is not the one the next
    query runs on. Postgres ``SET`` rejects bind parameters, hence the interpolation
    of a clamped int and a whitelisted literal mode.

    A SAVEPOINT contains the whole block: recall is fail-open, and a GUC that errored
    would otherwise abort the transaction and take the dense query down with it — so
    a failure here costs the tuning, never the results.
    """
    try:
        async with session.begin_nested():
            await session.execute(text(f"SET LOCAL hnsw.ef_search = {effective_hnsw_ef_search()}"))
            mode = _iterative_scan_mode(effective_hnsw_iterative_scan())
            if mode is not None and await _iterative_scan_supported(session):
                await session.execute(text(f"SET LOCAL hnsw.iterative_scan = {mode}"))
    except Exception as exc:  # noqa: BLE001 — a GUC failure must never fail the query
        logger.warn(f"[memory] HNSW scan GUCs not applied, dense query runs untuned: {exc}")


def _half_precision_scan_exprs(dim: int) -> tuple[str, str, str]:
    """(full-precision query vector, half-precision column, half-precision query vector).

    The index ``ix_session_memory_embedding_hnsw_half`` holds ``embedding::halfvec(dim)``.
    """
    # PostgreSQL types a shared bound parameter from its first use. The cast through text
    # gives each use its own type, so the full-precision re-rank does not get a half-rounded vector.
    return (
        f"CAST(CAST(:qvec AS text) AS vector({dim}))",
        f"(embedding::halfvec({dim}))",
        f"CAST(CAST(:qvec AS text) AS halfvec({dim}))",
    )


def _build_dense_search_sql(
    dim: int,
    tier_filter: list[str] | None,
    project: str | list[str] | None,
    *,
    user_id: str | list[str],
    role_filter: list[str] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> str:
    """Build the PostgreSQL dense_search SELECT text.

    *user_id* threads straight into _ownership_clause/_ownership_clause_params
    and may be a list (the project-sharing widened pool scope).

    ``embedding`` is a native fixed-width ``vector(dim)`` column (replacing an earlier
    dimension-less column). The ordered scan runs in a MATERIALIZED ``ann`` CTE over the
    half-precision expression ``embedding::halfvec(dim)``, which the expression HNSW index
    ``ix_session_memory_embedding_hnsw_half`` (migration ``0011_halfvec_parent_hnsw``)
    accelerates. It orders by the RAW ``<=>`` distance ascending rather than the derived
    ``1 - distance`` similarity descending: pgvector's ORDER BY ... LIMIT index
    acceleration only recognizes the raw-operator form. The outer query computes the
    similarity from the full-precision column and orders by it, so a returned row keeps
    its full-precision similarity.

    The ``embeddingModel`` predicate is a plain bound param (``:emb_model``) —
    it filters recall to vectors produced by the currently-reported embedder. The
    expression index is not partial, so the planner picks it regardless of
    literal-vs-bind, and there is no reason to inline the model and no
    SQL-injection surface from doing so.

    *role_filter* chains one more bound-param ``AND`` onto the same WHERE —
    a pure narrowing, appended AFTER the ``<=>``-ordered clause set so it cannot
    disturb the operator form the HNSW index acceleration recognizes. The recall age/class
    exclusion (``_age_exclusion_sql``) chains on the same way and is empty when both
    cutoffs are None.
    """
    qvec_cast, half_col, half_qvec = _half_precision_scan_exprs(dim)
    return (
        f"WITH ann AS MATERIALIZED (SELECT id, embedding "
        f"FROM session_memory WHERE {_ownership_clause(user_id)} AND embedding IS NOT NULL "
        f'AND "embeddingModel" = :emb_model'
        f"{_tier_sql(tier_filter)}{_project_sql(project)}{_role_sql(role_filter)}"
        f"{_age_exclusion_sql(subagent_working_before, digested_raw_before)}"
        f"{_and_not_hidden_sql()} "
        f"ORDER BY {half_col} <=> {half_qvec} ASC LIMIT :limit) "
        f"SELECT id, 1 - (embedding <=> {qvec_cast}) AS similarity FROM ann "
        f"ORDER BY embedding <=> {qvec_cast} ASC"
    )


async def insert_memories(
    session: AsyncSession, rows: list[dict[str, Any]], current_model: str | None = None
) -> list[int]:
    """Bulk-append enriched memory rows (caller commits); return their assigned ids.

    Model switch: a row arriving WITH an embedding but WITHOUT an
    ``embeddingModel`` is auto-stamped with *current_model* — the model that just
    produced the vector. The db layer does not read the model from
    Settings. The memory-layer caller passes the
    embedder's reported identity (``embedder_client.current_embedder_model()``).
    None (no embedder reported yet, or a caller that doesn't embed) leaves
    embedding-bearing rows unstamped — the re-embed sweep heals them later.
    Rows without an embedding stay NULL regardless (nothing to attribute).

    Every other *row* key — including the validity-interval columns
    ``tvalid``/``tvalidEnd`` — passes straight through to the ORM constructor
    unchanged; a caller that omits them leaves both NULL (see the read
    contract on SessionMemory in shared/models.py). No caller sets them yet."""
    objs = [
        SessionMemory(
            **{
                **row,
                "embeddingModel": (
                    (row.get("embeddingModel") or current_model)
                    if row.get("embedding") is not None
                    else None
                ),
            }
        )
        for row in rows
    ]
    session.add_all(objs)
    await session.flush()
    return [obj.id for obj in objs]


async def insert_concepts(session: AsyncSession, rows: list[dict[str, Any]]) -> None:
    """Bulk-append memory-concept link rows (caller commits)."""
    session.add_all([MemoryConcept(**row) for row in rows])


class _ByteLength(FunctionElement[int]):
    """The byte length of a text value. PostgreSQL ``octet_length`` reads the stored size without
    detoasting. SQLite lacks ``octet_length`` before 3.43, so it measures the BLOB cast."""

    type = Integer()
    inherit_cache = True


@compiles(_ByteLength)
def _compile_byte_length(element: _ByteLength, compiler: Any, **kw: Any) -> str:
    return f"octet_length({compiler.process(element.clauses, **kw)})"


@compiles(_ByteLength, "sqlite")
def _compile_byte_length_sqlite(element: _ByteLength, compiler: Any, **kw: Any) -> str:
    return f"length(CAST({compiler.process(element.clauses, **kw)} AS BLOB))"


def _content_floor(min_content_chars: int) -> ColumnElement[bool]:
    """``length(content) >= min_content_chars`` for a capture turn, without detoasting a long one.

    PostgreSQL ``length()`` detoasts the whole value, and ``octet_length()`` does not. UTF-8 takes
    at most 4 bytes for a character, so a value of ``4 * N`` bytes or more holds N characters or
    more. Only a shorter value needs ``length()``. One CASE keeps the row estimate of a plain
    filter, which an OR would not.
    """
    content = MemoryCaptureTurn.content
    long_by_bytes = _ByteLength(content) >= 4 * min_content_chars
    return case((long_by_bytes, min_content_chars), else_=func.length(content)) >= min_content_chars


async def get_unenriched_project_pairs(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_ids: Collection[str] | None = None,
    min_content_chars: int = 0,
) -> list[tuple[str, str]]:
    """Distinct (userId, project) pairs present in the unenriched backlog.

    Exists for a caller that must resolve a per-project policy this layer cannot express —
    the inject tri-state's nearest-explicit-ancestor cascade, whose owner is outside
    this repository layer and which this layer may never import. The caller resolves these
    keys and hands the effectively-off ones back to ``get_unenriched`` as *exclude_pairs*.
    NULL projects are dropped: a global row belongs to no project and is never disable-able.

    *user_ids* restricts the scan to those owners (None: every owner). The caller passes the
    owners that can resolve a project OFF at all, so the scan does not read the backlog of the
    others. *min_content_chars* applies the length floor of :func:`_unenriched_conditions`
    (0 = disabled). A turn under it can never enrich, so a pair that holds only such turns needs
    no exclusion, and reading those turns is what makes the scan slow on a session with many
    short turns. Both narrowings keep the scan complete for the pairs the selection can reach.
    The scan has no capture-time cutoff. The priority lane reads only recent turns
    (``captured_since``), so the scan covers a superset of the lane rows. That superset makes
    the exclusions complete.
    """
    if user_ids is not None and not user_ids:
        return []
    stmt = (
        select(MemoryCaptureTurn.userId, MemoryCaptureTurn.project)
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(SessionMemory.id.is_(None), ~_ARCHIVED_TURN, MemoryCaptureTurn.project.is_not(None))
        .distinct()
    )
    if user_ids is not None:
        stmt = stmt.where(MemoryCaptureTurn.userId.in_(user_ids))
    if min_content_chars > 0:
        stmt = stmt.where(_content_floor(min_content_chars))
    async with sm() as session:
        return [(row[0], cast(str, row[1])) for row in (await session.execute(stmt)).all()]


# A capture turn whose memory the retention sweep archived. The turn outlives the memory (the
# capture window is its own), and enrichment asks only "is there a live memory row for this turn".
# Without this clause the turn would enrich into a second live row, and the next sweep would
# archive and delete that row again, once per capture window.
_ARCHIVED_TURN = (
    select(SessionMemoryArchive.id)
    .where(SessionMemoryArchive.sessionContentId == MemoryCaptureTurn.id)
    .exists()
)


def _unenriched_conditions(
    exclude_pairs: Collection[tuple[str, str]] | None,
    min_content_chars: int = 0,
) -> list[ColumnElement[bool]]:
    """The enrichment-eligibility predicate shared by both selection legs.

    It is the anti-join on "has no ``SessionMemory`` row yet", which the caller's ``FROM`` must
    supply, plus every rule of :func:`_enrichable_turn_conditions`.
    """
    return [
        SessionMemory.id.is_(None),
        *_enrichable_turn_conditions(exclude_pairs, min_content_chars),
    ]


def _enrichable_turn_conditions(
    exclude_pairs: Collection[tuple[str, str]] | None,
    min_content_chars: int = 0,
) -> list[ColumnElement[bool]]:
    """The eligibility rules of a capture turn, without the "has no memory row yet" rule.

    A caller that only counts turns states that rule itself, as a ``NOT EXISTS`` over the turn id.

    Extracted so the priority lane cannot drift from the FIFO backlog on WHICH rows are
    enrichable: a lane that skipped either opt-out filter would enrich exactly the rows a
    user disabled memory for, and would do it on the fast path. The two legs differ only in
    ORDERING and in the live-session restriction — never in eligibility. Callers keep their
    own FROM/join, so the emitted SQL of ``get_unenriched`` is unchanged by the extraction.

    *min_content_chars* (0 = disabled) drops turns too short to ever become
    a usable memory. It is a PARAMETER rather than a constant read here because the floor is
    memory-domain policy and this repository layer may import only ``shared`` — same
    arrangement as *exclude_pairs*, which the caller likewise resolves and hands down.
    Filtering in the QUERY is load-bearing, not a style choice: eligibility is an anti-join
    on "has no SessionMemory row yet", so a worker-side skip would leave every short row unenriched
    forever, re-selected on every tick and permanently occupying the batch limit — the same
    starvation the per-project opt-out is query-level to avoid.
    """
    disabled_project = (
        select(MemoryPrincipalProject.userId)
        .where(
            MemoryPrincipalProject.userId == MemoryCaptureTurn.userId,
            MemoryPrincipalProject.project == MemoryCaptureTurn.project,
            MemoryPrincipalProject.injectDisabled.is_(True),
        )
        .exists()
    )
    conditions: list[ColumnElement[bool]] = [~_ARCHIVED_TURN, ~disabled_project]
    if min_content_chars > 0:
        conditions.append(_content_floor(min_content_chars))
    if exclude_pairs:
        conditions.append(
            or_(
                MemoryCaptureTurn.project.is_(None),
                ~or_(
                    *(
                        and_(MemoryCaptureTurn.userId == user, MemoryCaptureTurn.project == project)
                        for user, project in exclude_pairs
                    )
                ),
            )
        )
    return conditions


async def get_unenriched(
    sm: async_sessionmaker[AsyncSession],
    *,
    limit: int = 100,
    exclude_pairs: Collection[tuple[str, str]] | None = None,
    min_content_chars: int = 0,
) -> list[dict[str, Any]]:
    """Oldest-first page of MemoryCaptureTurn rows with no matching SessionMemory yet,
    excluding rows whose (userId, project) the user has disabled memory for
    and rows shorter than *min_content_chars* (0 = disabled).

    Anti-join via LEFT OUTER JOIN ... WHERE NULL for the enrichment cursor, plus two
    per-project opt-out filters (see :func:`_unenriched_conditions`) — all portable across
    sqlite/postgresql. Excluding at the query level (not a per-row skip in the worker) keeps
    disabled rows from permanently occupying the batch limit and starving newer rows.

    This is the enrichment worker's BACKLOG leg, and its plan is load-bearing: a plain
    ordered anti-join whose ``LIMIT`` short-circuits on ``ts``. The priority lane
    is a SEPARATE query (:func:`get_unenriched_for_sessions`) unioned in Python for
    exactly that reason — folding liveness in as a computed-boolean ``ORDER BY`` term would
    give the sort an unindexable leading key, materialise the whole candidate set, and run
    the memory pool's statement_timeout out on a path whose failure handler returns 0.

    Returns id, ts, userId, sessionId, role, content, project, originClass, sessionKind, agentId —
    everything the enrichment pipeline needs to embed + concept-tag, plus the capture-time
    provenance pair and the agent id it copies onto the memory row.
    """
    stmt = (
        select(MemoryCaptureTurn)
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(*_unenriched_conditions(exclude_pairs, min_content_chars))
        .order_by(MemoryCaptureTurn.ts.asc(), MemoryCaptureTurn.id.asc())
        .limit(limit)
    )
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    return [
        {
            "id": r.id,
            "ts": r.ts,
            "userId": r.userId,
            "sessionId": r.sessionId,
            "role": r.role,
            "content": r.content,
            "project": r.project,
            "originClass": r.originClass,
            "sessionKind": r.sessionKind,
            "agentId": r.agentId,
        }
        for r in rows
    ]


async def get_unenriched_for_sessions(
    sm: async_sessionmaker[AsyncSession],
    *,
    session_ids: Sequence[str],
    limit: int,
    exclude_pairs: Collection[tuple[str, str]] | None = None,
    min_content_chars: int = 0,
    captured_since: str | None = None,
) -> list[dict[str, Any]]:
    """The enrichment worker's PRIORITY lane: up to *limit* unenriched rows
    belonging to the currently-live *session_ids*, interleaved round-robin across them.

    Same eligibility predicate as :func:`get_unenriched` (shared, see
    :func:`_unenriched_conditions`) plus ``sessionId IN :session_ids``, which is what makes
    this cheap — the restriction is served by ``ix_memory_capture_turn_sessionId`` over a
    handful of ids, instead of ranking the whole unenriched backlog.

    FAIRNESS is expressed entirely in the RANKING key, never as a skip predicate — the
    lesson carried over from consolidation_jobs._CANDIDATE_CTE (whose shape this
    mirrors: ``ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...)``, then ``ORDER BY rn``,
    then ``LIMIT``, with no ``rn <=`` filter). Round 1 takes every live session's oldest
    pending row before any session's second row, so one hot session cannot monopolise the
    lane, and a session with less work simply leaves its slots to the others rather than
    holding a reserved share. There is deliberately NO cross-tick "served last tick" state:
    that is the WHERE-clause skip that lesson removed, and here it would be worse still —
    enrichment consumes its rows permanently, so a skipped session's rows would sit out a
    tick for nothing.

    *captured_since* (an ISO ``ts`` string, None = unbounded) adds ``ts >= captured_since``.
    A live session keeps old turns that never enrich, and without the bound each tick would
    read them again. They stay reachable through the backlog leg. The cascade pair scan needs
    no matching bound, because it reads the whole backlog of every user with an OFF key.

    Returns the same ten fields as :func:`get_unenriched`, so the two legs union directly.
    """
    if not session_ids or limit <= 0:
        return []
    session_conditions: list[ColumnElement[bool]] = [MemoryCaptureTurn.sessionId.in_(session_ids)]
    if captured_since is not None:
        session_conditions.append(MemoryCaptureTurn.ts >= captured_since)
    ranked = (
        select(
            MemoryCaptureTurn.id,
            MemoryCaptureTurn.ts,
            MemoryCaptureTurn.userId,
            MemoryCaptureTurn.sessionId,
            MemoryCaptureTurn.role,
            MemoryCaptureTurn.content,
            MemoryCaptureTurn.project,
            MemoryCaptureTurn.originClass,
            MemoryCaptureTurn.sessionKind,
            MemoryCaptureTurn.agentId,
            func.row_number()
            .over(
                partition_by=MemoryCaptureTurn.sessionId,
                order_by=(MemoryCaptureTurn.ts.asc(), MemoryCaptureTurn.id.asc()),
            )
            .label("rn"),
        )
        .outerjoin(SessionMemory, SessionMemory.sessionContentId == MemoryCaptureTurn.id)
        .where(*session_conditions, *_unenriched_conditions(exclude_pairs, min_content_chars))
        .subquery()
    )
    stmt = (
        select(*(column for column in ranked.c if column.key != "rn"))
        .order_by(ranked.c.rn.asc(), ranked.c.ts.asc(), ranked.c.id.asc())
        .limit(limit)
    )
    async with sm() as session:
        return [dict(row) for row in (await session.execute(stmt)).mappings()]


_TERM_COUNTS_PER_STATEMENT: Final = 500


_HIDDEN_MARKER_SQL: Final = (
    "{a}\"isLatest\" IS FALSE AND {a}\"originClass\" = 'agent' AND {a}\"sessionKind\" = 'subagent' "
    "AND {a}\"supersededBy\" IS NULL AND {a}tier IN ('semantic', 'procedural')"
)


def _not_hidden_sql(alias: str = "") -> str:
    """Raw-SQL twin of `not_subagent_hidden`, for any owner list and for both dialects.

    It repeats the terms of `subagent_hidden_clause` and a test pins the two together. The
    ``coalesce`` keeps a closed row whose marker columns are NULL, as `not_subagent_hidden` does.
    ``IS FALSE`` and ``FALSE`` are valid in PostgreSQL and in the SQLite of the test engine.
    """
    return f"NOT coalesce({_HIDDEN_MARKER_SQL.format(a=alias)}, FALSE)"


def _and_not_hidden_sql(alias: str = "") -> str:
    """`` AND NOT (...)`` fragment of the recall legs, which scan rows before the isLatest gate."""
    return f" AND {_not_hidden_sql(alias)}"


async def _term_stats(
    session: AsyncSession, fts_query: FtsQuery, user_id: str | list[str]
) -> TermStats:
    """The stats of each term of *fts_query*, counted over the rows of the owners in *user_id*.

    The counts leave out the hidden rows of the subagent turn-facts stage. A hidden row would
    otherwise change the weight of a term and so change which live rows a search keeps. Only the
    SQLite full-text path has term statistics. PostgreSQL ranks with ``ts_rank_cd``, which has none.

    A file with no row of another owner counts through the full-text index alone. Otherwise each
    count joins the table with the ownership clause of the search, so a user never learns the
    term counts of another user through the hits. Each statement holds 500 counts at most,
    because SQLite caps the columns of a result at 2000.
    """
    owned = _ownership_clause(user_id)
    params: dict[str, Any] = _ownership_clause_params(user_id)
    rows, everyone = (
        await session.execute(
            text(
                "SELECT (SELECT count(*) FROM session_memory "
                f"WHERE {owned} AND {_not_hidden_sql()}), "
                "(SELECT count(*) FROM session_memory)"
            ),
            params,
        )
    ).one()
    if rows == everyone:
        count = "(SELECT count(*) FROM session_memory_fts WHERE session_memory_fts MATCH :t{i})"
    else:
        count = (
            "(SELECT count(*) FROM session_memory_fts JOIN session_memory sm "
            "ON sm.id = session_memory_fts.rowid "
            f"WHERE session_memory_fts MATCH :t{{i}} AND {_ownership_clause(user_id, alias='sm.')} "
            f"AND {_not_hidden_sql('sm.')})"
        )
    document_counts: list[int] = []
    for batch in batched(fts_query.phrases, _TERM_COUNTS_PER_STATEMENT):
        statement = "SELECT " + ", ".join(count.format(i=i) for i in range(len(batch)))
        batch_params = params | {f"t{i}": phrase for i, phrase in enumerate(batch)}
        document_counts.extend((await session.execute(text(statement), batch_params)).one())
    return term_stats(rows, document_counts)


def _keep_hits(
    fts_query: FtsQuery, stats: TermStats, hits: Sequence[Any]
) -> list[tuple[int, float]]:
    return [(row.id, float(row.rank)) for row in hits if fts_query.keeps(row.content, stats)]


_RECALL_SIDE_LEG_TIMEOUT_MS: Final = 1500
_LEG_TIMEOUT_LOG_WINDOW_SECONDS: Final = 300
_last_leg_timeout_log_bucket: dict[str, int] = {}


def is_statement_timeout(exc: Exception) -> bool:
    """True when ``SET LOCAL statement_timeout`` cancelled the statement of a recall leg.

    asyncpg has no mapping for ``QueryCanceledError`` in its error table, so the cancel surfaces
    as a bare ``sqlalchemy.exc.DBAPIError`` whose ``.orig.__cause__`` is the asyncpg error. The
    check is narrow on purpose: a broad ``DBAPIError`` match would hide a real query bug behind
    an empty leg.
    """
    return isinstance(exc, sqlalchemy.exc.DBAPIError) and isinstance(
        getattr(getattr(exc, "orig", None), "__cause__", None),
        asyncpg.exceptions.QueryCanceledError,
    )


def _warn_leg_timeout_once(leg: str) -> None:
    """Log at most one INFO line for each *leg* in each ``_LEG_TIMEOUT_LOG_WINDOW_SECONDS``."""
    bucket = int(time.time() // _LEG_TIMEOUT_LOG_WINDOW_SECONDS)
    if _last_leg_timeout_log_bucket.get(leg) == bucket:
        return
    _last_leg_timeout_log_bucket[leg] = bucket
    logger.info(f"[memory] {leg} leg statement_timeout exceeded, returning empty for this window")


async def _apply_side_leg_statement_timeout(session: AsyncSession) -> None:
    """Lower ``statement_timeout`` to ``_RECALL_SIDE_LEG_TIMEOUT_MS`` for the CURRENT transaction.

    PostgreSQL callers only. The memory pool arms every transaction at
    ``memory_db_statement_timeout_ms``, a value sized for the dense leg, which also waits on the
    embedder. Recall fuses the legs it has, so a lexical or concept leg that returns no rows
    costs one stream of the fusion and never the recall. The cap keeps a slow side leg from
    holding up the dense leg.

    The statement is ``SET LOCAL`` inside a SAVEPOINT, like ``_apply_hnsw_scan_gucs``: under
    PgBouncer transaction pooling a session-level value would not reach the next statement, and
    PostgreSQL keeps a ``SET LOCAL`` made inside a savepoint after RELEASE. A failed ``SET``
    rolls back with its savepoint, and the leg runs at the pool default.
    """
    if session.get_bind().dialect.name != "postgresql":
        return
    try:
        async with session.begin_nested():
            await session.execute(
                text(f"SET LOCAL statement_timeout = {_RECALL_SIDE_LEG_TIMEOUT_MS}")
            )
    except Exception as exc:  # noqa: BLE001 — a GUC failure must never fail the leg
        logger.warn(
            f"[memory] side-leg statement_timeout not applied, leg runs at the pool default: {exc}"
        )


async def lexical_search(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    query: str,
    limit: int = 20,
    tiers: Sequence[str] | None = None,
    project: str | list[str] | None = None,
    roles: Sequence[str] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> list[tuple[int, float]]:
    """Best-first (id, score) pairs ranked by lexical relevance, scoped to *user_id*
    (no cross-user rows; project sharing — a list scopes
    to any of several owners), optionally filtered to *tiers*
    (None = all), to *project* (+ the NULL-project rows `_project_orm` admits as global;
    None = no filter, [] = NULL-project rows only), and to *roles* (row class;
    None = every class). The two age/class cutoffs drop aged rows before the limit
    (``_age_exclusion_sql``); None leaves the statement unchanged.

    PostgreSQL: `websearch_to_tsquery` match against the generated `content_tsv`
    column, ranked by `ts_rank_cd` (higher is better). SQLite: FTS5 `MATCH` ranked by
    `bm25()` (SQLite convention: more negative is better) when FTS5_AVAILABLE, else a
    defensive LIKE scan scored by matched-word count (higher is better). The PostgreSQL
    statement runs under `_RECALL_SIDE_LEG_TIMEOUT_MS`. A cancel there returns `[]` and logs once
    for each window, so a slow lexical query lowers recall and never fails it. The FTS5 query
    drops English stop words and keeps a hit only when it holds a rare term or the terms that it
    holds carry enough of the weight of all query terms. The term counts cover the rows of
    *user_id* only (``shared/fts_terms.py``). The statement cuts its hits at *limit* first,
    so the keep rule can leave fewer than *limit* hits. The float
    score's scale/sign is dialect-specific — only the returned ORDER (best-first) is
    a cross-dialect contract; do not compare raw scores across dialects.
    """
    words = [w for w in query.lower().split() if w]
    if not words:
        return []
    tier_filter = _tier_list(tiers)
    role_filter = _role_list(roles)

    async with sm() as session:
        dialect = session.get_bind().dialect.name

        if dialect == "postgresql":
            stmt = text(
                "SELECT id, ts_rank_cd(content_tsv, websearch_to_tsquery('english', :q)) AS rank "
                f"FROM session_memory WHERE {_ownership_clause(user_id)} "
                "AND content_tsv @@ websearch_to_tsquery('english', :q)"
                f"{_tier_sql(tier_filter)}{_project_sql(project)}{_role_sql(role_filter)}"
                f"{_age_exclusion_sql(subagent_working_before, digested_raw_before)}"
                f"{_and_not_hidden_sql()} "
                "ORDER BY rank DESC LIMIT :limit"
            )
            params: dict[str, Any] = {"q": query, "limit": limit}
            params.update(_ownership_clause_params(user_id))
            params.update(_project_sql_params(project))
            params.update(_role_sql_params(role_filter))
            params.update(_age_exclusion_sql_params(subagent_working_before, digested_raw_before))
            await _apply_side_leg_statement_timeout(session)
            try:
                result = await session.execute(stmt, params)
                return [(row.id, float(row.rank)) for row in result]
            except Exception as exc:  # noqa: BLE001 — reraised unless the leg timed out
                if not is_statement_timeout(exc):
                    raise
                _warn_leg_timeout_once("lexical")
                return []

        if FTS5_AVAILABLE:
            # Each word is quoted as an FTS5 string literal (embedded `"` doubled) so a
            # token with FTS5 operator syntax (" * ( : etc.) is a literal term, not query
            # syntax. An unquoted MATCH string can raise sqlite3.OperationalError.
            if (fts_query := build_fts_query(query)) is None:
                return []
            stmt = text(
                "SELECT sm.id AS id, sm.content AS content, bm25(session_memory_fts) AS rank "
                "FROM session_memory_fts "
                "JOIN session_memory sm ON sm.id = session_memory_fts.rowid "
                "WHERE session_memory_fts MATCH :q AND "
                f"{_ownership_clause(user_id, alias='sm.')} AND {_not_hidden_sql('sm.')}"
                f"{_tier_sql(tier_filter, column='sm.tier')}{_project_sql(project, alias='sm.')}"
                f"{_role_sql(role_filter, alias='sm.')}"
                f"{_age_exclusion_sql(subagent_working_before, digested_raw_before, alias='sm.')} "
                "ORDER BY rank ASC LIMIT :limit"
            )
            fts_params: dict[str, Any] = {"q": fts_query.match, "limit": limit}
            fts_params.update(_ownership_clause_params(user_id))
            fts_params.update(_project_sql_params(project))
            fts_params.update(_role_sql_params(role_filter))
            fts_params.update(
                _age_exclusion_sql_params(subagent_working_before, digested_raw_before)
            )
            if not (hits := (await session.execute(stmt, fts_params)).all()):
                return []
            stats = await _term_stats(session, fts_query, user_id)
            return await asyncio.to_thread(_keep_hits, fts_query, stats, hits)

        # Defensive LIKE fallback (no FTS5): prefilter rows containing any query word,
        # then score in Python by matched-word count (higher is better).
        like_conditions = [func.lower(SessionMemory.content).contains(w) for w in words]
        like_stmt = select(SessionMemory.id, SessionMemory.content, SessionMemory.ts).where(
            _ownership_orm(user_id), or_(*like_conditions), _not_hidden_marker_orm()
        )
        if tier_filter is not None:
            like_stmt = like_stmt.where(SessionMemory.tier.in_(tier_filter))
        if (proj_clause := _project_orm(project)) is not None:
            like_stmt = like_stmt.where(proj_clause)
        if role_filter is not None:
            like_stmt = like_stmt.where(SessionMemory.role.in_(role_filter))
        if (
            like_age := _age_exclusion_orm(subagent_working_before, digested_raw_before)
        ) is not None:
            like_stmt = like_stmt.where(like_age)
        rows = (await session.execute(like_stmt)).all()

    scored = [(row.id, float(sum(w in row.content.lower() for w in words)), row.ts) for row in rows]
    scored.sort(key=lambda t: (t[1], t[2]), reverse=True)
    return [(mid, score) for mid, score, _ts in scored[:limit]]


async def dense_search(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    query_vector: list[float],
    embedding_model: str,
    limit: int = 20,
    tiers: Sequence[str] | None = None,
    project: str | list[str] | None = None,
    roles: Sequence[str] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> list[tuple[int, float]]:
    """Best-first (id, cosine_similarity) pairs, scoped to *user_id*
    (project sharing — a list scopes to any of several owners),
    optionally filtered to *tiers* and to *roles* (row class) — higher is better
    on BOTH dialects (a deliberate uniform convention; PostgreSQL's raw `<=>` operator
    returns cosine DISTANCE, so this converts it to similarity via `1 - distance`).

    *embedding_model* (model switch): only rows whose stored vector
    was produced by this embedder are compared — vectors from another model live
    in a different geometry (and possibly a different width, which would make
    the PG `<=>` operator error outright on the dimension-less column). Rows
    with a NULL/mismatched model are invisible to dense search until the
    background re-embed sweep restamps them; the lexical/concept streams
    still cover them meanwhile.

    PostgreSQL: pgvector `<=>` cosine-distance operator. The ordered scan uses the
    half-precision expression HNSW index `ix_session_memory_embedding_hnsw_half`
    (migration `0011_halfvec_parent_hnsw`), and the similarity comes from the full-precision
    column — see `_build_dense_search_sql`. SQLite: exact brute-force cosine, scored in batches
    off the event loop (``shared/vector_scan.py``).
    """
    tier_filter = _tier_list(tiers)
    role_filter = _role_list(roles)
    async with sm() as session:
        dialect = session.get_bind().dialect.name

        if dialect == "postgresql":
            await _apply_hnsw_scan_gucs(session)
            stmt = text(
                _build_dense_search_sql(
                    VECTOR_DIM,
                    tier_filter,
                    project,
                    user_id=user_id,
                    role_filter=role_filter,
                    subagent_working_before=subagent_working_before,
                    digested_raw_before=digested_raw_before,
                )
            )
            dense_params: dict[str, Any] = {
                "qvec": _pgvector_literal(query_vector),
                "emb_model": embedding_model,
                "limit": limit,
            }
            dense_params.update(_ownership_clause_params(user_id))
            dense_params.update(_project_sql_params(project))
            dense_params.update(_role_sql_params(role_filter))
            dense_params.update(
                _age_exclusion_sql_params(subagent_working_before, digested_raw_before)
            )
            result = await session.execute(stmt, dense_params)
            return [(row.id, float(row.similarity)) for row in result]

        dense_stmt = select(SessionMemory.id, _stored_vector(SessionMemory.embedding)).where(
            _ownership_orm(user_id),
            SessionMemory.embedding.is_not(None),
            SessionMemory.embeddingModel == embedding_model,
            _not_hidden_marker_orm(),
        )
        if tier_filter is not None:
            dense_stmt = dense_stmt.where(SessionMemory.tier.in_(tier_filter))
        if (dense_proj := _project_orm(project)) is not None:
            dense_stmt = dense_stmt.where(dense_proj)
        if role_filter is not None:
            dense_stmt = dense_stmt.where(SessionMemory.role.in_(role_filter))
        if (
            dense_age := _age_exclusion_orm(subagent_working_before, digested_raw_before)
        ) is not None:
            dense_stmt = dense_stmt.where(dense_age)
        hits = await scan_top_k(await session.stream(dense_stmt), query_vector, limit)
    return [(memory_id, similarity) for memory_id, similarity, _ in hits]


def _build_dense_search_chunks_sql(
    dim: int, project: str | list[str] | None, *, user_id: str | list[str]
) -> str:
    """Build the PostgreSQL dense_search_chunks SELECT text (per-turn embedding
    chunking, recall leg).

    *user_id* threads straight into _ownership_clause/_ownership_clause_params
    and may be a list (the project-sharing widened pool scope).

    Same fixed-width-vector cast convention as _build_dense_search_sql
    — only the query vector is cast, so the plain HNSW/cosine index on
    session_memory_chunk.embedding accelerates the inner ``ORDER BY ... LIMIT
    :fanout`` unconditionally. The middle ``DISTINCT ON (memory_id)`` collapses
    every matching chunk back to its parent ``memoryId`` taking the best
    (lowest) distance row — anti-dilution: a memory with several matching
    chunks must surface as exactly one candidate here, never one row per chunk
    flooding RRF fusion — and, for rerank chunk awareness, carries that
    winning chunk's own ``chunk_text`` out with it, so the caller can score
    chunk-surfaced candidates on their matching passage instead of their
    (possibly truncated) parent. No tier FILTER — session_memory_chunk carries
    no tier column; SessionMemory's own tier is re-applied once parent+chunk
    hits are fused back through fetch_memories. The project predicate
    (_chunk_project_sql) does reach the parent row's tier, for the one thing the
    chunk table cannot answer on its own: whether a NULL-project chunk belongs to a
    durable-knowledge memory (global) or an unattributed turn.
    """
    qvec_cast = f"CAST(:qvec AS vector({dim}))"
    return (
        "SELECT memory_id, best, chunk_text FROM ("
        "SELECT DISTINCT ON (memory_id) memory_id, dist AS best, chunk_text FROM ("
        f'SELECT "memoryId" AS memory_id, embedding <=> {qvec_cast} AS dist, '
        f"text AS chunk_text "
        f"FROM session_memory_chunk WHERE {_ownership_clause(user_id)} AND embedding IS NOT NULL "
        f'AND "embeddingModel" = :emb_model'
        f"{_chunk_project_sql(project)} "
        f"ORDER BY embedding <=> {qvec_cast} ASC LIMIT :fanout"
        ") inner_scan ORDER BY memory_id, dist ASC"
        ") t ORDER BY best ASC LIMIT :limit"
    )


async def dense_search_chunks(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    query_vector: list[float],
    embedding_model: str,
    limit: int = 20,
    fanout: int = 200,
    project: str | list[str] | None = None,
) -> list[tuple[int, float, str]]:
    """Best-first (memoryId, cosine_similarity, chunk_text) triples from
    session_memory_chunk (per-turn embedding chunking, recall leg),
    scoped to *user_id* (project sharing — a list scopes
    to any of several owners) — same higher-is-better similarity convention
    as dense_search. *chunk_text* is the winning chunk's own text
    (rerank chunk awareness) — recall.py's _merge_dense_hits carries it
    forward as a transient scoring override for memory/retrieval/rerank.py, never as
    returned memory content.

    No *tiers* param: SessionMemoryChunk carries no tier column by design (see
    the model) — the parent SessionMemory's tier filter is the single final
    gate applied to ALL fused candidates via fetch_memories, same as the
    existing untiered _graph_leg.

    Anti-dilution / dedup-to-parent: multiple chunks belonging to the SAME
    memory collapse to ONE (memoryId, similarity, chunk_text) triple here,
    taking the best chunk. The caller's merge (recall.py's _dense_leg) then
    dedups AGAIN across this leg's hits and dense_search's own parent-row hits,
    taking the max of the two — so one memory can never occupy two candidate
    slots regardless of how many chunks or which leg(s) matched it.

    *fanout* bounds the pre-dedup candidate pool on PostgreSQL (LIMIT inside the
    inner query, before the DISTINCT ON) — wider than *limit* because many
    chunks can belong to few memories, so a naive limit=candidates fanout could
    starve the dedup of enough distinct memories. SQLite scores every matching
    chunk exactly in Python, so fanout has no effect there.

    Same embedding_model / dialect-branching contract as dense_search:
    PostgreSQL pgvector `<=>` (ANN-accelerated), SQLite brute-force cosine. The PostgreSQL
    branch sets the same HNSW scan GUCs as dense_search (`_apply_hnsw_scan_gucs`), so the
    index scan can run on past ``hnsw.ef_search`` and fill *fanout* when the owner and project
    predicates drop most of the nearest chunks.
    """
    async with sm() as session:
        dialect = session.get_bind().dialect.name

        if dialect == "postgresql":
            await _apply_hnsw_scan_gucs(session)
            stmt = text(_build_dense_search_chunks_sql(VECTOR_DIM, project, user_id=user_id))
            chunk_params: dict[str, Any] = {
                "qvec": _pgvector_literal(query_vector),
                "emb_model": embedding_model,
                "fanout": fanout,
                "limit": limit,
            }
            chunk_params.update(_ownership_clause_params(user_id))
            chunk_params.update(_project_sql_params(project))
            result = await session.execute(stmt, chunk_params)
            return [(row.memory_id, 1 - float(row.best), row.chunk_text) for row in result]

        # Inline ownership check (mirrors _ownership_orm) rather than the named
        # helper: _ownership_orm is bound to SessionMemory, not SessionMemoryChunk.
        chunk_owner = (
            SessionMemoryChunk.userId == user_id
            if isinstance(user_id, str)
            else SessionMemoryChunk.userId.in_(user_id)
        )
        chunk_stmt = select(
            SessionMemoryChunk.memoryId,
            _stored_vector(SessionMemoryChunk.embedding),
            SessionMemoryChunk.text,
        ).where(
            chunk_owner,
            SessionMemoryChunk.embedding.is_not(None),
            SessionMemoryChunk.embeddingModel == embedding_model,
        )
        if project is not None:
            chunk_stmt = chunk_stmt.where(_chunk_project_orm(project))
        hits = await scan_top_k(await session.stream(chunk_stmt), query_vector, limit, unique=True)
    return [(memory_id, similarity, chunk_text) for memory_id, similarity, (chunk_text,) in hits]


async def fetch_embedding_stale(
    sm: async_sessionmaker[AsyncSession],
    *,
    embedding_model: str,
    limit: int = 64,
    now: str | None = None,
    oldest_first: bool = False,
) -> list[dict[str, Any]]:
    """Newest-first page of rows whose vector was NOT produced by
    *embedding_model* (different model or NULL — including embed-failure rows),
    for the background re-embed sweep (model switch). Newest first
    because recent rows are the likeliest recall candidates, so dense coverage
    is restored where it matters most. ``is_distinct_from`` is the NULL-safe
    inequality on both dialects.

    *oldest_first* inverts that one ``ORDER BY`` to ``id ASC`` for
    backlog-drain mode. Newest-first is a LIFO — while fresh eligible rows keep
    arriving at the head (an embedder outage inserts NULL-embedding rows), an
    older tail never reaches the front of the page and so never drains. FIFO
    trades recall freshness for a converging backlog. Nothing else about the
    query changes: same predicate, same *limit*, so the embed request the caller
    builds from this page never grows.

    Excludes rows currently in embed-failure backoff — a row is
    eligible only when ``embedNextAttemptAt`` is NULL (never failed, or healed
    by ``update_embedding``) or has already passed. *now* (ISO string, default
    ``clock.now_iso()``) is a keyword-only override so tests can pin time.

    A bare ``embedding IS NULL`` row is always eligible regardless
    of what ``embeddingModel`` says — defensive against any row that reaches a
    NULL-embedding/non-NULL-model state (the write-side contract is
    ``insert_memories`` never sets ``embeddingModel`` without an ``embedding``,
    but this predicate does not rely on every writer upholding it: without this
    OR, such a row would permanently equal the current model and never resurface
    for re-embedding).
    """
    if now is None:
        now = clock.now_iso()
    stmt = (
        select(SessionMemory.id, SessionMemory.content)
        .where(
            func.length(SessionMemory.content) > 0,
            or_(
                SessionMemory.embeddingModel.is_distinct_from(embedding_model),
                SessionMemory.embedding.is_(None),
            ),
            or_(
                SessionMemory.embedNextAttemptAt.is_(None),
                SessionMemory.embedNextAttemptAt <= now,
            ),
        )
        .order_by(SessionMemory.id.asc() if oldest_first else SessionMemory.id.desc())
        .limit(limit)
    )
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return [{"id": row.id, "content": row.content} for row in rows]


async def update_embedding(
    session: AsyncSession,
    *,
    memory_id: int,
    content: str,
    embedding: list[float],
    embedding_model: str,
) -> None:
    """Replace one row's vector + model stamp (re-embed sweep; caller commits).

    The write matches *content*, the text that was embedded. An erase can free the id while the
    embedder runs, and SQLite gives it to a new row, which keeps its own vector.

    A successful embed is the self-healing reset — clears any prior
    embed-failure quarantine state (embedAttempts/embedNextAttemptAt/embedLastError)
    so a row that recovers (e.g. after an embedder fix) becomes eligible again
    on the same terms as a row that never failed.
    """
    await session.execute(
        update(SessionMemory)
        .where(SessionMemory.id == memory_id, SessionMemory.content == content)
        .values(
            embedding=embedding,
            embeddingModel=embedding_model,
            embedAttempts=0,
            embedNextAttemptAt=None,
            embedLastError=None,
        )
    )


async def mark_embed_failure(
    session: AsyncSession,
    *,
    memory_id: int,
    content: str,
    error_type: str,
    backoff_base: float,
    backoff_max: float,
) -> int:
    """Record an embed-sweep failure on one row (caller commits): attempts++,
    then schedule a retry with ``embedNextAttemptAt = now + min(backoff_base *
    2**attempts, backoff_max)`` (exponential backoff, mirroring
    ``consolidation_jobs.fail``). ``embedLastError`` stores *error_type* — the
    exception TYPE name only, never a raw message (no content/credential
    surface). Deliberately no dead-letter: the cap keeps a permanently-bad row
    retrying only ~once at the ceiling instead of dead-ending it, so it
    self-heals automatically if the embedder is later fixed. Returns the new
    attempts count.
    """
    current = await session.scalar(
        select(SessionMemory.embedAttempts).where(SessionMemory.id == memory_id)
    )
    attempts = (current or 0) + 1
    await session.execute(
        update(SessionMemory)
        .where(SessionMemory.id == memory_id, SessionMemory.content == content)
        .values(
            embedAttempts=attempts,
            embedNextAttemptAt=clock.iso_after_seconds(
                min(backoff_base * (2**attempts), backoff_max)
            ),
            embedLastError=error_type,
        )
    )
    return attempts


async def fetch_chunk_stale(
    sm: async_sessionmaker[AsyncSession],
    *,
    embedding_model: str,
    min_content_chars: int,
    limit: int = 64,
) -> list[dict[str, Any]]:
    """Oldest-first page of LONG memories whose parent embedding is current
    (``embeddingModel == embedding_model``, ``embedding`` NOT NULL) but that
    lack any *embedding_model* chunk rows yet — the per-turn embedding chunking
    backfill candidate set for the reembed sweep's additive chunk
    pass.

    A hidden row of the subagent turn-facts stage never gets chunks. The chunk leg of recall has
    no marker column to test, so a row without chunks is how that leg stays free of hidden rows.

    Oldest-first unconditionally (drain-ordering convention): unlike
    ``fetch_embedding_stale`` this has no newest-first mode — chunk backfill is
    a one-shot convergent sweep over the existing corpus, not an ongoing
    recall-freshness tradeoff, so there is no reason to prefer recency.
    """
    has_current_chunk = (
        select(SessionMemoryChunk.id)
        .where(
            SessionMemoryChunk.memoryId == SessionMemory.id,
            SessionMemoryChunk.embeddingModel == embedding_model,
        )
        .exists()
    )
    stmt = (
        select(SessionMemory.id, SessionMemory.content, SessionMemory.userId, SessionMemory.project)
        .where(
            func.length(SessionMemory.content) > min_content_chars,
            SessionMemory.embeddingModel == embedding_model,
            SessionMemory.embedding.is_not(None),
            ~has_current_chunk,
            _not_hidden_marker_orm(),
        )
        .order_by(SessionMemory.id.asc())
        .limit(limit)
    )
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return [
        {"id": row.id, "content": row.content, "userId": row.userId, "project": row.project}
        for row in rows
    ]


async def replace_chunks(
    session: AsyncSession,
    *,
    memory_id: int,
    chunks: list[tuple[int, str, list[float]]],
    embedding_model: str,
    user_id: str,
    project: str | None,
) -> None:
    """Replace *memory_id*'s session_memory_chunk rows with *chunks* (caller
    commits). Delete-then-insert — chunks are cheap to regenerate wholesale, so
    there is no incremental-diff path. *chunks* is (chunkIndex, text, embedding)
    tuples; denormalized userId/project/embeddingModel are stamped from the
    caller (this repository never imports the embedder, vectors are
    plain params).
    """
    await session.execute(
        delete(SessionMemoryChunk).where(SessionMemoryChunk.memoryId == memory_id)
    )
    if not chunks:
        return
    session.add_all(
        [
            SessionMemoryChunk(
                memoryId=memory_id,
                chunkIndex=chunk_index,
                text=chunk_text,
                embedding=embedding,
                embeddingModel=embedding_model,
                userId=user_id,
                project=project,
            )
            for chunk_index, chunk_text, embedding in chunks
        ]
    )


_CONCEPT_HUB_MAX_POSTINGS: Final = 500
_CONCEPT_HUB_RARE_FALLBACK_K: Final = 3


async def concept_search(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    seed_memory_ids: list[int],
    limit: int = 20,
    tiers: Sequence[str] | None = None,
    project: str | list[str] | None = None,
    roles: Sequence[str] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> list[tuple[int, float]]:
    """Best-first (memoryId, shared_concept_count) pairs for concept-graph expansion.

    Finds the concepts attached to *seed_memory_ids*, then ranks every OTHER memory
    row by how many of those concepts it shares. Expansion covers only the scoped
    user's own rows (project sharing — a list scopes to any
    of several owners), joined to session_memory for the ownership + tier + role
    filter (the concept link table carries neither tier nor role).

    The SEED ids are whatever the caller fused from the other legs — *roles* narrows
    only the EXPANSION, so a filtered recall still expands from the row classes it
    asked for (the seeds came from already-filtered legs) into the same classes.

    Hub cap: a seed concept posted on more than `_CONCEPT_HUB_MAX_POSTINGS` of the rows of this
    owner is dropped before the expansion. A concept that common carries no signal, and its
    `IN` clause makes the expansion slow. The count of each seed concept stops at the cap plus
    one, so a hub is never read in full, except in the all-hub fallback below. If EVERY seed concept is a hub, the
    `_CONCEPT_HUB_RARE_FALLBACK_K` rarest by full count stay, so the leg does not expand from
    nothing. The ordering and scoring of the expansion do not change. Only the seed set narrows.

    The statements run under `_RECALL_SIDE_LEG_TIMEOUT_MS` on PostgreSQL. A cancel returns `[]`
    and logs once for each window, like `lexical_search`. SQLite has no such timeout.
    """
    if not seed_memory_ids:
        return []
    tier_filter = _tier_list(tiers)
    role_filter = _role_list(roles)
    # Inline ownership check (mirrors _ownership_orm) rather than the named
    # helper: _ownership_orm is bound to SessionMemory, not MemoryConcept.
    concept_owner = (
        MemoryConcept.userId == user_id
        if isinstance(user_id, str)
        else MemoryConcept.userId.in_(user_id)
    )

    async with sm() as session:
        await _apply_side_leg_statement_timeout(session)
        try:
            seed_concepts = list(
                (
                    await session.scalars(
                        select(MemoryConcept.concept)
                        .where(
                            concept_owner,
                            MemoryConcept.memoryId.in_(seed_memory_ids),
                        )
                        .distinct()
                    )
                ).all()
            )
            if not seed_concepts:
                return []

            owner_binds = 1 if isinstance(user_id, str) else len(user_id)
            # Each branch binds its concept twice, the scan limit and offset (SQLite renders
            # both) and the owner(s).
            concepts_per_statement = max(1, _ID_CHUNK // (4 + owner_binds))
            capped_counts: dict[str, int] = {}
            for start in range(0, len(seed_concepts), concepts_per_statement):
                branches = [
                    select(
                        literal(concept).label("concept"),
                        select(func.count())
                        .select_from(
                            select(literal_column("1"))
                            .select_from(MemoryConcept)
                            .where(concept_owner, MemoryConcept.concept == concept)
                            .limit(_CONCEPT_HUB_MAX_POSTINGS + 1)
                            .subquery()
                        )
                        .scalar_subquery()
                        .label("postings"),
                    )
                    for concept in seed_concepts[start : start + concepts_per_statement]
                ]
                capped_counts |= {
                    row.concept: row.postings
                    for row in (await session.execute(union_all(*branches))).all()
                }
            if non_hub_concepts := [
                concept
                for concept in seed_concepts
                if capped_counts.get(concept, 0) <= _CONCEPT_HUB_MAX_POSTINGS
            ]:
                seed_concepts = non_hub_concepts
            else:
                posting_counts = {
                    row.concept: row.postings
                    for row in (
                        await session.execute(
                            select(MemoryConcept.concept, func.count().label("postings"))
                            .where(concept_owner, MemoryConcept.concept.in_(seed_concepts))
                            .group_by(MemoryConcept.concept)
                        )
                    ).all()
                }
                seed_concepts = sorted(
                    seed_concepts, key=lambda concept: posting_counts.get(concept, 0)
                )[:_CONCEPT_HUB_RARE_FALLBACK_K]

            expand_stmt = (
                select(
                    MemoryConcept.memoryId,
                    func.count(func.distinct(MemoryConcept.concept)).label("shared"),
                )
                .join(SessionMemory, SessionMemory.id == MemoryConcept.memoryId)
                .where(
                    _ownership_orm(user_id),
                    # Redundant with the join above: a concept row carries the owner of its
                    # memory. The predicate lets PostgreSQL use the (userId, concept) index
                    # instead of a scan of memory_concept.
                    concept_owner,
                    MemoryConcept.concept.in_(seed_concepts),
                    MemoryConcept.memoryId.not_in(seed_memory_ids),
                )
                .group_by(MemoryConcept.memoryId)
                .order_by(func.count(func.distinct(MemoryConcept.concept)).desc())
                .limit(limit)
            )
            if tier_filter is not None:
                expand_stmt = expand_stmt.where(SessionMemory.tier.in_(tier_filter))
            if (concept_proj := _project_orm(project)) is not None:
                expand_stmt = expand_stmt.where(concept_proj)
            if role_filter is not None:
                expand_stmt = expand_stmt.where(SessionMemory.role.in_(role_filter))
            if (
                concept_age := _age_exclusion_orm(subagent_working_before, digested_raw_before)
            ) is not None:
                expand_stmt = expand_stmt.where(concept_age)
            rows = (await session.execute(expand_stmt)).all()
        except Exception as exc:  # noqa: BLE001 — reraised unless the leg timed out
            if not is_statement_timeout(exc):
                raise
            _warn_leg_timeout_once("concept")
            return []

    return [(row.memoryId, float(row.shared)) for row in rows]


async def fetch_memories(
    sm: async_sessionmaker[AsyncSession],
    *,
    memory_ids: list[int],
    user_id: str | list[str],
    tiers: Sequence[str] | None = None,
    project: str | list[str] | None = None,
    roles: Sequence[str] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> dict[int, dict[str, Any]]:
    """Fetch SessionMemory rows by id, scoped to *user_id* (project
    sharing — a list scopes to any of several owners) and
    optionally to *tiers* / *roles* (row class) -> {id: {...}}.
    The two age/class cutoffs drop aged rows as ``_age_exclusion_orm`` defines them.

    Any id in *memory_ids* that doesn't exist, belongs to none of the scoped
    users, or falls outside the tier/role filter is simply absent from the
    returned dict — no cross-user existence signal. This is also the leg that
    enforces *roles* on the
    chunk-dense stream, whose own table (session_memory_chunk) carries no role
    column: a chunk-surfaced id whose PARENT row is outside the filter is dropped
    here, exactly as it already is for tier.
    """
    if not memory_ids:
        return {}
    tier_filter = _tier_list(tiers)
    role_filter = _role_list(roles)

    # load_only, not the whole entity: recall over-fetches ~45-50 ids per call and
    # reads none of the heavy columns, but the default entity load drags the 384-dim
    # `embedding` vector (plus the concepts/sourceIds JSON) across the wire for rows
    # that only ever become the dict below. Callers that DO need vectors go through
    # fetch_embeddings_by_ids, a separate query.
    fetch_stmt = (
        select(SessionMemory)
        .options(
            load_only(
                SessionMemory.id,
                SessionMemory.userId,
                SessionMemory.sessionId,
                SessionMemory.ts,
                SessionMemory.role,
                SessionMemory.content,
                SessionMemory.project,
                SessionMemory.sessionKind,
                SessionMemory.agentId,
                SessionMemory.importance,
                SessionMemory.tier,
                SessionMemory.knowledgeType,
                SessionMemory.confidence,
                SessionMemory.accessCount,
                SessionMemory.lastAccessedAt,
            )
        )
        .where(
            SessionMemory.id.in_(memory_ids),
            _ownership_orm(user_id),
            # Superseded derived rows stay stored (lineage/as-of) but
            # never surface in recall.
            SessionMemory.isLatest.is_(True),
        )
    )
    if tier_filter is not None:
        fetch_stmt = fetch_stmt.where(SessionMemory.tier.in_(tier_filter))
    if (fetch_proj := _project_orm(project)) is not None:
        fetch_stmt = fetch_stmt.where(fetch_proj)
    if role_filter is not None:
        fetch_stmt = fetch_stmt.where(SessionMemory.role.in_(role_filter))
    if (fetch_age := _age_exclusion_orm(subagent_working_before, digested_raw_before)) is not None:
        fetch_stmt = fetch_stmt.where(fetch_age)
    async with sm() as session:
        rows = (await session.scalars(fetch_stmt)).all()

    return {
        r.id: {
            "id": r.id,
            # Owner attribution, carried so a POOLED recall can tell whose row this is
            # (project sharing — recall() drops a poolmate's NULL-project
            # rows, which the NULL-inclusive project filter would otherwise let through).
            "userId": r.userId,
            "sessionId": r.sessionId,
            "ts": r.ts,
            "role": r.role,
            "content": r.content,
            "project": r.project,
            # Recall's own-session fallback tells a root row from a subagent row with these two.
            "sessionKind": r.sessionKind,
            "agentId": r.agentId,
            "importance": r.importance,
            "tier": r.tier,
            "knowledgeType": r.knowledgeType,
            "confidence": r.confidence,
            "accessCount": r.accessCount,
            "lastAccessedAt": r.lastAccessedAt,
        }
        for r in rows
    }


_ID_CHUNK: Final = 500


async def fetch_age_excluded_ids(
    sm: async_sessionmaker[AsyncSession],
    *,
    memory_ids: Sequence[int],
    user_id: str | list[str],
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> set[int]:
    """The subset of *memory_ids* whose row an armed age/class exclusion would drop
    (the exact inverse of ``_age_exclusion_orm``), scoped to *user_id*.

    Serves the chunk-dense leg, whose HNSW scan must stay free of the parent-row
    ``EXISTS``: its hits are filtered by this one primary-key lookup before fusion. No
    query at all when both cutoffs are None or *memory_ids* is empty; an id with no
    visible row is never reported as excluded. Ids are bound ``_ID_CHUNK`` per
    statement, bounding the bind-parameter count on every dialect.
    """
    if (
        not memory_ids
        or (age := _age_exclusion_orm(subagent_working_before, digested_raw_before)) is None
    ):
        return set()
    excluded: set[int] = set()
    async with sm() as session:
        for start in range(0, len(memory_ids), _ID_CHUNK):
            stmt = select(SessionMemory.id).where(
                SessionMemory.id.in_(memory_ids[start : start + _ID_CHUNK]),
                _ownership_orm(user_id),
                not_(age),
            )
            excluded.update((await session.scalars(stmt)).all())
    return excluded


async def fetch_embeddings_by_ids(
    sm: async_sessionmaker[AsyncSession], *, user_id: str | list[str], ids: list[int], model: str
) -> dict[int, list[float]]:
    """Fetch stored embedding vectors for *ids*, scoped to *user_id* and
    *model* -> {id: embedding}. Feeds the MMR diversity lever (memory/retrieval/mmr.py)
    with the vectors of its own already-recalled rows.

    Scoped via ``_ownership_orm`` (project sharing — a list scopes
    to any of several owners) — the narrowest possible filter (no cross-user
    existence oracle). Any id that doesn't exist, belongs to none of the scoped
    users, was embedded by a different model, or has no embedding at all is
    simply absent from the result.
    """
    if not ids:
        return {}
    stmt = select(SessionMemory.id, SessionMemory.embedding).where(
        SessionMemory.id.in_(ids),
        _ownership_orm(user_id),
        SessionMemory.embeddingModel == model,
        SessionMemory.embedding.is_not(None),
    )
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return {row.id: row.embedding for row in rows if row.embedding is not None}


async def fetch_session_turns(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    session_id: str,
    exclude_ids: list[int],
    limit: int = 5,
    project: str | list[str] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> list[dict[str, Any]]:
    """Highest-importance verbatim turns of one session, excluding rows already
    recalled — the session-vote join's episode expansion.
    Ownership-scoped like every read here (project sharing — a
    list scopes to any of several owners).

    *project* applies the same `_project_orm` scope as every other recall leg.
    A sessionId is NOT a project: `project_resolver.resolve_session_project` re-resolves
    per turn through the trust ladder, so one session can carry an unattributed
    turn and then an attributed one — and an unscoped expansion would append the latter
    into a recall that had excluded its project. None keeps the unscoped expansion for
    callers with no project scope of their own (the cross-project scope)."""
    stmt = (
        select(SessionMemory)
        .where(
            _ownership_orm(user_id),
            SessionMemory.sessionId == session_id,
            SessionMemory.tier.in_(["working", "episodic"]),
            SessionMemory.isLatest.is_(True),
        )
        .order_by(SessionMemory.importance.desc().nulls_last(), SessionMemory.ts.asc())
        .limit(limit + len(exclude_ids))
    )
    if (proj := _project_orm(project)) is not None:
        stmt = stmt.where(proj)
    if (age := _age_exclusion_orm(subagent_working_before, digested_raw_before)) is not None:
        stmt = stmt.where(age)
    async with sm() as session:
        rows = (await session.scalars(stmt)).all()
    excluded = set(exclude_ids)
    out = []
    for r in rows:
        if r.id in excluded:
            continue
        out.append(
            {
                "id": r.id,
                # Owner attribution — see fetch_memories; this join appends rows AFTER
                # recall's finalize, so it must carry it too or a pooled recall could not
                # attribute (and would therefore drop) the rows it appends.
                "userId": r.userId,
                "sessionId": r.sessionId,
                "ts": r.ts,
                "role": r.role,
                "content": r.content,
                "project": r.project,
                "sessionKind": r.sessionKind,
                "agentId": r.agentId,
                "score": 0.0,
                "tier": r.tier,
                # Marks episode-expansion rows so the injection stage can apply
                # the bigger session-vote char budget.
                "sessionVote": True,
            }
        )
        if len(out) >= limit:
            break
    return out


async def fetch_in_window(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str | list[str],
    start_iso: str,
    end_iso: str,
    exclude_ids: list[int],
    limit: int = 15,
    project: str | list[str] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
) -> list[dict[str, Any]]:
    """Verbatim turns inside a ts window, excluding already-recalled rows — the
    temporal k-boost's event sweep. Chronological, so the
    injected block reads as an event timeline. Ownership-scoped (project
    sharing — a list scopes to any of several owners)."""
    stmt = (
        select(SessionMemory)
        .where(
            _ownership_orm(user_id),
            SessionMemory.tier.in_(["working", "episodic"]),
            SessionMemory.isLatest.is_(True),
            SessionMemory.ts >= start_iso,
            SessionMemory.ts <= end_iso,
        )
        .order_by(SessionMemory.ts.asc())
        .limit(limit + len(exclude_ids))
    )
    if (proj := _project_orm(project)) is not None:
        stmt = stmt.where(proj)
    if (age := _age_exclusion_orm(subagent_working_before, digested_raw_before)) is not None:
        stmt = stmt.where(age)
    async with sm() as session:
        rows = (await session.scalars(stmt)).all()
    excluded = set(exclude_ids)
    out = []
    for r in rows:
        if r.id in excluded:
            continue
        out.append(
            {
                "id": r.id,
                # Owner attribution — see fetch_memories; like the session-vote join this
                # one appends rows after recall's finalize and must carry it too.
                "userId": r.userId,
                "sessionId": r.sessionId,
                "ts": r.ts,
                "role": r.role,
                "content": r.content,
                "project": r.project,
                "sessionKind": r.sessionKind,
                "agentId": r.agentId,
                "score": 0.0,
                "tier": r.tier,
                "temporalBoost": True,
            }
        )
        if len(out) >= limit:
            break
    return out


_ACCESS_BUMP_SLICE: Final = 50


async def record_access(
    sm: async_sessionmaker[AsyncSession], *, memory_ids: list[int], stamp_iso: str
) -> None:
    """Bump access counters for recalled rows, fire-and-forget from the injection path.

    Errors are the caller's to swallow. The ids are sorted and de-duplicated, and each slice of
    `_ACCESS_BUMP_SLICE` rows is one UPDATE. The counter is an advisory ranking input, so on
    PostgreSQL the bump never waits on a row lock. The slice locks its rows in ascending id order
    with ``FOR UPDATE SKIP LOCKED`` and updates only the rows it got. Another transaction that
    holds a row makes this call miss one count on that row. SQLite has no row locks. There the
    UPDATE uses the plain id list, because a subselect keeps a statement open while a
    concurrent commit runs on the shared test connection.
    """
    ids = sorted(set(memory_ids))
    if not ids:
        return
    async with sm() as session:
        skip_locked = session.get_bind().dialect.name == "postgresql"
        for start in range(0, len(ids), _ACCESS_BUMP_SLICE):
            chunk = ids[start : start + _ACCESS_BUMP_SLICE]
            target = (
                select(SessionMemory.id)
                .where(SessionMemory.id.in_(chunk))
                .order_by(SessionMemory.id)
                .with_for_update(skip_locked=True)
                if skip_locked
                else chunk
            )
            await session.execute(
                update(SessionMemory)
                .where(SessionMemory.id.in_(target))
                .values(accessCount=SessionMemory.accessCount + 1, lastAccessedAt=stamp_iso)
            )
        await session.commit()


# ─── tiered consolidation + knowledge helpers ───────────────────────


async def get_idle_working_sessions(
    sm: async_sessionmaker[AsyncSession], *, idle_cutoff_iso: str, limit: int = 8
) -> list[tuple[str, str]]:
    """(userId, sessionId) pairs whose working-tier turns have all gone idle.

    A session is idle when its NEWEST unconsolidated working turn is older than
    *idle_cutoff_iso* (ISO string-compare, the codebase's ts idiom). Oldest-idle
    first so a backlog drains deterministically. Sessions with NULL sessionId are
    skipped — there is no episode boundary to digest.
    """
    stmt = (
        select(SessionMemory.userId, SessionMemory.sessionId)
        .where(
            SessionMemory.tier == "working",
            SessionMemory.consolidatedAt.is_(None),
            SessionMemory.sessionId.is_not(None),
        )
        .group_by(SessionMemory.userId, SessionMemory.sessionId)
        .having(func.max(SessionMemory.ts) < idle_cutoff_iso)
        .order_by(func.max(SessionMemory.ts).asc())
        .limit(limit)
    )
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return [(row.userId, row.sessionId) for row in rows]


async def get_material_working_sessions(
    sm: async_sessionmaker[AsyncSession], *, min_turns: int, min_chars: int, limit: int = 8
) -> list[tuple[str, str]]:
    """(userId, sessionId) pairs already carrying a full digest window of UNCONSOLIDATED
    working material — eligible NOW, without waiting for the session to go idle.

    The companion to :func:`get_idle_working_sessions`, which by construction can never
    return the session a user is actively working in (its ``HAVING max(ts) < cutoff`` is
    exactly "nothing happened here for ``memoryConsolidationIdleSec``"), so a live session
    accumulated an entirely undigested history no recall could reach. Same predicate, same
    grouping, same enqueue path — only the HAVING differs, so this leg inherits the queue's
    idempotent upsert, per-user round-robin fairness, backoff and dead-lettering unchanged.

    TWO thresholds, whichever trips first. *min_turns* is the primary one and the caller
    passes ``digestChunkTurns``: at or under that count the summarizer makes ONE LLM call,
    so a window costs exactly what the same turns would have cost inside the idle pass's
    map-reduce — the incremental trigger is LLM-cost-neutral by construction, not by
    estimate. *min_chars* is a PATHOLOGY GUARD, not the normal path: turn content is capped
    per row at ``session_content_max_bytes`` (64 KiB), so a handful of outsized turns can
    weigh more than a whole ordinary window, and the count leg alone would hand the
    summarizer a transcript no context can hold. It is sized to fire on roughly the heaviest
    tenth of full windows and never on the ordinary ones — see
    ``consolidation.effective_consolidation_window_chars``.

    Both thresholds are positive; the whole leg (not just the char half) is gated OFF at the
    call site by ``memoryConsolidationWindowChars = 0``, which restores idle-only draining.
    Most-recently-active first, so when the scan limit truncates it keeps the sessions that
    are actually growing — the opposite end from the idle sweep's oldest-first backlog
    drain. NULL sessionIds are skipped: no episode boundary to digest.
    """
    stmt = (
        select(SessionMemory.userId, SessionMemory.sessionId)
        .where(
            SessionMemory.tier == "working",
            SessionMemory.consolidatedAt.is_(None),
            SessionMemory.sessionId.is_not(None),
        )
        .group_by(SessionMemory.userId, SessionMemory.sessionId)
        .having(
            or_(
                func.count() >= min_turns,
                func.coalesce(func.sum(func.length(SessionMemory.content)), 0) >= min_chars,
            )
        )
        .order_by(func.max(SessionMemory.ts).desc())
        .limit(limit)
    )
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return [(row.userId, row.sessionId) for row in rows]


async def get_working_turns(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session_id: str
) -> list[dict[str, Any]]:
    """One session's unconsolidated working turns, oldest-first (digest input).

    Carries each turn's capture-time provenance pair (originClass/sessionKind) so the
    caller can apply the promotion precondition
    (memory/ingestion/consolidation._origin_promotable) before spending a digest on it.
    Neither key reaches the summarizer's prompt — its transcript renders ts/role/content
    only.
    """
    stmt = (
        select(SessionMemory)
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.sessionId == session_id,
            SessionMemory.tier == "working",
            SessionMemory.consolidatedAt.is_(None),
        )
        .order_by(SessionMemory.ts.asc(), SessionMemory.id.asc())
    )
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    return [
        {
            "id": r.id,
            "ts": r.ts,
            "role": r.role,
            "content": r.content,
            "importance": r.importance,
            "project": r.project,
            "originClass": r.originClass,
            "sessionKind": r.sessionKind,
        }
        for r in rows
    ]


async def promote_and_stamp(
    session: AsyncSession,
    *,
    memory_ids: list[int],
    tier: str,
    stamp_iso: str,
    chunk_size: int = 500,
) -> None:
    """Relabel *memory_ids* to *tier* and stamp consolidatedAt (caller commits).

    The promotion primitive — a tier relabel, never a delete: the verbatim
    rows stay fully retrievable after consolidation (additive discipline). Issues one
    UPDATE per *chunk_size*-sized slice of memory_ids instead of a single unbounded
    statement — a large session's turn count otherwise scales the statement
    past the per-statement timeout. The ids are sorted before slicing, so each statement
    touches its rows in ascending id order. That reduces lock-order conflicts with a
    concurrent stamper. It does not guarantee a lock order, because the plan decides the
    order in which an UPDATE visits its rows.
    """
    if not memory_ids:
        return
    ordered = sorted(memory_ids)
    for start in range(0, len(ordered), chunk_size):
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id.in_(ordered[start : start + chunk_size]))
            .values(tier=tier, consolidatedAt=stamp_iso)
        )


async def stamp_consolidated(
    session: AsyncSession, *, memory_ids: list[int], stamp_iso: str, chunk_size: int = 500
) -> None:
    """Stamp consolidatedAt on *memory_ids* without changing tier (caller commits).

    Chunked and sorted the same way as promote_and_stamp — see its docstring.
    """
    if not memory_ids:
        return
    ordered = sorted(memory_ids)
    for start in range(0, len(ordered), chunk_size):
        await session.execute(
            update(SessionMemory)
            .where(SessionMemory.id.in_(ordered[start : start + chunk_size]))
            .values(consolidatedAt=stamp_iso)
        )


async def get_standing_session_digests(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, session_id: str
) -> list[dict[str, Any]]:
    """One session's still-recall-visible episodic digests, oldest first.

    ``isLatest`` is the whole point of the filter, not boilerplate: a roll-up supersedes the
    windows it consumed, so a second synthesis pass over the same session must see the
    roll-up and NOT the windows behind it — otherwise it would re-read (and re-charge for)
    material that no longer surfaces anywhere. It is exactly the predicate recall's own
    ``fetch_memories`` applies, which is what makes "what synthesis reads" and "what recall
    can return" the same set by construction.
    """
    stmt = (
        select(SessionMemory)
        .where(
            SessionMemory.userId == user_id,
            SessionMemory.sessionId == session_id,
            SessionMemory.tier == "episodic",
            SessionMemory.role == "summary",
            SessionMemory.isLatest.is_(True),
        )
        .order_by(SessionMemory.ts.asc(), SessionMemory.id.asc())
    )
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    return [
        {"id": r.id, "ts": r.ts, "content": r.content, "importance": r.importance} for r in rows
    ]


async def get_unconsumed_digests(
    sm: async_sessionmaker[AsyncSession], *, limit: int = 32
) -> list[dict[str, Any]]:
    """Episodic digest rows not yet consumed by the semantic/procedural stage.

    The tier and the role are literals in the statement text, not bound parameters. Only a
    literal lets the planner prove the predicate of ``ix_session_memory_unconsumed_digest``
    under a generic plan.
    """
    stmt = (
        select(SessionMemory)
        .options(
            load_only(
                SessionMemory.id,
                SessionMemory.userId,
                SessionMemory.ts,
                SessionMemory.content,
                SessionMemory.project,
            )
        )
        .where(
            SessionMemory.tier == literal_column("'episodic'"),
            SessionMemory.role == literal_column("'summary'"),
            SessionMemory.consolidatedAt.is_(None),
        )
        .order_by(SessionMemory.ts.asc(), SessionMemory.id.asc())
        .limit(limit)
    )
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    # project is carried so the Deep-memory gate can filter these legacy digests
    # per-(user, project) in the consolidation tick before the semantic/procedural stages.
    return [
        {"id": r.id, "userId": r.userId, "ts": r.ts, "content": r.content, "project": r.project}
        for r in rows
    ]


async def get_semantic_facts(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    project: str | list[str] | None = None,
    session: AsyncSession | None = None,
    texts: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """A user's LATEST semantic-fact rows (dedup/reinforcement/supersession candidates).

    Slim rows: ``id``, ``content``, ``importance``, ``sourceIds`` and ``confidence``. No
    caller reads a committed row's embedding, because the local cosine scan covers only the
    batch's pending rows. Retired rows are filtered in SQL.

    *project* applies the usual `_project_orm` scope (own project plus the global
    durable-knowledge rows), matching the indexed `nearest_semantic_facts` dedup query
    — without it
    the Python-side scan sees every project's facts and a fact ingested for one
    project could retire another's. None keeps the unscoped, cross-project scan.

    *session*: when given, the read runs on it directly instead of opening a
    separate one. Required whenever a caller is mid-transaction on a shared session — a
    second, independently-closed session on the SAME connection can roll back the first's
    uncommitted work under the SQLite test engine's single shared (StaticPool) connection
    (see shared/platform/engine.py and conftest.py's StaticPool notes) — never just an
    optimization.

    *texts* narrows the read to the rows whose casefolded, stripped content equals the
    casefolded, stripped form of one of *texts*, which is all an exact-text dedup check needs.
    Empty *texts* runs no query. ``None`` reads every row in scope. See `_latest_semantic_rows`.
    """
    columns = (
        SessionMemory.id,
        SessionMemory.content,
        SessionMemory.importance,
        SessionMemory.sourceIds,
        SessionMemory.confidence,
    )
    if session is not None:
        rows = await _latest_semantic_rows(session, columns, user_id, project, texts)
    else:
        async with sm() as owned:
            rows = await _latest_semantic_rows(owned, columns, user_id, project, texts)
    return [dict(row._mapping) for row in rows]


# The server's case tables are older than Python's, so U+1C89, U+A7CB, U+A7CC, U+A7DA, U+A7DC and
# U+10D50 to U+10D65 are not letters to PostgreSQL. U+0130 lowers to "i" there but not in Python.
_POSTGRES_LOWER_DIVERGENCES: Final = frozenset(
    map(chr, (0x130, 0x1C89, 0xA7CB, 0xA7CC, 0xA7DA, 0xA7DC, *range(0x10D50, 0x10D66)))
)


@cache
def _casefold_special_chars() -> frozenset[str]:
    """Every character that the pre-filter cannot fold as Python does, 325 of them.

    That is every character whose ``casefold()`` differs from its ``lower()`` (297), plus
    `_POSTGRES_LOWER_DIVERGENCES` (28).
    """
    return _POSTGRES_LOWER_DIVERGENCES | frozenset(
        char for char in map(chr, range(sys.maxunicode + 1)) if char.casefold() != char.lower()
    )


@cache
def _python_whitespace() -> str:
    """Every character for which ``str.isspace()`` is true, so SQL trims what ``strip()`` trims."""
    return "".join(char for char in map(chr, range(sys.maxunicode + 1)) if char.isspace())


def _text_key(text: str | None) -> str:
    """The exact-text dedup key of *text*."""
    return (text or "").casefold().strip()


def _latest_semantic_text_digest() -> ColumnElement[str]:
    """The SQL expression of ``ix_session_memory_latest_semantic_text_md5``.

    The md5 keeps every index entry at 32 bytes, so a long ``content`` never breaks the btree
    row-size limit. The migration ``c9e4a7b2d158`` writes the same expression for the index.
    """
    return func.md5(func.lower(func.btrim(SessionMemory.content, _python_whitespace())))


@asynccontextmanager
async def _custom_plan(session: AsyncSession) -> AsyncIterator[None]:
    """Plan the statements in the body with their bound values on PostgreSQL, a no-op elsewhere.

    PgBouncer reuses one server-side prepared statement per query text. From its sixth execution
    ``plan_cache_mode = auto`` can run a generic plan. A generic plan cannot match the partial
    index ``ix_session_memory_latest_semantic_text_md5``, because ``tier`` and the trim characters
    are parameters then. ``SET LOCAL`` lasts to the end of the transaction, and the session of the
    caller keeps working after the body, so the default returns after the body. A server error
    aborts the transaction. A restore statement would then fail and hide the original error.
    """
    if session.bind.dialect.name != "postgresql":
        yield
        return
    await session.execute(text("SET LOCAL plan_cache_mode = force_custom_plan"))
    yield
    await session.execute(text("SET LOCAL plan_cache_mode = DEFAULT"))


def _text_candidate_filter(texts: Collection[str], dialect_name: str) -> ColumnElement[bool] | None:
    """The SQL pre-filter for the rows that can restate one of *texts*, or None to read in full.

    None when a text holds a character of `_casefold_special_chars`, or when the key set is above
    `_TEXT_PREFILTER_MAX_KEYS`.

    PostgreSQL compares ``md5(lower(btrim(content, <ws>)))`` with the same expression on each
    claim text, bound as one text array. Both sides run the database ``lower``, so a claim
    without a special character reaches every stored row with the same database key. The
    expression is the one the partial index ``ix_session_memory_latest_semantic_text_md5`` holds.
    The ``ARRAY`` cast keeps the claim digests an array, one statement shape for every batch
    size. SQLite (tests only) compares ``lower(trim(content, <ws>))`` with the keys, and only
    when every key is ASCII, because its ``lower`` folds only ASCII.
    """
    if len(keys := {_text_key(text) for text in texts}) > _TEXT_PREFILTER_MAX_KEYS:
        return None
    if not _casefold_special_chars().isdisjoint("".join(texts)):
        return None
    whitespace = _python_whitespace()
    if dialect_name == "postgresql":
        claims = func.unnest(
            bindparam("claims", sorted(set(texts)), type_=ARRAY(Text))
        ).column_valued("claim")
        digests = select(func.array_agg(func.md5(func.lower(func.btrim(claims, whitespace)))))
        return _latest_semantic_text_digest() == any_(
            sql_cast(digests.scalar_subquery(), ARRAY(Text))
        )
    if all(key.isascii() for key in keys):
        return func.lower(func.trim(SessionMemory.content, whitespace)).in_(sorted(keys))
    return None


async def _latest_semantic_rows(
    session: AsyncSession,
    columns: Sequence[Any],
    user_id: str,
    project: str | list[str] | None,
    texts: Collection[str] | None,
) -> Sequence[Any]:
    """The user's LATEST semantic rows in *project*'s scope, selecting *columns* (with ``content``).

    With *texts* given, only the rows whose `_text_key` equals the key of one of *texts*. An empty
    *texts* returns no rows and runs no query. `_text_candidate_filter` pre-filters in SQL, and the
    Python `_text_key` re-check decides every candidate, so a false positive never reaches the
    caller. A text with a character of `_casefold_special_chars` takes the full read plus the
    Python check instead. Examples are ``ß``, which casefolds to ``ss``, and ``İ``, which
    PostgreSQL lowers to ``i``. So does a key set above `_TEXT_PREFILTER_MAX_KEYS`, which keeps
    the bound-parameter count small.

    Guarantee: a claim without a special character finds every stored row whose Python key equals
    the claim key, unless that row holds a special character itself.

    Residual: only the claim is checked for a special character, so a stored row that holds one
    is missed when the claim is spelled without it. Examples are a stored ``ß`` against the claim
    ``strasse`` and a stored ``İstanbul`` against the claim ``i̇stanbul``. The miss is accepted. The
    batch then adds one extra row where a reinforce was due, and the dedup sweep can merge it.

    The pre-filter also assumes that the database ``lower`` folds the letters of a claim as Python
    does. A ``C`` locale folds only ASCII, so it breaks that assumption. Two further assumptions
    have no test: that the database applies the word-final sigma rule as Python does, and that the
    server tables hold every letter outside `_casefold_special_chars`. A live test compares
    ``lower`` for every other code point.
    """
    stmt = select(*columns).where(
        SessionMemory.userId == user_id,
        SessionMemory.tier == "semantic",
        SessionMemory.isLatest.is_(True),
    )
    if (proj := _project_orm(project)) is not None:
        stmt = stmt.where(proj)
    if texts is None:
        return (await session.execute(stmt)).all()
    if not texts:
        return []
    if (candidate_filter := _text_candidate_filter(texts, session.bind.dialect.name)) is not None:
        stmt = stmt.where(candidate_filter)
    keys = {_text_key(text) for text in texts}
    async with _custom_plan(session):
        rows = (await session.execute(stmt)).all()
    return [row for row in rows if _text_key(row.content) in keys]


def _build_nearest_semantic_facts_sql(
    dim: int, tier_filter: list[str] | None, project: str | list[str] | None, *, user_id: str
) -> str:
    """`_build_dense_search_sql` narrowed to LATEST candidate facts (cross-tier
    candidate generation), with the row's dedup/reinforce/typed-
    knowledge columns instead of just (id, similarity).

    *tier_filter* replaces the old hardcoded ``tier = 'semantic'``: a `decision`
    row and a `workflow` row stating the same knowledge were invisible to each
    other under that hardcode (such pairs have high cosine similarity, and many candidate
    pairs are cross-tier). ``None`` means no tier
    restriction at all; a list narrows via the same whitelist as `_tier_sql`.
    The ordered scan runs in the MATERIALIZED ``ann`` CTE over the half-precision
    expression ``embedding::halfvec(dim)``, served by the expression HNSW index
    ``ix_session_memory_embedding_hnsw_half`` (migration ``0011_halfvec_parent_hnsw``). The
    ``nearest`` CTE computes the distance from the full-precision column.
    ``min_similarity`` is a bound param applied server-side, in the outer query over the
    materialized ``nearest`` CTE. A distance filter inside the ordered HNSW scan makes
    iterative scan run to ``hnsw.max_scan_tuples`` whenever fewer than ``limit`` rows clear it.

    ``project`` is SELECTed as well as filtered on: the `_project_sql` predicate is
    the inclusive recall scope (own project OR global durable knowledge), so a caller
    that needs
    EXACT per-project partitioning — the retro dedup sweep, whose clusters must
    never span two projects — cannot get it from the predicate alone and narrows
    on the returned value.
    """
    qvec_cast, half_col, half_qvec = _half_precision_scan_exprs(dim)
    cols = (
        'id, content, tier, "knowledgeType", confidence, reinforcements, '
        '"sourceIds", importance, ts, project'
    )
    return (
        f"WITH ann AS MATERIALIZED (SELECT {cols}, embedding "
        f"FROM session_memory WHERE {_ownership_clause(user_id)} AND embedding IS NOT NULL "
        f'AND "embeddingModel" = :emb_model AND "isLatest" = true'
        f"{_tier_sql(tier_filter)}{_project_sql(project)} "
        f"ORDER BY {half_col} <=> {half_qvec} ASC LIMIT :limit), "
        f"nearest AS MATERIALIZED (SELECT {cols}, embedding <=> {qvec_cast} AS distance FROM ann) "
        f"SELECT {cols}, 1 - distance AS similarity FROM nearest "
        f"WHERE 1 - distance >= :min_similarity ORDER BY distance ASC"
    )


async def nearest_semantic_facts(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    query_vector: list[float],
    embedding_model: str,
    project: str | list[str] | None = None,
    tiers: Sequence[str] | None = _SEMANTIC_PROCEDURAL_TIERS,
    limit: int = 5,
    min_similarity: float = 0.0,
    session: AsyncSession | None = None,
) -> list[dict[str, Any]]:
    """Best-first candidate set of existing LATEST rows near *query_vector*, each
    clearing *min_similarity* (the plural, cross-tier replacement
    for the old single-tier, top-1 `nearest_semantic_fact`).

    Defaults to BOTH `semantic` and `procedural` tiers so a `decision` row and a
    `workflow` row stating the same knowledge can find each other (such pairs have
    high cosine similarity, and many candidate pairs are cross-tier). Pass a narrower *tiers* (e.g. `("semantic",)`)
    to reproduce the old single-tier scope, or `None` for every tier except
    agent_reported (working/episodic/knowledge included). `knowledgeType` is returned
    unscoped — callers band on it themselves.

    Mirrors `dense_search`'s dialect split and `_apply_hnsw_scan_gucs` tuning,
    narrowed to `"isLatest" = true` so retired rows are never offered as dedup
    candidates. Returns [] rather than None for "no candidate" — a list is
    exhaustible where the old Optional wasn't; callers that only want the single
    best match take `result[0]` after an `if result` guard, or pass `limit=1`.

    *session*: when given, the read runs on it directly instead of opening a
    separate one — see `get_semantic_facts`' docstring for why this is a correctness
    requirement (not just an optimization) once a caller shares a session with `ingest_facts`.
    """
    tier_filter = _tier_list(tiers)

    async def _query(s: AsyncSession) -> list[dict[str, Any]]:
        dialect = s.get_bind().dialect.name
        if dialect == "postgresql":
            await _apply_hnsw_scan_gucs(s)
            stmt = text(
                _build_nearest_semantic_facts_sql(VECTOR_DIM, tier_filter, project, user_id=user_id)
            )
            params: dict[str, Any] = {
                "qvec": _pgvector_literal(query_vector),
                "user_id": user_id,
                "emb_model": embedding_model,
                "min_similarity": min_similarity,
                "limit": limit,
            }
            params.update(_project_sql_params(project))
            rows = (await s.execute(stmt, params)).all()
            return [
                {
                    "id": row.id,
                    "content": row.content,
                    "tier": row.tier,
                    "knowledgeType": row.knowledgeType,
                    "confidence": row.confidence,
                    "reinforcements": row.reinforcements,
                    "sourceIds": row.sourceIds,
                    "importance": row.importance,
                    "ts": row.ts,
                    "project": row.project,
                    "similarity": float(row.similarity),
                }
                for row in rows
            ]
        orm_stmt = select(SessionMemory.id, _stored_vector(SessionMemory.embedding)).where(
            _ownership_orm(user_id),
            SessionMemory.isLatest.is_(True),
            SessionMemory.embedding.is_not(None),
            SessionMemory.embeddingModel == embedding_model,
        )
        if tier_filter is not None:
            orm_stmt = orm_stmt.where(SessionMemory.tier.in_(tier_filter))
        if (proj := _project_orm(project)) is not None:
            orm_stmt = orm_stmt.where(proj)
        hits = [
            (memory_id, score)
            for memory_id, score, _ in await scan_top_k(
                await s.stream(orm_stmt), query_vector, limit
            )
            if score >= min_similarity
        ]
        facts = (
            {
                c.id: c
                for c in await s.scalars(
                    select(SessionMemory)
                    .options(defer(SessionMemory.embedding))
                    .where(SessionMemory.id.in_([memory_id for memory_id, _ in hits]))
                )
            }
            if hits
            else {}
        )
        return [
            {
                "id": c.id,
                "content": c.content,
                "tier": c.tier,
                "knowledgeType": c.knowledgeType,
                "confidence": c.confidence,
                "reinforcements": c.reinforcements,
                "sourceIds": c.sourceIds,
                "importance": c.importance,
                "ts": c.ts,
                "project": c.project,
                "similarity": score,
            }
            for memory_id, score in hits
            if (c := facts.get(memory_id)) is not None
        ]

    if session is not None:
        return await _query(session)
    async with sm() as owned:
        return await _query(owned)


def _build_top_known_facts_sql(dim: int, project: str | list[str] | None, *, user_id: str) -> str:
    """`_build_nearest_semantic_facts_sql` narrowed to the exact 3 columns the
    digest prompt's `<known_facts>` block needs — no id, no similarity, no embedding:
    nothing beyond what the adjudicator is meant to see leaves this query.

    The ordered scan runs in a MATERIALIZED ``ann`` CTE over the half-precision
    expression ``embedding::halfvec(dim)``, served by the expression HNSW index
    ``ix_session_memory_embedding_hnsw_half`` (migration ``0011_halfvec_parent_hnsw``). The
    outer query orders the candidates by the full-precision distance.
    """
    qvec_cast, half_col, half_qvec = _half_precision_scan_exprs(dim)
    return (
        f'WITH ann AS MATERIALIZED (SELECT content, tier, "knowledgeType", embedding '
        f"FROM session_memory WHERE {_ownership_clause(user_id)} AND embedding IS NOT NULL "
        f'AND "embeddingModel" = :emb_model AND "isLatest" = true'
        f"{_tier_sql(list(_SEMANTIC_PROCEDURAL_TIERS))}{_project_sql(project)} "
        f"ORDER BY {half_col} <=> {half_qvec} ASC LIMIT :limit) "
        f'SELECT content, tier, "knowledgeType" FROM ann '
        f"ORDER BY embedding <=> {qvec_cast} ASC"
    )


async def top_known_facts(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    query_vector: list[float],
    embedding_model: str,
    project: str | list[str] | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """The user's *limit* most-similar durable-knowledge rows (semantic +
    procedural, LATEST only) to *query_vector*, most-similar first — the query
    behind the digest prompt's `<known_facts>` block: the adjudicator is shown what the user
    already knows so it can judge a new claim as a duplicate, an update, or genuinely
    new, without the prompt ever seeing another user's rows, a raw embedding, or
    an internal id — each row carries only `content`, `tier`, and `knowledgeType`.

    Same userId/project/embeddingModel scoping as `nearest_semantic_facts`, but
    no `min_similarity` floor: a digest wants its best *limit* facts regardless
    of absolute distance, not a dedup-grade floor, and "no rows yet" falls out
    of the same `ORDER BY ... LIMIT` as every other count, no special-casing.
    """
    async with sm() as session:
        dialect = session.get_bind().dialect.name
        if dialect == "postgresql":
            await _apply_hnsw_scan_gucs(session)
            stmt = text(_build_top_known_facts_sql(VECTOR_DIM, project, user_id=user_id))
            params: dict[str, Any] = {
                "qvec": _pgvector_literal(query_vector),
                "user_id": user_id,
                "emb_model": embedding_model,
                "limit": limit,
            }
            params.update(_project_sql_params(project))
            rows = (await session.execute(stmt, params)).all()
            return [
                {"content": row.content, "tier": row.tier, "knowledgeType": row.knowledgeType}
                for row in rows
            ]
        orm_stmt = select(SessionMemory.id, _stored_vector(SessionMemory.embedding)).where(
            _ownership_orm(user_id),
            SessionMemory.tier.in_(list(_SEMANTIC_PROCEDURAL_TIERS)),
            SessionMemory.isLatest.is_(True),
            SessionMemory.embedding.is_not(None),
            SessionMemory.embeddingModel == embedding_model,
        )
        if (proj := _project_orm(project)) is not None:
            orm_stmt = orm_stmt.where(proj)
        hits = await scan_top_k(await session.stream(orm_stmt), query_vector, limit)
        facts = (
            {
                row.id: row
                for row in await session.execute(
                    select(
                        SessionMemory.id,
                        SessionMemory.content,
                        SessionMemory.tier,
                        SessionMemory.knowledgeType,
                    ).where(SessionMemory.id.in_([memory_id for memory_id, _, _ in hits]))
                )
            }
            if hits
            else {}
        )
    return [
        {"content": row.content, "tier": row.tier, "knowledgeType": row.knowledgeType}
        for memory_id, _, _ in hits
        if (row := facts.get(memory_id)) is not None
    ]


async def reinforce_fact(
    session: AsyncSession,
    *,
    fact_id: int,
    importance: float,
    source_ids: list[int],
    touch_iso: str,
    confidence: float | None = None,
    reinforcements: int | None = None,
) -> None:
    """Strengthen an existing semantic fact instead of inserting a near-duplicate
    (caller commits): bump importance, merge lineage, advance the decay anchor, and
    advance the asymptotic confidence + reinforcement counters.

    *touch_iso* is the wall-clock re-observation time — it lands in
    ``lastReinforcedAt`` (the decay anchor) only. The row's ``ts`` is the event-time
    coordinate of the source material and stays immutable: re-stamping it would make
    a merely-touched stale fact look freshly observed to the recall temporal window,
    the recency prior, and injection's chronological ordering.

    *reinforcements* replaces the default ``+ 1`` increment with an ABSOLUTE count,
    for the one caller that folds several already-stored rows into one survivor (the
    retro dedup sweep): each loser carries its own corroboration count, and a bare
    increment would drop every one of them on the floor.
    """
    values: dict[str, Any] = {
        "importance": importance,
        "sourceIds": source_ids,
        "reinforcements": (
            SessionMemory.reinforcements + 1 if reinforcements is None else reinforcements
        ),
        "lastReinforcedAt": touch_iso,
    }
    if confidence is not None:
        values["confidence"] = confidence
    await session.execute(update(SessionMemory).where(SessionMemory.id == fact_id).values(**values))


async def supersede_memory(
    session: AsyncSession,
    *,
    memory_id: int,
    user_id: str,
    new_id: int | None = None,
    tvalid_end: str | None = None,
) -> None:
    """Mark a derived row non-latest (knowledge-update supersession).
    Soft only — the row survives for lineage/as-of reads; recall's fetch filter
    drops it.

    *new_id* and *tvalid_end* close the validity interval the way
    `memory.repositories.graph.supersede_relation` already does for the graph tier:
    the
    successor's id and the successor's validity start (COALESCE(tvalid, ts)), so
    an as-of read can tell WHEN the row stopped being true and WHAT replaced it.
    Each is written only when supplied — a retirement with no recorded successor
    is legitimate. *user_id* is required, not merely honoured when passed: the
    owner scope on a destructive write must not be something a caller can omit.
    Caller commits."""
    values: dict[str, Any] = {"isLatest": False}
    if new_id is not None:
        values["supersededBy"] = new_id
    if tvalid_end is not None:
        values["tvalidEnd"] = tvalid_end
    stmt = update(SessionMemory).where(
        SessionMemory.id == memory_id, SessionMemory.userId == user_id
    )
    await session.execute(stmt.values(**values))


# Index entries per statement of `count_unswept_derived`. A statement then reads a bounded
# number of rows, whatever the table size and however dense the ids are.
_UNSWEPT_COUNT_PAGE_ROWS: Final = 3_000


def _tier_in_literal(tier_filter: list[str]) -> ColumnElement[bool]:
    """`tier IN (...)` with the tier names rendered into the statement text.

    A bound list hides the names from the planner under a generic plan, so it cannot prove
    that a partial index predicate on `tier` holds. The names are the whitelist `_tier_list`
    returns, never user input.
    """
    return SessionMemory.tier.in_(
        bindparam("tier", tier_filter, expanding=True, literal_execute=True, unique=True)
    )


def _dedup_seed_clauses(
    *, user_id: str, embedding_model: str, project: str | None, tier_filter: list[str] | None
) -> list[Any]:
    """The retro dedup sweep's seed predicate, written once because two readers must
    agree exactly: `unswept_derived_rows` fetches the window and
    `count_unswept_derived` reports what is left, and a count over a wider predicate
    than the fetch would attribute work to the sweep that never becomes a cluster.

    The terms match the partial indexes `ix_session_memory_dedup_unswept` and
    `ix_session_memory_dedup_unswept_project`. A project compares with `=`, because
    `IS NOT DISTINCT FROM` cannot use a btree key column.
    """
    clauses: list[Any] = [
        _ownership_orm(user_id),
        SessionMemory.isLatest.is_(True),
        SessionMemory.dedupCheckedAt.is_(None),
        SessionMemory.embedding.is_not(None),
        SessionMemory.embeddingModel == embedding_model,
    ]
    if tier_filter is not None:
        clauses.append(_tier_in_literal(tier_filter))
    if project is not None:
        clauses.append(SessionMemory.project == project)
    return clauses


async def unswept_derived_rows(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    embedding_model: str,
    project: str | None = None,
    tiers: Sequence[str] | None = _SEMANTIC_PROCEDURAL_TIERS,
    limit: int = 100,
    after_id: int | None = None,
) -> list[dict[str, Any]]:
    """Never-yet-swept LATEST derived rows — the retro dedup sweep's seed window.

    `embedding` is INCLUDED, unlike every other read of this shape: each seed's own
    vector is the query vector for its `nearest_semantic_facts` neighbour lookup, so
    deferring it would cost an extra round trip per seed.

    *project* scopes EXACTLY (equality on the project key) rather than through the
    inclusive recall scope: a sweep of one project must not seed on another's rows.
    None means every project — the caller then scopes each cluster to its seed's own
    project, so a cluster never spans two. Ordered by id, so a resumed sweep walks
    the corpus deterministically instead of re-visiting the same head. *after_id* keeps
    only rows with a higher id, so a cursor pass walks the corpus past a seed that is not
    stamped.
    """
    clauses = _dedup_seed_clauses(
        user_id=user_id,
        embedding_model=embedding_model,
        project=project,
        tier_filter=_tier_list(tiers),
    )
    if after_id is not None:
        clauses.append(SessionMemory.id > after_id)
    stmt = select(SessionMemory).where(*clauses).order_by(SessionMemory.id).limit(limit)
    async with sm() as session:
        rows = list((await session.scalars(stmt)).all())
    return [
        {
            "id": r.id,
            "content": r.content,
            "tier": r.tier,
            "knowledgeType": r.knowledgeType,
            "confidence": r.confidence,
            "reinforcements": r.reinforcements,
            "sourceIds": r.sourceIds,
            "importance": r.importance,
            "ts": r.ts,
            "project": r.project,
            "embedding": r.embedding,
        }
        for r in rows
    ]


async def count_unswept_derived(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    embedding_model: str,
    project: str | None = None,
    tiers: Sequence[str] | None = _SEMANTIC_PROCEDURAL_TIERS,
    up_to_id: int | None = None,
) -> int:
    """How many rows still match the seed predicate above — the sweep's ``remaining``,
    measured rather than inferred (mirroring the purge's post-drain re-count).

    *up_to_id* keeps only rows with an id at or below it: the sweep's ``unsweptBeforeCursor``,
    the rows that a cursor pass left behind.

    The count walks keyset pages of `_UNSWEPT_COUNT_PAGE_ROWS` index entries, in id order. Each
    statement counts one page and returns the largest id of it, so the rows it reads are bounded
    by the page size. Every statement binds scalars only.
    """
    clauses = _dedup_seed_clauses(
        user_id=user_id,
        embedding_model=embedding_model,
        project=project,
        tier_filter=_tier_list(tiers),
    )
    if up_to_id is not None:
        clauses.append(SessionMemory.id <= up_to_id)
    total, last_id = 0, 0
    async with sm() as session:
        while True:
            page = (
                select(SessionMemory.id)
                .where(*clauses, SessionMemory.id > last_id)
                .order_by(SessionMemory.id)
                .limit(_UNSWEPT_COUNT_PAGE_ROWS)
                .subquery()
            )
            rows, last_id = (
                await session.execute(select(func.count(), func.max(page.c.id)).select_from(page))
            ).one()
            total += int(rows)
            if rows < _UNSWEPT_COUNT_PAGE_ROWS:
                return total


async def stamp_dedup_checked(
    session: AsyncSession, *, memory_ids: list[int], user_id: str, checked_iso: str
) -> None:
    """Stamp *memory_ids* as swept — the sweep's resume cursor (caller commits).

    userId-scoped like every other write here, so a stray id cannot reach another
    user's row. The caller rides it in the SAME transaction as the merge it belongs
    to: a stamp committed on its own would let a crash skip a cluster nothing ever
    judged, which is a silent loss of the sweep's whole purpose.
    """
    if not memory_ids:
        return
    await session.execute(
        update(SessionMemory)
        .where(SessionMemory.id.in_(memory_ids), _ownership_orm(user_id))
        .values(dedupCheckedAt=checked_iso)
    )


async def latest_derived_text_page(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    after_id: int,
    limit: int,
    project: str | None = None,
    tiers: Sequence[str] | None = _SEMANTIC_PROCEDURAL_TIERS,
) -> list[tuple[int, str]]:
    """One keyset page of LATEST derived rows for *user_id*: up to *limit* `(id, content)`
    pairs with an id above *after_id*, in id order.

    Input to the dedup sweep's read-only structural-debris census: its predicate
    (`fact_quality.claim_reject_reason`) is a Python regex set and cannot run in SQL,
    so the texts have to come back. The census reports counts by reason, never row
    identities, and the two selected columns keep the 384-dim embedding and the JSON columns
    off the wire. *project* scopes exactly, matching the seed predicate above. The terms
    match the partial indexes `ix_session_memory_latest_derived` and
    `ix_session_memory_latest_derived_project`. Each call opens its own session, so a caller
    that walks the pages holds no connection between them.
    """
    stmt = (
        select(SessionMemory.id, SessionMemory.content)
        .where(
            _ownership_orm(user_id), SessionMemory.isLatest.is_(True), SessionMemory.id > after_id
        )
        .order_by(SessionMemory.id)
        .limit(limit)
    )
    if (tier_filter := _tier_list(tiers)) is not None:
        stmt = stmt.where(_tier_in_literal(tier_filter))
    if project is not None:
        stmt = stmt.where(SessionMemory.project == project)
    async with sm() as session:
        return [(row_id, content) for row_id, content in (await session.execute(stmt)).all()]


async def get_decayable_derived(
    sm: async_sessionmaker[AsyncSession],
    *,
    anchor_cutoff_iso: str,
    limit: int = 2000,
    access_grace_cutoff_iso: str | None = None,
    skip_memory_off: bool = False,
) -> list[dict[str, Any]]:
    """Semantic/procedural rows whose decay anchor (lastDecayedAt, else
    lastReinforcedAt, else enrichedAt) is older than *anchor_cutoff_iso* — the
    ANCHORED decay scan (the open-source agentmemory project's unanchored variant re-applied
    decay every run, which this scan deliberately avoids).

    *skip_memory_off* leaves out rows of a user whose memory is hard OFF, IN SQL rather than
    after the fetch: a frozen user's anchors never advance, so a post-filter would let their
    rows fill the *limit* forever and starve everyone behind them. A row whose user has no
    mirror row is kept (fail-open); local mode passes False (no SQL form).
    """
    anchor = func.coalesce(
        SessionMemory.lastDecayedAt, SessionMemory.lastReinforcedAt, SessionMemory.enrichedAt
    )
    stmt = (
        select(SessionMemory.id, SessionMemory.confidence, SessionMemory.reinforcements, anchor)
        .where(SessionMemory.tier.in_(["semantic", "procedural"]), anchor < anchor_cutoff_iso)
        .limit(limit)
    )
    if skip_memory_off:
        stmt = stmt.where(~hard_off_exists(SessionMemory.userId))
    if access_grace_cutoff_iso is not None:
        # Memories that keep getting used stop decaying —
        # a row accessed since the cutoff is exempt from this sweep.
        stmt = stmt.where(
            or_(
                SessionMemory.lastAccessedAt.is_(None),
                SessionMemory.lastAccessedAt < access_grace_cutoff_iso,
            )
        )
    async with sm() as session:
        rows = (await session.execute(stmt)).all()
    return [{"id": r[0], "confidence": r[1], "reinforcements": r[2], "anchor": r[3]} for r in rows]


async def apply_decay(
    session: AsyncSession, *, memory_id: int, confidence: float, stamp_iso: str, retire: bool
) -> None:
    """Write one row's decayed confidence + new anchor; optionally soft-retire
    (isLatest=false) a decayed-to-floor, never-reinforced row. Caller commits."""
    values: dict[str, Any] = {"confidence": confidence, "lastDecayedAt": stamp_iso}
    if retire:
        values["isLatest"] = False
    await session.execute(
        update(SessionMemory).where(SessionMemory.id == memory_id).values(**values)
    )


_DOC_PATH_CHUNK: Final = 500


async def get_knowledge_doc_hashes(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    project: str | None,
    doc_paths: Collection[str] | None = None,
) -> dict[str, str]:
    """{docPath: docHash} for the *doc_paths* that *user_id* already ingested into *project*
    (NULL-safe: project=None matches only NULL-project rows) — change detection
    for the capture-from-context knowledge worker.

    None returns every document of the (user, project). An empty collection returns {} and
    runs no query. The statement binds at most _DOC_PATH_CHUNK paths, far below the 32,767
    bound parameters that asyncpg allows."""
    if doc_paths is not None and not doc_paths:
        return {}
    base = select(SessionMemory.docPath, SessionMemory.docHash).where(
        SessionMemory.userId == user_id, SessionMemory.tier == "knowledge", _project_exact(project)
    )
    paths = None if doc_paths is None else list(doc_paths)
    stmts = (
        [base.where(SessionMemory.docPath.is_not(None)).distinct()]
        if paths is None
        else [
            base.where(SessionMemory.docPath.in_(paths[start : start + _DOC_PATH_CHUNK])).distinct()
            for start in range(0, len(paths), _DOC_PATH_CHUNK)
        ]
    )
    hashes: dict[str, str] = {}
    async with sm() as session:
        for stmt in stmts:
            hashes.update({row.docPath: row.docHash for row in (await session.execute(stmt)).all()})
    return hashes


async def delete_knowledge_path(
    session: AsyncSession, *, doc_path: str, user_id: str, project: str | None
) -> int:
    """Delete *user_id*'s knowledge rows for *doc_path* in *project* (NULL-safe;
    + their concept links and entity mentions); return count.

    Replace-on-change is safe for the knowledge tier only — doc rows are a mirror
    of a regenerable source file, not captured conversation. Scoped to
    (user_id, project), so a same-named docPath no longer collides
    across owners.
    """
    clause = and_(
        SessionMemory.userId == user_id,
        SessionMemory.tier == "knowledge",
        SessionMemory.docPath == doc_path,
        _project_exact(project),
    )
    doomed_ids = select(SessionMemory.id).where(clause)
    touched = await delete_memory_mentions(session, doomed_ids)
    await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId.in_(doomed_ids)))
    await session.execute(
        delete(SessionMemoryChunk).where(SessionMemoryChunk.memoryId.in_(doomed_ids))
    )
    result = await session.execute(delete(SessionMemory).where(clause))
    await reconcile_entities(session, touched)
    return cast(CursorResult[Any], result).rowcount or 0


# Tiers the retention sweep may touch: raw/promoted VERBATIM turns only.
# Derived rows (semantic facts, procedures, episodic digests — role='summary')
# have their own lifecycle (confidence decay + soft-retire) and are
# the archival record of expired turns; knowledge rows mirror files. Deleting
# any of them here contradicted the lifecycle design.
_SWEEPABLE = and_(
    SessionMemory.tier.in_(["working", "episodic"]),
    SessionMemory.role.in_(["user", "assistant"]),
)

# A turn deliberately WITHHELD from consolidation on capture-time provenance:
# still 'working' because it was never promoted, ALREADY consolidatedAt-stamped because
# consolidation is finished with it, and positively disqualifying on originClass/sessionKind
# — exactly the state memory/ingestion/consolidation._digest_and_store leaves it in, and a
# state nothing else produces (the one tier write, promote_and_stamp, sets tier and stamp
# together and never writes 'working'). Such a turn is exempt from the digest gate below
# because withholding is precisely what guarantees it will never have a digest: gating it
# would make the debris the design declines to promote the ONLY working turn immune to
# retention. NULL provenance cannot match — `NULL IN (...)` is NULL, never true — so the
# entire corpus captured before that provenance existed keeps its previous expiry behaviour.
_WITHHELD_FROM_CONSOLIDATION = and_(
    SessionMemory.tier == "working",
    SessionMemory.consolidatedAt.is_not(None),
    or_(
        SessionMemory.originClass.in_(sorted(MEMORY_NON_PROMOTABLE_ORIGIN_CLASSES)),
        SessionMemory.sessionKind.in_(sorted(MEMORY_NON_PROMOTABLE_SESSION_KINDS)),
    ),
)


# A verbatim row enrichment derived from a RETENTION-EXEMPT inbox turn (an imported transcript
# or a direct ingest). Exempt for the same reason its source turn is exempt from the
# inbox age sweep: retention is a window over the age of ambient LIVE traffic, and an imported
# turn carries its conversation's original historical ts, so it is born already expired.
#
# Without this the two sweeps disagree and the disagreement is a LOOP, not just a deletion:
# the inbox sweep keeps the source turn, this sweep deletes the memory row derived from it,
# and get_unenriched's anti-join — which asks only "is there a session_memory row for this
# inbox row" — then re-embeds it. Every cycle re-embeds AND re-digests the same
# session, so the cost is unbounded recurring summarizer spend and a duplicate episodic
# digest per tick, not merely churned storage. Before the exemption, an imported session gained
# one more digest on every cycle, while a live-captured session of the same age stopped
# correctly.
#
# Scoped to the verbatim tiers this clause already governs; derived rows (role
# summary/fact/procedure) are outside _SWEEPABLE entirely and were never at risk, so
# imported-derived MEMORY ends up at least as durable as the imported content it came from.
_IMPORTED_SOURCE = (
    select(MemoryCaptureTurn.id)
    .where(
        MemoryCaptureTurn.id == SessionMemory.sessionContentId,
        MemoryCaptureTurn.retentionExempt.is_(True),
    )
    .exists()
)


def _expiry_clause(cutoff_iso: str, grace_cutoff_iso: str | None, *, require_digest: bool = False):
    clause = and_(SessionMemory.ts < cutoff_iso, _SWEEPABLE, ~_IMPORTED_SOURCE)
    if (retention_hold := extensions.get_retention_hold()) is not None:
        # A top-level conjunct, so every arm below inherits the exemption. A hold that is NULL
        # for a row keeps the row, which is the safe direction for a delete.
        clause = and_(clause, ~retention_hold())
    if grace_cutoff_iso is not None:
        # Access grace: a memory recalled recently is demonstrably still useful
        # regardless of its creation date.
        clause = and_(
            clause,
            or_(
                SessionMemory.lastAccessedAt.is_(None),
                SessionMemory.lastAccessedAt < grace_cutoff_iso,
            ),
        )
    if require_digest:
        # Digest-gated expiry: with consolidation enabled, forgetting
        # must be COMPRESSION, never loss — a verbatim turn may only expire once a digest
        # actually COVERS it. That is two independent facts, and both are required:
        #
        #   consolidatedAt IS NOT NULL — consolidation consumed THIS row (stamped by
        #     promote_and_stamp / stamp_consolidated). has_digest keys only on
        #     (role='summary', userId, sessionId), with no ts bound, so on its own it
        #     marks a session's ENTIRE history eligible the moment one digest exists —
        #     including turns captured after it. A session that goes idle, is digested,
        #     then RESUMES under the same sessionId (the ordinary long-session pattern)
        #     therefore had every later turn deleted with nothing covering it.
        #   has_digest — consolidation actually produced a summary row for the session.
        #     promote_and_stamp stamps and promotes the source turns even when the digest
        #     text is EMPTY, so the stamp on its own would expire an episode that
        #     summarizes to nothing.
        #
        # A failed/backlogged summarizer thus pauses deletion for that session rather than
        # silently losing its content. Rows without a sessionId have no episode to digest
        # and expire normally, as do turns withheld from consolidation (see
        # _WITHHELD_FROM_CONSOLIDATION — no digest is ever coming for those). Neither
        # isLatest nor supersededBy is read: retiring a digest must not re-expose the
        # turns it already compressed.
        digest = aliased(SessionMemory)
        has_digest = (
            select(digest.id)
            .where(
                digest.role == "summary",
                digest.userId == SessionMemory.userId,
                digest.sessionId == SessionMemory.sessionId,
            )
            .exists()
        )
        clause = and_(
            clause,
            or_(
                SessionMemory.sessionId.is_(None),
                and_(SessionMemory.consolidatedAt.is_not(None), has_digest),
                _WITHHELD_FROM_CONSOLIDATION,
            ),
        )
    return clause


_ARCHIVE_COLUMNS = (
    SessionMemory.id,
    SessionMemory.sessionContentId,
    SessionMemory.userId,
    SessionMemory.sessionId,
    SessionMemory.project,
    SessionMemory.ts,
    SessionMemory.role,
    SessionMemory.tier,
    SessionMemory.content,
    SessionMemory.importance,
    SessionMemory.originClass,
    SessionMemory.sessionKind,
    SessionMemory.accessCount,
    SessionMemory.lastAccessedAt,
)
_ARCHIVE_INSERT_CHUNK = 500


def _archive_row(row: Any, *, archived_at: str, consents: bool) -> dict[str, Any]:
    """One ``session_memory_archive`` insert row. The text stays out unless the owner consents."""
    blob, codec, raw_bytes = compress_text(row.content) if consents else (None, None, None)
    return {
        "memoryId": row.id,
        "sessionContentId": row.sessionContentId,
        "userId": row.userId,
        "sessionId": row.sessionId,
        "project": row.project,
        "ts": row.ts,
        "role": row.role,
        "tier": row.tier,
        "contentZ": blob,
        "codec": codec,
        "rawBytes": raw_bytes,
        "importance": row.importance,
        "originClass": row.originClass,
        "sessionKind": row.sessionKind,
        "accessCount": row.accessCount,
        "lastAccessedAt": row.lastAccessedAt,
        "archivedAt": archived_at,
    }


def _archive_rows(
    chunk: Sequence[Any], archived_at: str, consenting: Collection[str]
) -> list[dict[str, Any]]:
    return [
        _archive_row(row, archived_at=archived_at, consents=row.userId in consenting)
        for row in chunk
    ]


async def _archive_deleted(session: AsyncSession, rows: Sequence[Any]) -> None:
    """Insert one archive row for each deleted memory in *rows*, in the caller's transaction.

    A failure raises, so the caller's transaction never commits the parent delete. Compression
    runs on a worker thread, one chunk at a time, so that the event loop stays free and the
    insert stays under the driver's bind-parameter limit.
    """
    consenting = await consenting_owners(session, {row.userId for row in rows})
    archived_at = clock.now_iso()
    for chunk in batched(rows, _ARCHIVE_INSERT_CHUNK):
        archive_rows = await asyncio.to_thread(_archive_rows, chunk, archived_at, consenting)
        await session.execute(insert(SessionMemoryArchive), archive_rows)


async def _delete_doomed_batch(
    session: AsyncSession, clause: ColumnElement[bool], limit: int, *, archive: bool
) -> int:
    """Delete at most *limit* SessionMemory rows that match *clause*, with their concept,
    chunk and entity-mention children. Return the SessionMemory rowcount. The caller commits.

    The ids are read once. The parent delete then applies *clause* again to those ids, so a memory
    that a recall or a retention hold protected after the read survives. The children go by the
    ids that the parent delete returned, never by the ids of the read. This schema has no foreign
    keys, so the parent can go first, and the caller commits all four deletes in one transaction.
    A subquery that each statement re-evaluated could pick a different slice, because the planner
    does not order the matches, and would strand children behind a memory row that a later
    statement skipped. The read has no ORDER BY on purpose: with no index on ``ts`` alone, a sort
    would rank every row of the table to return one batch.

    With *archive* the parent delete also returns the columns that the archive keeps. The archive
    rows are exactly the rows that this delete removed, so a held or recalled memory is neither
    archived nor deleted. The archive insert shares the transaction, and an error from it leaves
    the caller nothing to commit: no memory is deleted without its archive row.
    """
    ids = list((await session.scalars(select(SessionMemory.id).where(clause).limit(limit))).all())
    if not ids:
        return 0
    doomed_stmt = delete(SessionMemory).where(SessionMemory.id.in_(ids), clause)
    returning = _ARCHIVE_COLUMNS if archive else (SessionMemory.id,)
    if not (rows := (await session.execute(doomed_stmt.returning(*returning))).all()):
        return 0
    if archive:
        await _archive_deleted(session, rows)
    doomed = [row.id for row in rows]
    touched = await delete_memory_mentions(session, doomed)
    await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId.in_(doomed)))
    await session.execute(delete(SessionMemoryChunk).where(SessionMemoryChunk.memoryId.in_(doomed)))
    await reconcile_entities(session, touched)
    return len(doomed)


async def delete_old(
    session: AsyncSession,
    cutoff_iso: str,
    *,
    limit: int,
    grace_cutoff_iso: str | None = None,
    require_digest: bool = False,
    archive: bool = False,
) -> int:
    """Delete at most *limit* VERBATIM memory rows recorded before *cutoff_iso* (+ their
    memory_concept rows); return the SessionMemory rowcount. With *archive* each deleted row
    first goes to ``session_memory_archive`` in the same transaction.

    A caller that drains a backlog calls this once for each committed batch. See
    ``run_memory_sweep``.

    String-compares against `ts` (ISO-8601, lexically ordered). SQLite's FTS5
    sync triggers keep `session_memory_fts` consistent automatically.
    Derived and knowledge rows are never touched (see _SWEEPABLE); rows accessed
    since *grace_cutoff_iso* survive.
    """
    clause = _expiry_clause(cutoff_iso, grace_cutoff_iso, require_digest=require_digest)
    return await _delete_doomed_batch(session, clause, limit, archive=archive)


async def delete_by_project(session: AsyncSession, *, user_id: str, project: str) -> int:
    """Hard-delete this user's own memory rows for one project (+ their memory_concept and
    memory_entity_mention children, and their archive rows); return the SessionMemory rowcount.
    Caller commits.

    Strictly (userId, project)-scoped: never another user's rows, never another project's.
    A memory_entity row goes only when no mention and no relation names it. The delete leaves
    the memory_relation rows in place. The full-text index stays consistent with no explicit
    work: SQLite's session_memory_fts external-content DELETE trigger fires on the base-row
    delete and the Postgres content_tsv is a stored generated column. Child
    deletes run first on the doomed ids (portable subquery), mirroring delete_old. The archive
    delete runs after the parent delete. A sweep batch that deleted a memory but has not committed
    holds its row lock, and the archive row it inserted is invisible here. The parent delete waits
    for that commit, and the archive delete that follows sees the committed archive row.
    """
    clause = and_(SessionMemory.userId == user_id, SessionMemory.project == project)
    doomed_ids = select(SessionMemory.id).where(clause)
    await delete_runs_of_reports(session, user_id, doomed_ids)
    touched = await delete_memory_mentions(session, doomed_ids)
    await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId.in_(doomed_ids)))
    await session.execute(
        delete(SessionMemoryChunk).where(SessionMemoryChunk.memoryId.in_(doomed_ids))
    )
    result = await session.execute(delete(SessionMemory).where(clause))
    await session.execute(
        delete(SessionMemoryArchive).where(
            SessionMemoryArchive.userId == user_id, SessionMemoryArchive.project == project
        )
    )
    await reconcile_entities(session, touched)
    return cast(CursorResult[Any], result).rowcount or 0


async def delete_null_project(session: AsyncSession, *, user_id: str) -> int:
    """Hard-delete this user's own memory rows that have NO project (the "(none)" bucket) —
    plus their memory_concept + memory_entity_mention children and their archive rows; return
    the SessionMemory rowcount. Caller commits. Strictly (userId, project IS NULL)-scoped — never
    another user's rows, never a project-attributed row. FTS stays consistent automatically
    (SQLite external-content DELETE trigger / Postgres stored tsvector), mirroring
    delete_by_project.
    """
    clause = and_(SessionMemory.userId == user_id, SessionMemory.project.is_(None))
    doomed_ids = select(SessionMemory.id).where(clause)
    await delete_runs_of_reports(session, user_id, doomed_ids)
    touched = await delete_memory_mentions(session, doomed_ids)
    await session.execute(delete(MemoryConcept).where(MemoryConcept.memoryId.in_(doomed_ids)))
    await session.execute(
        delete(SessionMemoryChunk).where(SessionMemoryChunk.memoryId.in_(doomed_ids))
    )
    result = await session.execute(delete(SessionMemory).where(clause))
    await session.execute(
        delete(SessionMemoryArchive).where(
            SessionMemoryArchive.userId == user_id, SessionMemoryArchive.project.is_(None)
        )
    )
    await reconcile_entities(session, touched)
    return cast(CursorResult[Any], result).rowcount or 0


async def activity_cutoffs(
    session: AsyncSession, *, active_days: int
) -> list[tuple[str, str | None, str]]:
    """Per-(userId, project) retention cutoffs measured in ACTIVE days:
    for each scope, the timestamp floor of its *active_days*-th most
    recent day WITH captured activity. Days when nobody worked do not consume
    the retention window — a team returning from a 60-day pause finds its
    memory intact, because the clock only ticks on days the project was used.

    Returns (userId, project, cutoff_iso) triples; scopes with fewer than
    *active_days* distinct active days are omitted (nothing expires there yet).
    Day granularity = the ISO date prefix (UTC), matching the ts idiom.
    """
    day = func.substr(SessionMemory.ts, 1, 10)
    stmt = (
        select(SessionMemory.userId, SessionMemory.project, day.label("d"))
        .where(_SWEEPABLE)
        .group_by(SessionMemory.userId, SessionMemory.project, day)
    )
    rows = (await session.execute(stmt)).all()
    by_scope: dict[tuple[str, str | None], list[str]] = {}
    for user_id, project, d in rows:
        by_scope.setdefault((user_id, project), []).append(d)
    out: list[tuple[str, str | None, str]] = []
    for (user_id, project), days in by_scope.items():
        days.sort(reverse=True)
        if len(days) > active_days:
            # Everything BEFORE the Nth most recent active day expires.
            out.append((user_id, project, days[active_days - 1] + "T00:00:00.000Z"))
    return out


async def delete_expired_in_scope(
    session: AsyncSession,
    *,
    user_id: str,
    project: str | None,
    cutoff_iso: str,
    limit: int,
    grace_cutoff_iso: str | None = None,
    require_digest: bool = False,
    archive: bool = False,
) -> int:
    """Activity-relative retention sweep for ONE (userId, project) scope: delete at most *limit*
    verbatim rows older than *cutoff_iso*, a cutoff that ``activity_cutoffs`` computed.

    Dormant scopes are structurally untouched, because their cutoff never advances while nobody
    works. The caller owns the loop over scopes and over batches. Returns the rows deleted. The
    caller commits.
    """
    clause = and_(
        _expiry_clause(cutoff_iso, grace_cutoff_iso, require_digest=require_digest),
        SessionMemory.userId == user_id,
        SessionMemory.project == project
        if project is not None
        else SessionMemory.project.is_(None),
    )
    return await _delete_doomed_batch(session, clause, limit, archive=archive)


# --- agent-report source rows ---
# The pending set of agent-report source rows. The text of this predicate is the partial index
# in migration 0001_memory_baseline verbatim: change one and the other, or the scan stops
# hitting it.
_AGENT_REPORT_PENDING = and_(
    SessionMemory.tier == literal_column("'working'"),
    SessionMemory.sessionKind == literal_column("'subagent'"),
    SessionMemory.consolidatedAt.is_not(None),
    SessionMemory.agentReportAt.is_(None),
)


@dataclass(frozen=True, slots=True)
class AgentRunKey:
    session_id: str | None
    agent_id: str
    project: str | None
    oldest_ts: str
    newest_ts: str
    turn_count: int


async def pending_agent_runs(
    session: AsyncSession,
    *,
    user_id: str,
    idle_before: str,
    project: str | None = None,
    limit: int = 25,
    offset: int = 0,
    projects: Collection[str] | None = None,
    oldest_not_before: str | None = None,
    oldest_before: str | None = None,
) -> list[AgentRunKey]:
    """Pending run-units whose newest pending turn predates *idle_before*, oldest first.

    *projects* restricts to those exact project keys; *oldest_not_before* keeps only units whose
    oldest pending turn is at/after it, *oldest_before* only units whose oldest turn precedes it.

    A run-unit is ``(sessionId, agentId, project)``; a NULL ``sessionId`` is its own unit. A turn
    with no ``agentId``, and every turn of an imported sidechain (one constant id that cannot
    separate distinct runs), is not a run -- see ``unreconstructable_pending_ids``.
    """
    newest = func.max(SessionMemory.ts)
    stmt = (
        select(
            SessionMemory.sessionId,
            MemoryCaptureTurn.agentId,
            SessionMemory.project,
            func.min(SessionMemory.ts),
            newest,
            func.count(),
        )
        .join(MemoryCaptureTurn, MemoryCaptureTurn.id == SessionMemory.sessionContentId)
        .where(
            SessionMemory.userId == user_id,
            MemoryCaptureTurn.userId == user_id,
            _AGENT_REPORT_PENDING,
            MemoryCaptureTurn.agentId.is_not(None),
            MemoryCaptureTurn.agentId != IMPORTED_SIDECHAIN_AGENT_ID,
        )
        .group_by(SessionMemory.sessionId, MemoryCaptureTurn.agentId, SessionMemory.project)
        .having(newest < idle_before)
        .order_by(func.min(SessionMemory.ts), SessionMemory.sessionId, MemoryCaptureTurn.agentId)
        .limit(limit)
        .offset(offset)
    )
    if oldest_not_before is not None:
        stmt = stmt.having(func.min(SessionMemory.ts) >= oldest_not_before)
    if oldest_before is not None:
        stmt = stmt.having(func.min(SessionMemory.ts) < oldest_before)
    if project is not None:
        stmt = stmt.where(SessionMemory.project == project)
    if projects is not None:
        stmt = stmt.where(SessionMemory.project.in_(projects))
    return [
        AgentRunKey(row[0], cast(str, row[1]), row[2], row[3], row[4], row[5])
        for row in (await session.execute(stmt)).all()
    ]


async def pending_agent_projects(
    session: AsyncSession, *, user_id: str, limit: int = 200
) -> list[str]:
    """Distinct non-NULL projects holding pending agent-report source rows."""
    stmt = (
        select(SessionMemory.project)
        .where(
            SessionMemory.userId == user_id,
            _AGENT_REPORT_PENDING,
            SessionMemory.project.is_not(None),
        )
        .distinct()
        .order_by(SessionMemory.project)
        .limit(limit)
    )
    return [cast(str, p) for p in (await session.scalars(stmt)).all()]


async def agent_run_pending_ids(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    agent_id: str,
    project: str | None,
    limit: int,
) -> list[int]:
    """Ids (no content) of one run-unit's pending rows, oldest first, at most *limit*."""
    stmt = (
        select(SessionMemory.id)
        .join(MemoryCaptureTurn, MemoryCaptureTurn.id == SessionMemory.sessionContentId)
        .where(
            SessionMemory.userId == user_id,
            MemoryCaptureTurn.userId == user_id,
            SessionMemory.sessionId == session_id,
            MemoryCaptureTurn.agentId == agent_id,
            SessionMemory.project == project,
            _AGENT_REPORT_PENDING,
        )
        .order_by(SessionMemory.ts, SessionMemory.id)
        .limit(limit)
    )
    return list((await session.scalars(stmt)).all())


async def agent_run_ready(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    agent_id: str,
    project: str | None,
    idle_before: str,
) -> bool:
    """True iff the run has no unconsolidated working turn and no capture at/after *idle_before*."""
    unconsolidated = (
        select(SessionMemory.id)
        .join(MemoryCaptureTurn, MemoryCaptureTurn.id == SessionMemory.sessionContentId)
        .where(
            SessionMemory.userId == user_id,
            MemoryCaptureTurn.userId == user_id,
            SessionMemory.sessionId == session_id,
            MemoryCaptureTurn.agentId == agent_id,
            SessionMemory.project == project,
            SessionMemory.tier == literal_column("'working'"),
            SessionMemory.consolidatedAt.is_(None),
        )
        .exists()
    )
    recent = (
        select(MemoryCaptureTurn.id)
        .where(
            MemoryCaptureTurn.userId == user_id,
            MemoryCaptureTurn.sessionId == session_id,
            MemoryCaptureTurn.agentId == agent_id,
            MemoryCaptureTurn.project == project,
            MemoryCaptureTurn.ts >= idle_before,
        )
        .exists()
    )
    return not (await session.scalar(select(unconsolidated))) and not (
        await session.scalar(select(recent))
    )


async def agent_run_turns(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    agent_id: str,
    project: str | None,
    limit: int = 2000,
) -> list[dict[str, Any]]:
    stmt = (
        select(
            SessionMemory.id,
            SessionMemory.ts,
            SessionMemory.role,
            SessionMemory.content,
            SessionMemory.project,
            MemoryCaptureTurn.correlationId,
            MemoryCaptureTurn.toolUses,
        )
        .join(MemoryCaptureTurn, MemoryCaptureTurn.id == SessionMemory.sessionContentId)
        .where(
            SessionMemory.userId == user_id,
            MemoryCaptureTurn.userId == user_id,
            SessionMemory.sessionId == session_id,
            MemoryCaptureTurn.agentId == agent_id,
            SessionMemory.project == project,
            _AGENT_REPORT_PENDING,
        )
        .order_by(SessionMemory.ts, SessionMemory.id)
        .limit(limit)
    )
    return [dict(row._mapping) for row in (await session.execute(stmt)).all()]


def _assistant_turns_where(user_id: str, ids: Sequence[int]) -> ColumnElement[bool]:
    return and_(
        SessionMemory.userId == user_id,
        SessionMemory.id.in_(ids),
        SessionMemory.tier == literal_column("'working'"),
        SessionMemory.role == literal_column("'assistant'"),
    )


async def fetch_assistant_turns_by_ids(
    session: AsyncSession, *, user_id: str, ids: Sequence[int]
) -> list[dict[str, Any]]:
    """The user's working assistant turns among *ids*, with their full content, oldest first.

    An id that retention removed, that belongs to another user or that is not an assistant turn
    is absent from the result. The ids are bound `_ID_CHUNK` at a time.
    """
    columns = (
        SessionMemory.id,
        SessionMemory.ts,
        SessionMemory.role,
        SessionMemory.content,
        SessionMemory.project,
    )
    rows: list[dict[str, Any]] = []
    for chunk in batched(sorted(set(ids)), _ID_CHUNK):
        stmt = select(*columns).where(_assistant_turns_where(user_id, chunk))
        rows += [dict(row._mapping) for row in (await session.execute(stmt)).all()]
    return sorted(rows, key=lambda row: (row["ts"], row["id"]))


async def existing_assistant_turn_ids(
    session: AsyncSession, *, user_id: str, ids: Sequence[int]
) -> set[int]:
    """The ids among *ids* that are still working assistant turns of the user. Reads no text."""
    found: set[int] = set()
    for chunk in batched(sorted(set(ids)), _ID_CHUNK):
        stmt = select(SessionMemory.id).where(_assistant_turns_where(user_id, chunk))
        found.update((await session.scalars(stmt)).all())
    return found


async def turn_origin_classes(
    session: AsyncSession, *, user_id: str, ids: Sequence[int]
) -> frozenset[str | None]:
    """The origin classes of the user's working turns among *ids*, of every role. Reads no text."""
    found: set[str | None] = set()
    for chunk in batched(sorted(set(ids)), _ID_CHUNK):
        stmt = (
            select(SessionMemory.originClass)
            .where(
                SessionMemory.userId == user_id,
                SessionMemory.id.in_(chunk),
                SessionMemory.tier == literal_column("'working'"),
            )
            .distinct()
        )
        found.update((await session.scalars(stmt)).all())
    return frozenset(found)


def subagent_hidden_clause(user_id: str) -> ColumnElement[bool]:
    """The marker of a hidden row of the subagent turn-facts stage, for one user.

    A shadow or holdout run writes rows that carry this marker and that no reader may show.
    One predicate serves the page read and the delete check, so a count and a delete agree.
    A live row of the stage has ``isLatest = true`` and never matches. A live row that a later
    supersession closed has a ``supersededBy`` and never matches, so it stays visible like any
    other closed row. Nothing supersedes a hidden row, so ``supersededBy`` is NULL for every one of
    them. A live row that a retirement closed with no recorded successor does match, and a reader
    that applies this clause skips it. The partial index of revision
    ``0023_hidden_row_marker_index`` has the same predicate on its first four terms, and a
    guard test pins the two together.
    """
    return and_(SessionMemory.userId == user_id, *_hidden_marker_terms())


def _hidden_marker_terms() -> tuple[ColumnElement[bool], ...]:
    return (
        SessionMemory.originClass == literal_column("'agent'"),
        SessionMemory.sessionKind == literal_column("'subagent'"),
        SessionMemory.isLatest.is_(False),
        SessionMemory.supersededBy.is_(None),
        SessionMemory.tier.in_(("semantic", "procedural")),
    )


def _not_hidden_marker_orm() -> ColumnElement[bool]:
    """`not_subagent_hidden` for any owner list: the marker has no term about the owner."""
    return not_(func.coalesce(and_(*_hidden_marker_terms()), false()))


def not_subagent_hidden(user_id: str) -> ColumnElement[bool]:
    """The rows of *user_id* that a reader may show: every row that `subagent_hidden_clause` misses.

    A plain negation drops rows by mistake. ``originClass`` and ``sessionKind`` are nullable, and
    for a closed row with both NULL the marker evaluates to NULL, so ``NOT marker`` is NULL and
    the row would vanish. Every reader that shows rows without an ``isLatest`` filter must use
    this function and never ``~subagent_hidden_clause(...)``.
    """
    return not_(func.coalesce(subagent_hidden_clause(user_id), false()))


async def max_memory_id(session: AsyncSession) -> int:
    return (await session.scalar(select(func.max(SessionMemory.id)))) or 0


async def subagent_hidden_rows(
    session: AsyncSession, *, user_id: str, after_id: int, upto_id: int
) -> list[tuple[int, Any]]:
    """``(id, sourceIds)`` of the user's hidden rows with ``after_id < id <= upto_id``."""
    stmt = (
        select(SessionMemory.id, SessionMemory.sourceIds)
        .where(
            subagent_hidden_clause(user_id),
            SessionMemory.id > after_id,
            SessionMemory.id <= upto_id,
        )
        .order_by(SessionMemory.id)
    )
    return [(row[0], row[1]) for row in (await session.execute(stmt)).all()]


async def delete_subagent_hidden_rows(
    session: AsyncSession, *, user_id: str, ids: Sequence[int]
) -> int:
    """Delete the rows among *ids* that still carry the hidden marker, with their child rows.

    The marker is checked again inside the transaction, so an id that turned live is never
    deleted. Returns the row count. The caller commits.
    """
    deleted, touched = 0, set[tuple[str, int]]()
    for chunk in batched(ids, _ID_CHUNK):
        stmt = select(SessionMemory.id).where(
            SessionMemory.id.in_(chunk), subagent_hidden_clause(user_id)
        )
        if not (marked := list((await session.scalars(stmt)).all())):
            continue
        touched |= await delete_memory_mentions(session, marked)
        for child in (MemoryConcept, SessionMemoryChunk):
            await session.execute(delete(child).where(child.memoryId.in_(marked)))
        result = await session.execute(
            delete(SessionMemory).where(
                SessionMemory.id.in_(marked), subagent_hidden_clause(user_id)
            )
        )
        deleted += cast(CursorResult[Any], result).rowcount or 0
    await reconcile_entities(session, touched)
    return deleted


async def unreconstructable_pending_ids(
    session: AsyncSession, *, user_id: str, project: str | None = None, limit: int = 500
) -> list[int]:
    """Pending ids that can never form a run: no content row, no agent id, or an imported sidechain."""
    stmt = (
        select(SessionMemory.id)
        .outerjoin(MemoryCaptureTurn, MemoryCaptureTurn.id == SessionMemory.sessionContentId)
        .where(
            SessionMemory.userId == user_id,
            _AGENT_REPORT_PENDING,
            or_(
                MemoryCaptureTurn.id.is_(None),
                MemoryCaptureTurn.agentId.is_(None),
                MemoryCaptureTurn.agentId == IMPORTED_SIDECHAIN_AGENT_ID,
            ),
        )
        .order_by(SessionMemory.id)
        .limit(limit)
    )
    if project is not None:
        stmt = stmt.where(SessionMemory.project == project)
    return list((await session.scalars(stmt)).all())


async def count_pending_agent_turns(
    session: AsyncSession, *, user_id: str, project: str | None = None
) -> int:
    stmt = select(func.count()).where(SessionMemory.userId == user_id, _AGENT_REPORT_PENDING)
    if project is not None:
        stmt = stmt.where(SessionMemory.project == project)
    return (await session.scalar(stmt)) or 0


# agentReportAt sits in the pending-index predicate, so each stamp is a non-HOT update that
# maintains every index on the row (HNSW included) -- 51-500-id batches timed out against
# a 5 s statement budget. 25 ids keep one statement well inside it.
AGENT_REPORT_STAMP_SLICE: Final = 25


async def stamp_agent_report(
    session: AsyncSession, *, user_id: str, memory_ids: Sequence[int], stamp_iso: str
) -> int:
    """Stamp the still-pending rows among *memory_ids*; returns how many THIS call stamped.

    The ``agentReportAt IS NULL`` guard (inside the pending predicate) is what makes two
    concurrent stampers split the rows instead of both claiming them.

    The ids are sorted before slicing, so each statement touches its rows in ascending id order.
    That reduces lock-order conflicts between stampers. It does not guarantee a lock order,
    because the plan decides the order in which an UPDATE visits its rows.
    """
    stamped = 0
    ordered = sorted(memory_ids)
    for start in range(0, len(ordered), AGENT_REPORT_STAMP_SLICE):
        ids = ordered[start : start + AGENT_REPORT_STAMP_SLICE]
        result = await session.execute(
            update(SessionMemory)
            .where(
                SessionMemory.id.in_(ids), SessionMemory.userId == user_id, _AGENT_REPORT_PENDING
            )
            .values(agentReportAt=stamp_iso)
        )
        stamped += cast(CursorResult[Any], result).rowcount or 0
    return stamped
