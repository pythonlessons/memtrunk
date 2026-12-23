"""The statement builders of the dense (vector) searches on ``session_memory``."""

from __future__ import annotations

from .sql_filters import (
    _SEMANTIC_PROCEDURAL_TIERS,
    _age_exclusion_sql,
    _and_not_hidden_sql,
    _ownership_clause,
    _project_sql,
    _role_sql,
    _tier_sql,
)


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


def _scan_order_exprs(dim: int, exact: bool) -> tuple[str, str]:
    """(full-precision query vector, ORDER BY expression of the candidate scan).

    *exact* orders by the full-precision distance. No vector index has that operator class, so
    PostgreSQL filters the rows through a btree index and sorts them.
    """
    qvec_cast, half_col, half_qvec = _half_precision_scan_exprs(dim)
    return qvec_cast, f"embedding <=> {qvec_cast}" if exact else f"{half_col} <=> {half_qvec}"


def _build_dense_search_sql(
    dim: int,
    tier_filter: list[str] | None,
    project: str | list[str] | None,
    *,
    user_id: str | list[str],
    role_filter: list[str] | None = None,
    subagent_working_before: str | None = None,
    digested_raw_before: str | None = None,
    exact: bool = False,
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

    *exact* changes only the order of the candidate scan (``_scan_order_exprs``).
    """
    qvec_cast, order_expr = _scan_order_exprs(dim, exact)
    return (
        f"WITH ann AS MATERIALIZED (SELECT id, embedding "
        f"FROM session_memory WHERE {_ownership_clause(user_id)} AND embedding IS NOT NULL "
        f'AND "embeddingModel" = :emb_model'
        f"{_tier_sql(tier_filter)}{_project_sql(project)}{_role_sql(role_filter)}"
        f"{_age_exclusion_sql(subagent_working_before, digested_raw_before)}"
        f"{_and_not_hidden_sql()} "
        f"ORDER BY {order_expr} ASC LIMIT :limit) "
        f"SELECT id, 1 - (embedding <=> {qvec_cast}) AS similarity FROM ann "
        f"ORDER BY embedding <=> {qvec_cast} ASC"
    )


def _build_nearest_semantic_facts_sql(
    dim: int,
    tier_filter: list[str] | None,
    project: str | list[str] | None,
    *,
    user_id: str,
    exact: bool = False,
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
    ``ix_session_memory_embedding_hnsw_half`` (migration ``0011_halfvec_parent_hnsw``). For the
    default tiers, or a subset of them, the partial index ``ix_session_memory_facts_hnsw_half``
    (migration ``0025_facts_hnsw_index``) serves it too. PostgreSQL uses a partial index only when
    the statement implies its predicate, so ``"isLatest" IS TRUE`` and the tier names are literals.
    *exact* orders the scan by the full-precision distance (``_scan_order_exprs``). The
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
    qvec_cast, order_expr = _scan_order_exprs(dim, exact)
    cols = (
        'id, content, tier, "knowledgeType", confidence, reinforcements, '
        '"sourceIds", importance, ts, project'
    )
    return (
        f"WITH ann AS MATERIALIZED (SELECT {cols}, embedding "
        f"FROM session_memory WHERE {_ownership_clause(user_id)} AND embedding IS NOT NULL "
        f'AND "embeddingModel" = :emb_model AND "isLatest" IS TRUE'
        f"{_tier_sql(tier_filter)}{_project_sql(project)} "
        f"ORDER BY {order_expr} ASC LIMIT :limit), "
        f"nearest AS MATERIALIZED (SELECT {cols}, embedding <=> {qvec_cast} AS distance FROM ann) "
        f"SELECT {cols}, 1 - distance AS similarity FROM nearest "
        f"WHERE 1 - distance >= :min_similarity ORDER BY distance ASC"
    )


def _build_top_known_facts_sql(
    dim: int, project: str | list[str] | None, *, user_id: str, exact: bool = False
) -> str:
    """`_build_nearest_semantic_facts_sql` narrowed to the exact 3 columns the
    digest prompt's `<known_facts>` block needs — no id, no similarity, no embedding:
    nothing beyond what the adjudicator is meant to see leaves this query.

    The ordered scan runs in a MATERIALIZED ``ann`` CTE over the half-precision
    expression ``embedding::halfvec(dim)``, served by the expression HNSW index
    ``ix_session_memory_embedding_hnsw_half`` (migration ``0011_halfvec_parent_hnsw``). The
    statement implies the predicate of the partial index ``ix_session_memory_facts_hnsw_half``
    (migration ``0025_facts_hnsw_index``), which is smaller. *exact* orders the scan by the
    full-precision distance (``_scan_order_exprs``). The
    outer query orders the candidates by the full-precision distance.
    """
    qvec_cast, order_expr = _scan_order_exprs(dim, exact)
    return (
        f'WITH ann AS MATERIALIZED (SELECT content, tier, "knowledgeType", embedding '
        f"FROM session_memory WHERE {_ownership_clause(user_id)} AND embedding IS NOT NULL "
        f'AND "embeddingModel" = :emb_model AND "isLatest" IS TRUE'
        f"{_tier_sql(list(_SEMANTIC_PROCEDURAL_TIERS))}{_project_sql(project)} "
        f"ORDER BY {order_expr} ASC LIMIT :limit) "
        f'SELECT content, tier, "knowledgeType" FROM ann '
        f"ORDER BY embedding <=> {qvec_cast} ASC"
    )
