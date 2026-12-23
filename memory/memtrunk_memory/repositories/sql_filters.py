"""The raw SQL filter fragments of the ``session_memory`` queries.

``session_memory`` and ``dense_query`` build their statements from these fragments. The ORM twins
of the fragments stay in ``session_memory``.
"""

from __future__ import annotations

from typing import Final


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


_SEMANTIC_PROCEDURAL_TIERS: Final = ("semantic", "procedural")


def _durable_knowledge_sql(alias: str = "") -> str:
    """Raw-SQL twin of _durable_knowledge_orm. Tier values are interpolated literally
    but only ever from constants of this module, never from user input (as in _tier_sql)."""
    tiers = ",".join(f"'{tier}'" for tier in _SEMANTIC_PROCEDURAL_TIERS)
    typed = f"{alias}\"knowledgeType\" IS NOT NULL AND {alias}tier != 'agent_reported'"
    return f"{alias}tier IN ({tiers}) OR ({typed})"


def _own_project_sql(project: str | list[str], *, alias: str = "") -> str:
    """The condition on the project keys of the request. An empty list means the NULL project."""
    col = f"{alias}project"
    if isinstance(project, str):
        return f"{col} = :project"
    if project:
        return f"{col} IN (" + ", ".join(f":project_{i}" for i in range(len(project))) + ")"
    return f"{col} IS NULL"


def _project_sql(project: str | list[str] | None, *, alias: str = "") -> str:
    """Raw-SQL twin of _project_orm (bound params from _project_sql_params)."""
    if project is None:
        return ""
    own = _own_project_sql(project, alias=alias)
    if not isinstance(project, str) and not project:
        return f" AND {own}"
    return f" AND ({own} OR ({alias}project IS NULL AND ({_durable_knowledge_sql(alias)})))"


def _project_sql_params(project: str | list[str] | None) -> dict[str, str]:
    """Bound-param dict matching _project_sql's (and _chunk_project_sql's) placeholders."""
    if project is None:
        return {}
    if isinstance(project, str):
        return {"project": project}
    return {f"project_{i}": value for i, value in enumerate(project)}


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
