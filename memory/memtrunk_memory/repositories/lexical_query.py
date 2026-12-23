"""The PostgreSQL statement of the lexical leg of recall.

``session_memory.lexical_search`` runs it. That module builds the SQL of the row filters and
passes it in, so this module does not import it.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import TextClause, text


def lexical_statement(
    query: str, *, limit: int, ownership: str, filters: str
) -> tuple[TextClause, dict[str, Any]]:
    """The statement and the parameters of its own. The caller adds the parameters of *ownership*
    and *filters*."""
    stmt = text(
        "SELECT id, ts_rank_cd(content_tsv, websearch_to_tsquery('english', :q)) AS rank "
        f"FROM session_memory WHERE {ownership} "
        "AND content_tsv @@ websearch_to_tsquery('english', :q)"
        f"{filters} "
        "ORDER BY rank DESC LIMIT :limit"
    )
    return stmt, {"q": query, "limit": limit}
