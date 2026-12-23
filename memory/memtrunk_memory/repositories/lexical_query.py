"""The PostgreSQL statement of the lexical leg of recall, with its two opt-in caps.

``session_memory.lexical_search`` runs it. That module builds the SQL of the row filters and
passes it in, so this module does not import it.

``websearch_to_tsquery`` joins plain words with AND and reads the posting list of each word.
``ts_rank_cd`` reads the stored text vector of each matching row.

* ``memoryLexicalMaxTerms`` searches for the first words of the query only. Fewer words can only
  widen the match of plain words. The words are joined with AND, so quotes, ``or`` and a leading
  minus sign lose their meaning.
* ``memoryLexicalMaxRows`` ranks the newest matching rows only. Each row filter stays inside the
  inner query, so the cap can only remove rows.

With no cap, the statement and its parameters do not change.
"""

from __future__ import annotations

import re
from typing import Any, Final

from sqlalchemy import TextClause, text

from ..shared.fts_terms import STOP_WORDS, tokenize
from ..shared.recall_limits import lexical_max_rows, lexical_max_terms

# A phrase that the query excludes. Its words must not become words that the query asks for.
_EXCLUDED_PHRASE: Final = re.compile(r"""(?<!\S)[('`\[{]*-[('`\[{]*"[^"]*"?""")
_EDGE_PUNCTUATION: Final = ".,;:!?()[]{}'`"
# PostgreSQL drops these two as well. A query cut down to them would match nothing.
_STOP_WORDS: Final = STOP_WORDS | {"just", "now"}


def _first_words(query: str, max_terms: int) -> str:
    """The first *max_terms* distinct words of *query* that are not stop words, or the first words
    when each one is a stop word.

    A word keeps its text, so PostgreSQL reads it as it does in the full query. An excluded word
    is left out. A query with no other word comes back unchanged.
    """
    spaced = _EXCLUDED_PHRASE.sub(" ", query.lower()).replace('"', " ")
    # Strip first. A minus sign that a quote or a bracket hides would else exclude the word.
    stripped = (word.strip(_EDGE_PUNCTUATION) for word in spaced.split())
    words = dict.fromkeys(word for word in stripped if not word.startswith("-"))
    tokens = {word: tokenize(word) for word in words}
    searchable = [word for word, parts in tokens.items() if parts]
    content = [word for word in searchable if not _STOP_WORDS.issuperset(tokens[word])]
    return " ".join((content or searchable)[:max_terms]) or query


def lexical_statement(
    query: str, *, limit: int, ownership: str, filters: str
) -> tuple[TextClause, dict[str, Any]]:
    """The statement and the parameters of its own. The caller adds the parameters of *ownership*
    and *filters*."""
    if (max_terms := lexical_max_terms()) > 0:
        query = _first_words(query, max_terms)
    params: dict[str, Any] = {"q": query, "limit": limit}
    # Each statement keeps SELECT and the table name in one literal. The test that lists each
    # reader of the table finds a statement that way.
    if (max_rows := lexical_max_rows()) <= 0:
        return text(
            "SELECT id, ts_rank_cd(content_tsv, websearch_to_tsquery('english', :q)) AS rank "
            f"FROM session_memory WHERE {ownership} "
            "AND content_tsv @@ websearch_to_tsquery('english', :q)"
            f"{filters} "
            "ORDER BY rank DESC LIMIT :limit"
        ), params
    # A cap below the search limit must not cut the result of the leg.
    params["max_rows"] = max(max_rows, limit)
    return text(
        "SELECT id, ts_rank_cd(content_tsv, websearch_to_tsquery('english', :q)) AS rank "
        "FROM (SELECT id, content_tsv "
        f"FROM session_memory WHERE {ownership} "
        "AND content_tsv @@ websearch_to_tsquery('english', :q)"
        f"{filters} "
        "ORDER BY id DESC LIMIT :max_rows) AS newest "
        "ORDER BY rank DESC LIMIT :limit"
    ), params
