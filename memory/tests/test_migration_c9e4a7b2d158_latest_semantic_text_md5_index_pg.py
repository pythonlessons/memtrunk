"""Live-PostgreSQL proof of revision c9e4a7b2d158 and of the read that it serves.

Runs ONLY against a live Postgres bed, skipped unless MEMTRUNK_TEST_PG_DIRECT_URL is set (the
switch of test_migration_revisions_pg.py, whose ``bed`` fixture and helpers this module reuses).

* The revision builds one valid partial index, recovers from an INVALID leftover, and drops it on
  downgrade.
* The real read of ``get_semantic_facts`` with ``texts=`` plans on that index, in the bound form
  and in the literal form. A statement without ``lower`` cannot, which is the negative control.
* A row above the btree limit inserts, because the index holds an md5 of the text.
* For every script and for the special characters, the targeted read returns the same rows as the
  full read filtered in Python.
"""

# ruff: noqa: F811 -- the imported fixtures are requested by name
from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Any

import asyncpg
import pytest
from sqlalchemy import event, select
from sqlalchemy.exc import DBAPIError

from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.repositories.session_memory import get_semantic_facts, insert_memories
from memtrunk_memory.shared.platform import engine as db_engine
from tests.test_migration_revisions_pg import (  # noqa: F401 (fixtures)
    _dsn,
    _execute,
    _fetch,
    _migrate,
    _version,
    bed,
    pytestmark,
    template,
)
from tests.test_nearest_semantic_facts_pg import (  # noqa: F401 (fixtures)
    migrated_url,
    pg_sessionmaker,
    user_id,
)

_REVISION = "c9e4a7b2d158"
_PARENT = "0021_drop_mention_entityid_index"
_INDEX = "ix_session_memory_latest_semantic_text_md5"
_TS = "2026-07-11T00:00:00.000Z"
_BIG_ROW_CHUNKS = 250

_STATE_SQL = (
    "SELECT i.indisvalid, i.indisready, pg_get_indexdef(i.indexrelid) "
    "FROM pg_index i WHERE i.indexrelid = to_regclass($1)"
)


def _state(url: str) -> list[tuple[bool, bool, str]]:
    return [tuple(row) for row in _fetch(url, _STATE_SQL, _INDEX)]  # type: ignore[misc]


def test_the_revision_builds_one_valid_partial_index_on_the_user_and_the_text_digest(bed) -> None:
    _migrate(bed, "upgrade", _PARENT)
    assert _state(bed) == []

    _migrate(bed, "upgrade", _REVISION)

    ((valid, ready, definition),) = _state(bed)
    assert (valid, ready) == (True, True)
    assert definition.split(" ON public.")[1] == (
        "session_memory USING btree "
        f"(\"userId\", md5(lower(btrim(content, '{repo._python_whitespace()}'::text)))) "
        "WHERE (((tier)::text = 'semantic'::text) AND (\"isLatest\" IS TRUE))"
    )
    assert _version(bed) == _REVISION


def test_the_downgrade_drops_the_index_and_a_second_upgrade_builds_it_again(bed) -> None:
    _migrate(bed, "upgrade", _REVISION)

    _migrate(bed, "downgrade", _PARENT)
    assert _state(bed) == []
    assert _version(bed) == _PARENT

    _migrate(bed, "upgrade", _REVISION)
    assert [row[:2] for row in _state(bed)] == [(True, True)]


async def test_the_revision_recovers_from_an_invalid_leftover_of_a_failed_build(bed) -> None:
    """A build that waits on an older write transaction past ``lock_timeout`` fails and leaves an
    INVALID index. The next upgrade drops it and builds a valid one."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _PARENT)
    writer, builder = await asyncio.gather(*(asyncpg.connect(**_dsn(bed)) for _ in range(2)))
    try:
        transaction = writer.transaction()
        await transaction.start()
        await writer.execute(
            'INSERT INTO session_memory ("userId", ts, role, content, "enrichedAt", tier) '
            "VALUES ('u1', '2026-01-01T00:00:00Z', 'user', 'x', '2026-01-01T00:00:00Z', 'working')"
        )
        await builder.execute("SET lock_timeout = '300ms'")
        with pytest.raises(asyncpg.LockNotAvailableError):
            await builder.execute(
                f'CREATE INDEX CONCURRENTLY {_INDEX} ON session_memory ("userId")'
            )
        await transaction.rollback()
    finally:
        await asyncio.gather(writer.close(), builder.close())
    assert [row[:2] for row in await asyncio.to_thread(_state, bed)][0][0] is False

    await asyncio.to_thread(_migrate, bed, "upgrade", _REVISION)

    ((valid, ready, definition),) = await asyncio.to_thread(_state, bed)
    assert (valid, ready) == (True, True)
    assert "md5(lower(btrim(content" in definition


async def test_negative_control_without_the_leftover_drop_the_invalid_index_stays(bed) -> None:
    """The recovery test above fails when the revision no longer drops a leftover."""
    await asyncio.to_thread(_migrate, bed, "upgrade", _PARENT)
    await asyncio.to_thread(
        _execute, bed, f'CREATE INDEX {_INDEX} ON session_memory ("userId") WHERE false'
    )
    await asyncio.to_thread(
        _execute,
        bed,
        f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = '{_INDEX}'::regclass",
    )

    await asyncio.to_thread(_migrate, bed, "upgrade", _REVISION)

    ((valid, _ready, definition),) = await asyncio.to_thread(_state, bed)
    assert valid is True
    assert "WHERE false" not in definition


async def _read(sm: Any, user: str, texts: list[str] | None) -> tuple[list[dict], list[tuple]]:
    """The rows and the SELECTs of the real ``get_semantic_facts`` (None reads in full)."""
    sent: list[tuple[str, tuple[Any, ...]]] = []
    sync_engine = db_engine.get_memory_engine().sync_engine

    def hook(conn, cursor, statement, parameters, context, executemany) -> None:  # noqa: ANN001
        if statement.lstrip().upper().startswith("SELECT") and "FROM session_memory" in statement:
            sent.append((statement, tuple(parameters)))

    event.listen(sync_engine, "before_cursor_execute", hook)
    try:
        rows = await get_semantic_facts(sm, user_id=user, texts=texts)
    finally:
        event.remove(sync_engine, "before_cursor_execute", hook)
    return rows, sent


def _sorted(rows: list[dict]) -> list[tuple[int, str]]:
    return sorted((row["id"], row["content"]) for row in rows)


async def _full_filtered(sm: Any, user: str, texts: list[str]) -> list[tuple[int, str]]:
    keys = {repo._text_key(text) for text in texts}
    full, _sent = await _read(sm, user, None)
    return _sorted([row for row in full if repo._text_key(row["content"]) in keys])


async def _seed(sm: Any, user: str, contents: list[str]) -> None:
    rows = [
        {
            "sessionContentId": n,
            "userId": user,
            "sessionId": None,
            "ts": _TS,
            "role": "fact",
            "content": content,
            "embedding": None,
            "importance": 0.5,
            "concepts": None,
            "enrichedAt": _TS,
            "tier": "semantic",
            "confidence": 0.6,
            "sourceIds": [1],
        }
        for n, content in enumerate(contents, 1)
    ]
    async with sm() as session:
        await insert_memories(session, rows)
        await session.commit()


async def _plan(url: str, statement: str, params: tuple[Any, ...] | None) -> str:
    """The plan of *statement*. Bound parameters run through PREPARE and EXECUTE, so the planner
    sees the values as constants, as in the first executions of a prepared statement."""
    connection = await asyncpg.connect(**_dsn(url))
    try:
        await connection.execute("SET enable_seqscan = off")
        if params is None:
            explain = f"EXPLAIN (COSTS OFF) {statement}"
        else:
            await connection.execute(f"PREPARE q AS {statement}")
            explain = f"EXPLAIN (COSTS OFF) EXECUTE q({', '.join(map(_sql_literal, params))})"
        return "\n".join(row[0] for row in await connection.fetch(explain))
    finally:
        await connection.close()


def _index_cond(plan: str) -> str:
    """The text of the first ``Index Cond`` of *plan*.

    The trim string holds control characters, so a condition can span several lines."""
    match = re.search(r"Index Cond: (.*?)(?:\n\s*(?:Filter|InitPlan|->)|\Z)", plan, re.S)
    assert match, plan
    return match.group(1)


def _sql_literal(value: Any) -> str:
    if isinstance(value, list):
        return "ARRAY[" + ", ".join(_sql_literal(item) for item in value) + "]::text[]"
    return "'" + str(value).replace("'", "''") + "'"


def _inline(statement: str, params: tuple[Any, ...]) -> str:
    """*statement* with every bound parameter written as a literal (the literal form)."""
    out = statement
    for number in range(len(params), 0, -1):
        out = re.sub(rf"\${number}(?!\d)", lambda _m, n=number: _sql_literal(params[n - 1]), out)
    return out


@pytest.fixture(scope="module")
def filled_url(migrated_url: str) -> str:
    """The migrated bed with 60,000 analysed filler rows, so the planner weighs the indexes.

    On an empty table the planner prefers any index with the right leading column."""
    _execute(
        migrated_url,
        'INSERT INTO session_memory ("userId", "sessionId", ts, role, content, importance, '
        '"enrichedAt", tier, "isLatest", project) '
        "SELECT 'filler-' || (k % 50), 's', '2026-12-01T00:00:00Z', 'fact', "
        "md5(k::text) || ' ' || md5((k + 1)::text), 0.5, '', 'semantic', true, 'p' "
        "FROM generate_series(1, 60000) k",
    )
    _execute(migrated_url, "ANALYZE session_memory")
    return migrated_url


def _weigh_user(url: str, user: str) -> None:
    """Give *user* 3,000 analysed rows, so the planner expects many rows for the user alone."""
    _execute(
        url,
        'INSERT INTO session_memory ("userId", "sessionId", ts, role, content, importance, '
        '"enrichedAt", tier, "isLatest", project) '
        "SELECT $1::text, 's', '2026-12-01T00:00:00Z', 'fact', md5(k::text || $1::text), 0.5, '', "
        "'semantic', true, 'p' FROM generate_series(1, 3000) k",
        user,
    )
    _execute(url, "ANALYZE session_memory")


_FACTS = [f"fact number {n} {hashlib.md5(str(n).encode()).hexdigest()}" for n in range(1, 40)]


async def test_the_real_read_plans_on_the_text_index_in_the_bound_and_the_literal_form(
    pg_sessionmaker, user_id, filled_url
) -> None:
    await _seed(pg_sessionmaker, user_id, _FACTS)
    _weigh_user(filled_url, user_id)
    _rows, sent = await _read(pg_sessionmaker, user_id, [_FACTS[6].upper()])
    ((statement, params),) = sent

    for plan in (
        await _plan(filled_url, statement, params),
        await _plan(filled_url, _inline(statement, params), None),
    ):
        assert _INDEX in plan
        assert "md5(lower(btrim(content" in _index_cond(plan)


async def test_negative_control_a_statement_without_lower_cannot_use_the_digest_as_an_index_condition(
    pg_sessionmaker, user_id, filled_url
) -> None:
    await _seed(pg_sessionmaker, user_id, _FACTS)
    _weigh_user(filled_url, user_id)
    _rows, sent = await _read(pg_sessionmaker, user_id, [_FACTS[6]])
    ((statement, params),) = sent

    changed = re.sub(r"md5\(lower\((btrim\([^()]*\))\)\)", r"md5(\1)", statement)
    assert changed != statement

    plan = await _plan(filled_url, changed, params)
    assert "md5(" not in _index_cond(plan)


async def test_a_row_above_the_btree_limit_inserts_with_the_md5_index_only(
    pg_sessionmaker, user_id, migrated_url
) -> None:
    await _execute_async(
        migrated_url,
        'INSERT INTO session_memory ("userId", "sessionId", ts, role, content, importance, '
        "\"enrichedAt\", tier, \"isLatest\") SELECT $1, 's', '2026-12-11T00:00:00Z', "
        "'assistant', string_agg(md5(g::text || 'x'), ''), 0.5, '', 'semantic', true "
        f"FROM generate_series(1, {_BIG_ROW_CHUNKS}) g",
        user_id,
    )
    rows, _sent = await _read(pg_sessionmaker, user_id, None)
    assert [len(row["content"]) for row in rows] == [_BIG_ROW_CHUNKS * 32]

    with pytest.raises(DBAPIError, match="index row size"):
        await _execute_async(
            migrated_url,
            'CREATE INDEX ix_control_text ON session_memory ("userId", lower(content)) '
            "WHERE tier = 'semantic' AND \"isLatest\" IS TRUE",
        )


async def _execute_async(url: str, sql: str, *args: Any) -> None:
    connection = await asyncpg.connect(**_dsn(url))
    try:
        await connection.execute(sql, *args)
    except asyncpg.PostgresError as exc:
        raise DBAPIError(sql, None, exc) from exc
    finally:
        await connection.close()


_SAMPLES = {
    "ascii": ("Deploys go out on Tuesday", "DEPLOYS GO OUT ON TUESDAY"),
    "accented-latin": ("Café déjà vu", "CAFÉ DÉJÀ VU"),
    "lithuanian": ("Šiandien diegiame į produkciją", "ŠIANDIEN DIEGIAME Į PRODUKCIJĄ"),
    "czech": ("Příliš žluťoučký kůň", "PŘÍLIŠ ŽLUŤOUČKÝ KŮŇ"),
    "greek": ("καλημέρα κόσμε", "ΚΑΛΗΜΈΡΑ ΚΌΣΜΕ"),
    "cyrillic": ("привет мир", "ПРИВЕТ МИР"),
}
_SHARP_S = ("Straße rules apply", "Strasse rules apply")


@pytest.mark.parametrize("pair", list(_SAMPLES.values()), ids=list(_SAMPLES))
async def test_a_claim_in_any_script_takes_the_index_path_and_equals_the_full_read(
    pg_sessionmaker, user_id, filled_url, pair
) -> None:
    await _seed(
        pg_sessionmaker,
        user_id,
        [*_FACTS, *(text for samples in (*_SAMPLES.values(), _SHARP_S) for text in samples)],
    )
    _weigh_user(filled_url, user_id)

    for claim in pair:
        rows, sent = await _read(pg_sessionmaker, user_id, [claim])
        ((statement, params),) = sent

        assert _sorted(rows) == await _full_filtered(pg_sessionmaker, user_id, [claim])
        assert sorted(content for _id, content in _sorted(rows)) == sorted(pair)
        assert "unnest(" in statement
        assert "md5(lower(btrim(content" in _index_cond(await _plan(filled_url, statement, params))


_PADDED_CLAIM = "\t\u00a0Deploys go out on tuesday\u3000\n"


async def test_a_padded_claim_finds_the_unpadded_stored_row_on_the_index_path(
    pg_sessionmaker, user_id
) -> None:
    """The claim side trims the same characters as ``strip()``, so padding cannot hide a row."""
    stored = ["deploys go out on tuesday", f" {_PADDED_CLAIM} ", "an unrelated fact"]
    await _seed(pg_sessionmaker, user_id, [*_FACTS, *stored])

    rows, sent = await _read(pg_sessionmaker, user_id, [_PADDED_CLAIM])

    assert "unnest(" in sent[-1][0]
    assert _sorted(rows) == await _full_filtered(pg_sessionmaker, user_id, [_PADDED_CLAIM])
    assert sorted(row["content"] for row in rows) == sorted(stored[:2])


async def test_a_sharp_s_claim_reads_in_full_and_matches_both_spellings(
    pg_sessionmaker, user_id
) -> None:
    await _seed(pg_sessionmaker, user_id, [*_FACTS, *_SHARP_S])

    rows, sent = await _read(pg_sessionmaker, user_id, [_SHARP_S[0]])

    assert sorted(row["content"] for row in rows) == sorted(_SHARP_S)
    assert "unnest(" not in sent[-1][0]
    assert _sorted(rows) == await _full_filtered(pg_sessionmaker, user_id, [_SHARP_S[0]])


async def test_a_batch_with_one_special_claim_reads_in_full_with_the_same_rows(
    pg_sessionmaker, user_id
) -> None:
    await _seed(pg_sessionmaker, user_id, [*_FACTS, *_SAMPLES["accented-latin"], *_SHARP_S])
    claims = [_SAMPLES["accented-latin"][0], _SHARP_S[0], "no match at all"]

    rows, sent = await _read(pg_sessionmaker, user_id, claims)

    assert "unnest(" not in sent[-1][0]
    assert _sorted(rows) == await _full_filtered(pg_sessionmaker, user_id, claims)
    assert len(rows) == 4


_DOTTED_CAPITAL_I = "İstanbul"
_DOTTED_NFD = "i̇stanbul"
_NEWER_LETTER_PAIR = ("ɤ rules apply", "Ɤ rules apply")


async def test_the_sql_filter_returns_a_false_positive_that_only_the_python_check_removes(
    pg_sessionmaker, user_id
) -> None:
    """PostgreSQL lowers U+0130 to "i" and Python casefolds it to "i" + U+0307."""
    await _seed(pg_sessionmaker, user_id, [_DOTTED_CAPITAL_I, _DOTTED_NFD])
    candidate_filter = repo._text_candidate_filter(["istanbul"], "postgresql")
    assert candidate_filter is not None
    raw = (
        select(repo.SessionMemory.content)
        .where(
            repo.SessionMemory.userId == user_id,
            repo.SessionMemory.tier == "semantic",
            repo.SessionMemory.isLatest.is_(True),
            candidate_filter,
        )
        .order_by(repo.SessionMemory.id)
    )
    async with pg_sessionmaker() as session:
        raw_contents = [row.content for row in (await session.execute(raw)).all()]

    rows, sent = await _read(pg_sessionmaker, user_id, ["istanbul"])

    assert raw_contents == [_DOTTED_CAPITAL_I]
    assert repo._text_key(_DOTTED_CAPITAL_I) != "istanbul"
    assert rows == [] and "unnest(" in sent[-1][0]


async def test_a_stored_dotted_capital_i_is_missed_by_a_claim_spelled_without_it(
    pg_sessionmaker, user_id
) -> None:
    """The documented residual: the claim has no special character, the stored row has one."""
    await _seed(pg_sessionmaker, user_id, [_DOTTED_CAPITAL_I, _DOTTED_NFD])

    rows, sent = await _read(pg_sessionmaker, user_id, [_DOTTED_NFD])

    assert "unnest(" in sent[-1][0]
    assert [row["content"] for row in rows] == [_DOTTED_NFD]
    full = await _full_filtered(pg_sessionmaker, user_id, [_DOTTED_NFD])
    assert sorted(content for _id, content in full) == sorted([_DOTTED_CAPITAL_I, _DOTTED_NFD])


@pytest.mark.parametrize(
    "claim",
    [_DOTTED_CAPITAL_I, _NEWER_LETTER_PAIR[1]],
    ids=["capital-i-with-dot", "newer-letter-a7cb"],
)
async def test_a_claim_with_a_postgresql_lower_divergence_reads_in_full_with_the_reference_rows(
    pg_sessionmaker, user_id, claim
) -> None:
    contents = [_DOTTED_CAPITAL_I, _DOTTED_NFD, *_NEWER_LETTER_PAIR]
    await _seed(pg_sessionmaker, user_id, contents)

    rows, sent = await _read(pg_sessionmaker, user_id, [claim])

    assert "unnest(" not in sent[-1][0]
    assert _sorted(rows) == await _full_filtered(pg_sessionmaker, user_id, [claim])
    expected = [content for content in contents if repo._text_key(content) == repo._text_key(claim)]
    assert expected
    assert sorted(row["content"] for row in rows) == sorted(expected)


async def test_a_batch_of_many_claims_keeps_one_statement_shape(pg_sessionmaker, user_id) -> None:
    await _seed(pg_sessionmaker, user_id, _FACTS)

    small_rows, small_sent = await _read(pg_sessionmaker, user_id, _FACTS[6:8])
    large_rows, large_sent = await _read(pg_sessionmaker, user_id, _FACTS)

    assert len(small_rows) == 2 and len(large_rows) == len(_FACTS)
    assert small_sent[-1][0] == large_sent[-1][0]


async def test_postgresql_lower_equals_python_lower_outside_the_special_set(migrated_url) -> None:
    """The pre-filter assumes the database ``lower`` folds as Python ``lower`` for every character
    outside `_casefold_special_chars`. A character that breaks this goes into
    `_POSTGRES_LOWER_DIVERGENCES`. A Python release with newer case tables than the server can
    list more characters, and CI runs Python 3.12 to 3.14."""
    connection = await asyncpg.connect(**_dsn(migrated_url))
    try:
        rows = await connection.fetch(
            "SELECT n, lower(chr(n)) AS lowered FROM generate_series(1, 1114111) AS n "
            "WHERE n NOT BETWEEN 55296 AND 57343 AND lower(chr(n)) <> chr(n)"
        )
    finally:
        await connection.close()
    server = {row["n"]: row["lowered"] for row in rows}
    python = {n: char.lower() for n in range(1, 0x110000) if (char := chr(n)).lower() != char}
    special = {ord(char) for char in repo._casefold_special_chars()}

    diverging = sorted(
        n for n in server.keys() | python.keys() if server.get(n, chr(n)) != python.get(n, chr(n))
    )
    unlisted = [n for n in diverging if n not in special]

    assert not unlisted, (
        "PostgreSQL lower() and Python lower() differ outside _casefold_special_chars() for "
        f"{[f'U+{n:04X}' for n in unlisted]}. Add them to _POSTGRES_LOWER_DIVERGENCES. "
        f"_POSTGRES_LOWER_DIVERGENCES holds {sorted(map(ord, repo._POSTGRES_LOWER_DIVERGENCES))} "
        "already."
    )
    assert special >= {ord(char) for char in repo._POSTGRES_LOWER_DIVERGENCES}
