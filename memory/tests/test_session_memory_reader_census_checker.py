"""Self-tests of the checker in test_session_memory_reader_census.py."""

from __future__ import annotations

from tests.test_session_memory_reader_census import (
    applies_exclusion,
    gates_is_latest,
    selects_text,
    token_in_predicate,
)

# --- the checker itself: each shape that once slipped through must fail ---------------------------

_UNFILTERED_TEXT = """
async def leak(session):
    return (await session.execute(select(SessionMemory.id, SessionMemory.content))).all()
"""
_LATEST_IN_SELECT_LIST = """
async def leak(session, user_id):
    stmt = select(SessionMemory.id, SessionMemory.isLatest.is_(True)).where(
        SessionMemory.userId == user_id
    )
    return (await session.execute(stmt)).all()
"""
_LATEST_IN_WHERE = """
async def safe(session, user_id):
    stmt = select(SessionMemory.id).where(
        SessionMemory.userId == user_id, SessionMemory.isLatest.is_(True)
    )
    return (await session.execute(stmt)).all()
"""
_LATEST_ONLY_IN_DOCSTRING = (
    "async def leak(session):\n"
    '    """The filter on isLatest = true is described here only."""\n'
    "    return (await session.execute(select(SessionMemory.id))).all()\n"
)


def test_the_checker_refuses_a_reader_that_returns_text_with_no_exclusion() -> None:
    """A label such as counter-or-admin must not excuse a reader that returns text."""
    assert selects_text(_UNFILTERED_TEXT) and not applies_exclusion(_UNFILTERED_TEXT)
    excluded = _UNFILTERED_TEXT.replace(".all()", ".where(not_subagent_hidden(user_id)).all()")
    assert applies_exclusion(excluded)


def test_the_checker_refuses_an_isLatest_mention_outside_a_predicate() -> None:
    assert not gates_is_latest(_LATEST_IN_SELECT_LIST)
    assert not gates_is_latest(_LATEST_ONLY_IN_DOCSTRING)
    assert gates_is_latest(_LATEST_IN_WHERE)
    raw = 'def f():\n    return text(\'SELECT id FROM session_memory WHERE a AND "isLatest" IS {}\')\n'
    assert gates_is_latest(raw.format("TRUE"))
    assert not gates_is_latest(raw.format("FALSE"))


def test_the_checker_counts_a_whole_entity_and_a_raw_select_of_content_as_text() -> None:
    assert selects_text("async def f(s):\n    return await s.scalars(select(SessionMemory))\n")
    assert selects_text("def f():\n    return text('SELECT content FROM session_memory')\n")
    assert not selects_text(
        "async def f(s):\n    return await s.scalar(select(func.length(SessionMemory.content)))\n"
    )


def test_the_checker_wants_a_tier_token_in_a_predicate_and_not_only_in_the_function() -> None:
    in_where = "async def f(s):\n    return await s.execute(select(SessionMemory.id).where(SessionMemory.tier == 'working'))\n"
    in_scope = "async def f(s):\n    scope = (SessionMemory.tier == 'working',)\n    return await s.execute(select(SessionMemory.id).where(*scope))\n"
    in_variable = "async def f(s):\n    tier = 'working'\n    return await s.execute(select(SessionMemory.id, SessionMemory.content))\n"
    in_docstring = 'async def f(s):\n    """Reads the working tier."""\n    return await s.execute(select(SessionMemory.id))\n'
    assert token_in_predicate(in_where, "working")
    assert token_in_predicate(in_scope, "working")
    assert not token_in_predicate(in_variable, "working")
    assert not token_in_predicate(in_docstring, "working")
