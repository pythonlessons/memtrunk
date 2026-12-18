"""The entity browser pages with ``offset`` and reports ``total`` for the same filters."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from memtrunk_memory.admin.wire import BrowseEntitiesQuery
from memtrunk_memory.api import MemoryActor, memory_admin_call
from memtrunk_memory.repositories.stats import browse_entities
from memtrunk_memory.shared.models import MemoryEntity
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

_TS = "2026-01-01T10:00:00.000Z"


def _entity(name: str, entity_type: str, mentions: int, user_id: str = "u1") -> MemoryEntity:
    return MemoryEntity(
        userId=user_id,
        name=name,
        normalizedName=name.casefold(),
        entityType=entity_type,
        mentionCount=mentions,
        firstSeenTs=_TS,
        lastSeenTs=_TS,
    )


@pytest.fixture
async def sm(db_engine):
    """Seven entities of ``u1`` (three tools, four concepts, two of them tied on 5 mentions)
    and two entities of ``u2``."""
    sm = get_memory_sessionmaker()
    async with sm() as session:
        session.add_all(
            [
                _entity("Postgres", "tool", 9),
                _entity("Redis", "tool", 5),
                _entity("Alembic", "tool", 1),
                _entity("Caching", "concept", 5),
                _entity("Paging", "concept", 5),
                _entity("Indexing", "concept", 3),
                _entity("Sharding", "concept", 2),
                _entity("PostgresOther", "tool", 100, user_id="u2"),
                _entity("Caching", "concept", 50, user_id="u2"),
            ]
        )
        await session.commit()
    return sm


async def _names(sm, **kwargs) -> list[str]:
    return [row["name"] for row in (await browse_entities(sm, user_id="u1", **kwargs))["rows"]]


async def test_pages_cover_every_entity_once_and_total_stays_fixed(sm):
    pages = [await browse_entities(sm, user_id="u1", limit=3, offset=o) for o in (0, 3, 6)]

    assert [page["total"] for page in pages] == [7, 7, 7]
    assert [len(page["rows"]) for page in pages] == [3, 3, 1]
    seen = [row["id"] for page in pages for row in page["rows"]]
    assert len(seen) == len(set(seen)) == 7


async def test_order_is_mentions_descending_with_id_descending_as_tiebreaker(sm):
    page = await browse_entities(sm, user_id="u1")

    assert [r["name"] for r in page["rows"]] == [
        "Postgres",
        "Paging",
        "Caching",
        "Redis",
        "Indexing",
        "Sharding",
        "Alembic",
    ]


async def test_paging_matches_the_unpaged_order(sm):
    whole = await _names(sm)
    paged = [n for offset in range(0, 7, 2) for n in await _names(sm, limit=2, offset=offset)]

    assert paged == whole


async def test_default_offset_is_zero(sm):
    assert await _names(sm, limit=2) == await _names(sm, limit=2, offset=0)


async def test_type_filter_changes_total(sm):
    page = await browse_entities(sm, user_id="u1", entity_type="tool", limit=1, offset=1)

    assert page["total"] == 3
    assert [r["name"] for r in page["rows"]] == ["Redis"]


async def test_q_filter_changes_total(sm):
    page = await browse_entities(sm, user_id="u1", q="ING", limit=2)

    assert page["total"] == 4
    assert [r["name"] for r in page["rows"]] == ["Paging", "Caching"]


async def test_type_and_q_filters_combine(sm):
    page = await browse_entities(sm, user_id="u1", entity_type="concept", q="ing", offset=3)

    assert page["total"] == 4
    assert [r["name"] for r in page["rows"]] == ["Sharding"]


async def test_offset_past_the_end_returns_no_rows_and_the_real_total(sm):
    page = await browse_entities(sm, user_id="u1", limit=5, offset=50)

    assert page == {"total": 7, "rows": []}


async def test_a_filter_without_matches_gives_total_zero(sm):
    assert await browse_entities(sm, user_id="u1", q="zzz") == {"total": 0, "rows": []}


async def test_total_counts_only_the_subjects_entities(sm):
    other = await browse_entities(sm, user_id="u2", limit=1)

    assert other["total"] == 2
    assert [r["name"] for r in other["rows"]] == ["PostgresOther"]


def test_the_query_model_defaults_offset_to_zero_and_rejects_a_negative_one():
    assert BrowseEntitiesQuery().offset == 0
    with pytest.raises(ValidationError):
        BrowseEntitiesQuery(offset=-1)


def _member(user_id: str) -> MemoryActor:
    return MemoryActor(
        user_id=user_id,
        role="member",
        auth_enabled=True,
        can_read_all=False,
        is_master_admin=False,
        read_only=False,
        impersonating=False,
    )


async def test_the_admin_read_returns_total_next_to_rows(sm):
    result = await memory_admin_call(
        "reads.entities", _member("u1"), query={"limit": 2, "offset": 2, "type": "concept"}
    )

    assert result.body["total"] == 4
    assert [r["name"] for r in result.body["rows"]] == ["Indexing", "Sharding"]
    assert set(result.body["rows"][0]) == {
        "id",
        "name",
        "entityType",
        "mentionCount",
        "firstSeenTs",
        "lastSeenTs",
    }


async def test_a_member_cannot_page_another_users_entities(sm):
    result = await memory_admin_call("reads.entities", _member("u1"), query={"userId": "u2"})

    assert result.body["total"] == 7
