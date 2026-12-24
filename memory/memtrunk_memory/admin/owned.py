"""The ownership read: which of some memory ids the caller owns now.

A host that stores recall results asks it before it shows a stored row again. An unknown id, a
deleted id and the id of another person get one answer, so the answer tells nothing about them.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from ..repositories.memory_ownership import owned_ids
from ..shared.platform.engine import get_memory_sessionmaker
from .envelope import AdminCall, AdminResult, MemoryActor

MAX_OWNED_IDS = 200
# The largest value of the id column.
_MAX_ID = 2_147_483_647


class OwnedMemoriesBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: list[Annotated[int, Field(strict=True, ge=1, le=_MAX_ID)]] = Field(
        min_length=1, max_length=MAX_OWNED_IDS
    )


class OwnedMemoriesResponse(BaseModel):
    ids: list[int]


async def owned_memories(actor: MemoryActor, call: AdminCall) -> AdminResult:
    """The ids among the request's ids that the actor owns now. Always for the actor itself, also
    for a caller who can read all."""
    async with get_memory_sessionmaker()() as session:
        ids = await owned_ids(session, actor.user_id, call.body["ids"])
    return AdminResult({"ids": ids})
