"""What ``memoryRecallRawTurnsEnabled`` changes for a user who has all four summarizer chains."""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.repositories import summarizer_config
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.recall_block_support import USER, recall_block, seed

_ROWS = [
    {
        "ts": "2026-01-03T10:00:00.000Z",
        "role": "user",
        "tier": "episodic",
        "content": "deploy tunnel raw turn text",
    },
    {
        "ts": "2026-01-02T10:00:00.000Z",
        "role": "fact",
        "tier": "semantic",
        "content": "deploy tunnel synthesized fact text",
    },
]
_CANDIDATE = {
    "keySource": "raw",
    "provider": "anthropic",
    "model": "m",
    "maxTokens": 256,
    "apiKey": "",
}


async def _full_setup() -> None:
    async with get_memory_sessionmaker()() as session, session.begin():
        for task in ("digest", "facts", "adjudicator", "synthesis"):
            await summarizer_config.upsert_chain(session, USER, task, [_CANDIDATE])


@pytest.mark.parametrize(
    ("settings", "raw_stays"),
    [
        ({}, False),
        ({"memoryRecallRawTurnsEnabled": False}, False),
        ({"memoryRecallRawTurnsEnabled": True}, True),
    ],
)
async def test_a_full_setup_drops_raw_turns_unless_the_setting_keeps_them(
    recall_env: pytest.MonkeyPatch, settings: dict[str, Any], raw_stays: bool
) -> None:
    await seed(_ROWS, recall_env)
    await _full_setup()

    block = await recall_block(recall_env, settings)

    assert block is not None and "synthesized fact text" in block
    assert ("raw turn text" in block) is raw_stays
