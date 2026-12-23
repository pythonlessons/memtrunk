"""Whole recall blocks, compared byte for byte, for known rows and settings.

Each case of ``fixtures/recall_block_cases.json`` shows one rule of the block. It lists rows from
best to worst, the settings, which rows must appear and the exact text.
``recall_block_default_blocks.json`` has the text for the same rows without any content setting.
That text is what the package gave before those settings were added.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.shared.knob_defaults_recall_content import RECALL_CONTENT_KNOB_DEFAULTS
from tests.recall_block_support import recall_block, seed


def _fixture(name: str) -> Any:
    return json.loads((Path(__file__).parent / "fixtures" / name).read_text(encoding="utf-8"))


_CASES = _fixture("recall_block_cases.json")
_DEFAULT_BLOCKS = _fixture("recall_block_default_blocks.json")
_NAMES = [case["name"] for case in _CASES]


def _near_miss(block: str) -> str:
    """*block* with the lowest bit of its middle character flipped."""
    at = len(block) // 2
    return f"{block[:at]}{chr(ord(block[at]) ^ 1)}{block[at + 1 :]}"


@pytest.mark.parametrize("case", _CASES, ids=_NAMES)
async def test_recall_block_bytes(recall_env: pytest.MonkeyPatch, case: dict[str, Any]) -> None:
    rows = case["rows"]
    # The id check below finds a row by its timestamp, so no two rows may share one.
    assert len({row["ts"] for row in rows}) == len(rows)
    await seed(rows, recall_env)

    block = await recall_block(
        recall_env,
        case["settings"] | {"memoryInjectionMaxChars": case["budget"]},
        now=case["now"],
    )

    assert block == case["block"]
    assert [row["id"] for row in rows if f"[{row['ts']}]" in (block or "")] == case["ids"]
    # Negative control: neither a near miss nor a block where none is due gets through.
    assert block != (_near_miss(case["block"]) if case["block"] else "<recalled_memory>")


@pytest.mark.parametrize("case", _CASES, ids=_NAMES)
async def test_block_bytes_with_no_content_setting(
    recall_env: pytest.MonkeyPatch, case: dict[str, Any]
) -> None:
    await seed(case["rows"], recall_env)
    others = {k: v for k, v in case["settings"].items() if k not in RECALL_CONTENT_KNOB_DEFAULTS}

    block = await recall_block(
        recall_env, others | {"memoryInjectionMaxChars": case["budget"]}, now=case["now"]
    )

    assert block == _DEFAULT_BLOCKS[case["name"]]
