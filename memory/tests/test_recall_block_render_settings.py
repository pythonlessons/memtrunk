"""What the render settings and the row cap change inside the block builder.

The settings are ``memoryRenderDirectiveRulesEnabled``, ``memoryRenderCurrencyEnabled`` and
``memoryInjectionMaxRows``. Whole blocks are compared in ``test_recall_block_cases``.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.injection.directive_section import (
    COMPLIANCE_SENTENCE,
    DIRECTIVE_LABEL,
    is_directive_row,
)
from memtrunk_memory.injection.injection import (
    build_recalled_memory_block_with_ids,
    packable_recall_rows,
)
from memtrunk_memory.shared import knob_store

_MARK = "(most recent)"


def _store(**settings: Any) -> None:
    knob_store._cache = settings
    knob_store._normalized_cache = None


def _row(row_id: int, day: int = 1, **extra: Any) -> dict[str, Any]:
    return {
        "id": row_id,
        "ts": f"2026-01-{day:02d}T10:00:00.000Z",
        "role": "user",
        "tier": "episodic",
        "content": f"row {row_id} text",
    } | extra


def _lines(block: str | None) -> list[str]:
    return [line for line in (block or "").splitlines() if line.startswith("[")]


def _order(block: str | None) -> list[str]:
    return [line.split("row ")[1].split(" ")[0] for line in _lines(block)]


def test_marker_on_equal_timestamps_goes_to_the_row_packed_later() -> None:
    _store(memoryRenderCurrencyEnabled=True)

    block = build_recalled_memory_block_with_ids([_row(1), _row(2)]).text

    assert [_MARK in line for line in _lines(block)] == [False, True]
    assert _lines(block)[1] == "[2026-01-01T10:00:00.000Z] user (most recent): row 2 text"


def test_marker_and_rules_keep_the_packed_rows_and_their_lengths() -> None:
    rows = [_row(1, 3, content="a" * 500), _row(2, 2, knowledgeType="constraint"), _row(3, 1)]
    _store()
    plain = build_recalled_memory_block_with_ids(rows, max_chars=400)

    _store(memoryRenderCurrencyEnabled=True, memoryRenderDirectiveRulesEnabled=True)
    rendered = build_recalled_memory_block_with_ids(rows, max_chars=400)

    assert rendered.text != plain.text
    assert rendered.rendered_ids == plain.rendered_ids
    assert rendered.rendered_chars == plain.rendered_chars


def test_compliance_sentence_follows_the_setting_and_not_the_rows() -> None:
    _store(memoryRenderDirectiveRulesEnabled=True)

    block = build_recalled_memory_block_with_ids([_row(1)], now="2026-02-01T00:00:00Z").text

    assert block is not None and DIRECTIVE_LABEL not in block
    assert f"from those notes. {COMPLIANCE_SENTENCE}\nThe current date is" in block
    assert build_recalled_memory_block_with_ids([]).text is None


def test_a_section_that_holds_only_rules_has_no_label() -> None:
    _store(memoryRenderDirectiveRulesEnabled=True)
    rows = [_row(1, tier="knowledge", role="doc", knowledgeType="convention")]

    block = build_recalled_memory_block_with_ids(rows).text

    assert block is not None and f"\n\n{DIRECTIVE_LABEL}\n[" in block
    assert "Project docs observed" not in block and "Recalled from this user" not in block


@pytest.mark.parametrize(
    ("pack_order", "order"), [(False, ["3", "2", "1"]), (True, ["1", "2", "3"])]
)
def test_rules_of_both_sections_sort_as_one_section(pack_order: bool, order: list[str]) -> None:
    _store(memoryRenderDirectiveRulesEnabled=True)
    rows = [
        _row(1, 3, tier="semantic", role="fact", knowledgeType="security"),
        _row(2, 2, tier="knowledge", role="doc", knowledgeType="workflow"),
        _row(3, 1, tier="procedural", role="procedure", knowledgeType="constraint"),
    ]

    block = build_recalled_memory_block_with_ids(rows, pack_order=pack_order).text

    assert _order(block) == order


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"knowledgeType": "constraint", "tier": "semantic", "role": "fact"}, True),
        ({"knowledgeType": "decision", "tier": "semantic", "role": "fact"}, False),
        ({"knowledgeType": None, "tier": "episodic", "role": "user"}, False),
        ({"knowledgeType": "constraint", "tier": "agent_reported", "role": "user"}, False),
        ({"knowledgeType": "security", "tier": "episodic", "role": "agent_reported"}, False),
    ],
)
def test_an_agent_report_is_never_a_rule(row: dict[str, Any], expected: bool) -> None:
    assert is_directive_row(row) is expected


def test_row_cap_keeps_boosted_rows_and_counts_blank_rows() -> None:
    rows = [
        _row(1, content="  "),
        _row(2),
        _row(3),
        _row(4, temporalBoost=True),
        _row(5),
        _row(6, sessionVote=True),
    ]
    _store(memoryInjectionMaxRows=2)

    block = build_recalled_memory_block_with_ids(rows)

    assert block.rendered_ids == [2, 4, 6]
    assert [row["id"] for row in packable_recall_rows(rows)] == [2, 4, 6]


def test_row_cap_does_not_count_a_row_that_the_packer_never_renders() -> None:
    _store(memoryInjectionMaxRows=1)
    rows = [_row(1, tier="agent_reported", role="agent_reported"), _row(2), _row(3)]

    assert [row["id"] for row in packable_recall_rows(rows)] == [2]


@pytest.mark.parametrize("settings", [{}, {"memoryInjectionMaxRows": 0}])
def test_no_row_cap_at_zero(settings: dict[str, Any]) -> None:
    _store(**settings)
    rows = [_row(number) for number in range(1, 8)]

    assert len(packable_recall_rows(rows)) == 7


def test_on_equal_timestamps_a_document_rule_comes_before_a_conversation_rule() -> None:
    _store(memoryRenderDirectiveRulesEnabled=True)
    rows = [
        _row(1, tier="semantic", role="fact", knowledgeType="constraint"),
        _row(2, tier="knowledge", role="doc", knowledgeType="constraint"),
    ]

    assert _order(build_recalled_memory_block_with_ids(rows).text) == ["2", "1"]


def test_the_marker_is_chosen_before_a_rule_leaves_its_section() -> None:
    _store(memoryRenderCurrencyEnabled=True, memoryRenderDirectiveRulesEnabled=True)
    rows = [_row(1, 2, tier="semantic", role="fact", knowledgeType="constraint"), _row(2, 1)]

    lines = _lines(build_recalled_memory_block_with_ids(rows).text)

    assert [_MARK in line for line in lines] == [True, False]
    assert lines[0].startswith("[2026-01-02T10:00:00.000Z] constraint (most recent): row 1")
