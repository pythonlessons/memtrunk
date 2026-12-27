"""The digest tag scanner stays linear on unclosed tags and keeps its result on odd markup."""

from __future__ import annotations

import pytest

from memtrunk_memory.ingestion.summarizer import _xml_blocks
from tests._cpu_ratio import cpu_seconds


@pytest.mark.parametrize("unit", ["<fact>", '<fact a="x">'])
def test_a_large_text_of_unclosed_opening_tags_parses_in_linear_time(unit):
    text = unit * (100_000 // len(unit))
    results: list[object] = []
    assert cpu_seconds(lambda: results.append(_xml_blocks(text, "fact"))) < 1.0
    assert results == [[]]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('<fact a="x">one</fact><fact/>tail', [({"a": "x"}, "one"), ({}, "")]),
        ('<fact a="</fact>"/>', [({"a": "</fact>"}, "")]),
        ("<fact>x</fact><fact>", [({}, "x")]),
        ("<fact><fact>x</fact>", [({}, "<fact>x")]),
        ('<fact>a</fact><fact b="1"/><fact>', [({}, "a"), ({"b": "1"}, "")]),
        ("<fact\n>multi\nline</fact>", [({}, "multi\nline")]),
        ("<factx>no</factx>", []),
    ],
)
def test_xml_blocks_keeps_its_result_on_odd_markup(text, expected):
    assert _xml_blocks(text, "fact") == expected
