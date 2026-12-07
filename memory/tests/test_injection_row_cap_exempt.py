"""The exempt rows of the row cap: ``MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS``.

With 0, the default, or with no row cap, every block stays as the shipped packer made it. With K
above 0 and a row cap, the first K non-empty rows of the packing order use the shipped ceiling of
a quarter of the budget, and every later row uses the row cap. Every text below is synthetic.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from pydantic import ValidationError

from memtrunk_memory.injection import injection
from memtrunk_memory.shared.settings import MemorySettings
from tests.settings_support import reset_settings_caches
from tests.test_injection_max_row_chars import (
    BUDGET,
    DEFAULT_DIGESTS,
    _contents,
    _row,
    fixture_digests,
)
from tests.test_injection_row_excerpt import QUERY, _head, _text

ENV_NAME = "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS"
CAP_ENV = "MEMORY_INJECTION_MAX_ROW_CHARS"
EXCERPT_ENV = "MEMORY_INJECTION_ROW_EXCERPT"
QUARTER = BUDGET // 4
CAP = 500
TS = "2023-05-29T13:28:00Z"
PREFIX = len(f"[{TS}] user: ")


def _long(index: int, length: int = 3000, planted: dict[int, str] | None = None) -> dict[str, Any]:
    """A row of about *length* characters that ends on a word, so that it renders unchanged."""
    return _row(index, _text(length // 6 + 1, planted)[:length].rstrip(), ts=TS)


FULL = len(_long(1)["content"])


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (ENV_NAME, CAP_ENV, EXCERPT_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    reset_settings_caches()
    yield
    reset_settings_caches()


@pytest.fixture
def pack(monkeypatch: pytest.MonkeyPatch) -> Callable[..., injection.RenderedRecallBlock]:
    """Render rows with a patched budget, row cap, exempt rows and excerpt switch."""

    def render(
        rows: list[dict[str, Any]],
        *,
        budget: int = BUDGET,
        cap: int = CAP,
        exempt: int = 0,
        excerpt: bool = False,
        **kwargs: Any,
    ) -> injection.RenderedRecallBlock:
        monkeypatch.setattr(injection, "effective_injection_max_chars", lambda: budget)
        monkeypatch.setattr(injection, "effective_injection_max_row_chars", lambda: cap)
        monkeypatch.setattr(injection, "effective_injection_row_cap_exempt_rows", lambda: exempt)
        monkeypatch.setattr(injection, "effective_injection_row_excerpt", lambda: excerpt)
        return injection.build_recalled_memory_block_with_ids(rows, **kwargs)

    return render


def _lengths(rendered: injection.RenderedRecallBlock) -> list[int]:
    return [len(shown) for shown in _contents(rendered.text)]


class TestSetting:
    def test_the_default_is_zero(self) -> None:
        assert MemorySettings().memory_injection_row_cap_exempt_rows == 0
        assert injection.effective_injection_row_cap_exempt_rows() == 0

    def test_the_environment_sets_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_NAME, "3")
        reset_settings_caches()
        assert injection.effective_injection_row_cap_exempt_rows() == 3

    def test_a_blank_value_counts_as_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_NAME, "")
        reset_settings_caches()
        assert injection.effective_injection_row_cap_exempt_rows() == 0

    def test_a_negative_value_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(ENV_NAME, "-1")
        with pytest.raises(ValidationError):
            MemorySettings()


class TestRule:
    def test_exempt_rows_keep_their_full_text_up_to_the_quarter_ceiling(
        self, pack: Callable[..., Any]
    ) -> None:
        rows = [_long(n) for n in range(1, 6)]
        lengths = _lengths(pack(rows, exempt=3))
        assert lengths[:3] == [FULL] * 3
        assert all(length <= CAP for length in lengths[3:]) and len(lengths) == 5

    def test_the_row_after_the_exempt_rows_is_capped(self, pack: Callable[..., Any]) -> None:
        rows = [_long(n) for n in range(1, 5)]
        shown = _contents(pack(rows, exempt=2).text)
        assert [len(text) for text in shown[:2]] == [FULL, FULL]
        assert shown[2] == _head(rows[2]["content"], CAP) and len(shown[3]) == CAP

    def test_with_no_exempt_row_every_row_is_capped(self, pack: Callable[..., Any]) -> None:
        assert set(_lengths(pack([_long(n) for n in range(1, 5)]))) == {CAP}

    def test_a_row_above_the_quarter_ceiling_is_cut_there_even_when_it_is_exempt(
        self, pack: Callable[..., Any]
    ) -> None:
        rows = [_long(1, QUARTER + 1000), _long(2)]
        first, second = _contents(pack(rows, exempt=1).text)
        assert len(first) == QUARTER and first.endswith("...") and len(second) == CAP

    def test_empty_rows_do_not_count(self, pack: Callable[..., Any]) -> None:
        rows = [_row(1, "", ts=TS), _long(2), _row(3, "  \n ", ts=TS), _long(4), _long(5), _long(6)]
        rendered = pack(rows, exempt=2)
        assert rendered.rendered_ids == [2, 4, 5, 6]
        assert _lengths(rendered) == [FULL, FULL, CAP, CAP]

    def test_an_agent_reported_row_does_not_count(self, pack: Callable[..., Any]) -> None:
        reported = {**_long(1), "role": "agent_reported"}
        rendered = pack([reported, _long(2), _long(3)], exempt=1)
        assert rendered.rendered_ids == [2, 3] and _lengths(rendered) == [FULL, CAP]

    def test_a_count_above_the_number_of_rows_exempts_every_row(
        self, pack: Callable[..., Any]
    ) -> None:
        rendered = pack([_long(n) for n in range(1, 5)], exempt=100)
        assert _lengths(rendered) == [FULL] * 4

    def test_a_row_below_the_row_cap_never_changes(self, pack: Callable[..., Any]) -> None:
        rows = [_long(1, 200), _long(2, 200)]
        assert _lengths(pack(rows, exempt=1)) == [200, 200] == _lengths(pack(rows))

    def test_no_row_cap_makes_the_count_do_nothing(self, pack: Callable[..., Any]) -> None:
        rows = [_long(n, 9000) for n in range(1, 6)]
        assert pack(rows, cap=0, exempt=3).text == pack(rows, cap=0).text

    def test_the_stored_rows_do_not_change(self, pack: Callable[..., Any]) -> None:
        rows = [_long(n) for n in range(1, 5)]
        snapshot = [dict(row) for row in rows]
        pack(rows, exempt=2)
        assert rows == snapshot


class TestExcerpt:
    def test_a_capped_row_gets_the_excerpt_and_an_exempt_row_under_the_ceiling_stays_whole(
        self, pack: Callable[..., Any]
    ) -> None:
        planted = {250: "zebra", 253: "river"}
        rows = [_long(1, 3000, planted), _long(2, 3000, planted)]
        first, second = _contents(pack(rows, exempt=1, excerpt=True, query=QUERY).text)
        assert len(first) == FULL and not first.startswith("...")
        assert second.startswith("...") and "zebra" in second and len(second) <= CAP

    def test_an_exempt_row_above_the_quarter_ceiling_gets_the_excerpt_at_that_ceiling(
        self, pack: Callable[..., Any]
    ) -> None:
        row = _long(1, QUARTER + 3000, {1000: "zebra"})
        (shown,) = _contents(pack([row], exempt=1, excerpt=True, query=QUERY).text)
        assert shown.startswith("...") and "zebra" in shown and len(shown) <= QUARTER

    def test_without_a_query_the_capped_rows_keep_the_head_cut(
        self, pack: Callable[..., Any]
    ) -> None:
        rows = [_long(1, 3000, {250: "zebra"}), _long(2, 3000, {250: "zebra"})]
        first, second = _contents(pack(rows, exempt=1, excerpt=True).text)
        assert len(first) == FULL and second == _head(rows[1]["content"], CAP)


class TestBudget:
    def test_a_row_that_the_budget_cuts_keeps_the_head_cut_and_no_excerpt(
        self, pack: Callable[..., Any]
    ) -> None:
        planted = {250: "zebra"}
        rows = [_long(n, 3000, planted) for n in range(1, 6)]
        rendered = pack(rows, budget=1200, cap=200, exempt=3, excerpt=True, query=QUERY)
        shown = _contents(rendered.text)
        assert [len(text) for text in shown[:3]] == [300, 300, 300] and len(shown) == 4
        assert shown[3] == rows[3]["content"][: len(shown[3]) - 3].rstrip() + "..."
        assert len(shown[3]) < 200

    def test_the_budget_limits_the_exempt_rows_too(self, pack: Callable[..., Any]) -> None:
        rows = [_long(n, 3000) for n in range(1, 8)]
        rendered = pack(rows, budget=2000, cap=100, exempt=5)
        assert sum(_lengths(rendered)) + (PREFIX + 1) * len(rendered.rendered_ids) <= 2000

    def test_the_stub_guard_stops_the_packing_before_a_stub_with_a_row_cap(
        self, pack: Callable[..., Any]
    ) -> None:
        rows = [_long(n, 3000) for n in range(1, 8)]
        stubs = 0
        for budget in range(480, 700):
            capped = pack(rows, budget=budget, cap=60, exempt=2)
            assert all(length >= 40 for length in _lengths(capped))
            stubs += _lengths(pack(rows, budget=budget, cap=0))[-1] < 40
        assert stubs > 0

    @pytest.mark.parametrize("cap", [30, 300])
    @pytest.mark.parametrize("exempt", [0, 1, 3, 4, 6])
    def test_the_packer_equals_the_frozen_rule_across_budgets(
        self, cap: int, exempt: int, pack: Callable[..., Any]
    ) -> None:
        lengths = [3000, 0, 250, 3000, 40, 3000, 900, 3000, 3000, 120, 3000]
        rows = [
            _row(n + 1, _text(length // 6 + 1)[:length].rstrip(), ts=TS)
            for n, length in enumerate(lengths)
        ]
        for budget in range(480, 1100):
            expected = _frozen_rule([row["content"] for row in rows], budget, cap, exempt)
            rendered = pack(rows, budget=budget, cap=cap, exempt=exempt)
            assert _contents(rendered.text) == [text for _, text in expected], budget
            assert rendered.rendered_ids == [index + 1 for index, _ in expected], budget

    def test_an_exempt_row_that_the_budget_cuts_keeps_the_head_cut_and_no_excerpt(
        self, pack: Callable[..., Any]
    ) -> None:
        rows = [_long(n, 3000, {250: "zebra"}) for n in range(1, 6)]
        rendered = pack(rows, budget=1200, cap=100, exempt=4, excerpt=True, query=QUERY)
        shown = _contents(rendered.text)
        assert [len(text) for text in shown[:3]] == [300, 300, 300]
        assert not shown[3].startswith("...") and shown[3].endswith("...") and len(shown[3]) < 300


def _frozen_rule(contents: list[str], budget: int, cap: int, exempt: int) -> list[tuple[int, str]]:
    """The reference rule of the study, with a prefix of fixed length and the head cut."""
    quarter, used = budget // 4, 0
    out: list[tuple[int, str]] = []
    for index, content in enumerate(contents):
        if not content:
            continue
        if (avail := budget - used - PREFIX) <= 4:
            break
        ceiling = quarter if len(out) < exempt else min(quarter, cap)
        shown = content
        if len(content) > (room := min(avail, ceiling)):
            if avail < min(ceiling, 40):
                break
            shown = content[: room - 3].rstrip() + "..."
        out.append((index, shown))
        used += PREFIX + len(shown) + 1
    return out


class TestDefaultBlocks:
    def test_zero_exempt_rows_change_no_default_block(self) -> None:
        assert fixture_digests() == DEFAULT_DIGESTS

    def test_exempt_rows_without_a_row_cap_change_no_default_block(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(ENV_NAME, "3")
        reset_settings_caches()
        assert fixture_digests() == DEFAULT_DIGESTS

    def test_zero_exempt_rows_with_a_row_cap_and_the_excerpt_change_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CAP_ENV, "1000")
        monkeypatch.setenv(EXCERPT_ENV, "true")
        reset_settings_caches()
        before = fixture_digests(QUERY)
        monkeypatch.setenv(ENV_NAME, "0")
        reset_settings_caches()
        assert fixture_digests(QUERY) == before != DEFAULT_DIGESTS

    def test_exempt_rows_with_a_row_cap_change_a_block_only_where_a_row_is_over_the_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CAP_ENV, "1000")
        reset_settings_caches()
        capped = fixture_digests()
        monkeypatch.setenv(ENV_NAME, "3")
        reset_settings_caches()
        exempted = fixture_digests()
        assert exempted != capped
        assert exempted["many-short"] == capped["many-short"]


class TestPackableRows:
    def test_the_packable_rows_equal_the_rendered_rows(self, pack: Callable[..., Any]) -> None:
        rows = [_long(n, 400 + n * 300) for n in range(1, 20)]
        for budget in range(2400, 2600, 5):
            rendered = pack(rows, budget=budget, cap=300, exempt=3)
            assert [r["id"] for r in injection.packable_recall_rows(rows)] == rendered.rendered_ids
