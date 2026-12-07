"""The row limit, the excerpt and the exempt rows apply to captured conversation turns only.

A digest row (role summary), a fact row, a procedure row and a document row are not turns of a
conversation. They keep the shipped ceiling of a quarter of the budget, they are never excerpted,
and they do not count as one of the first K exempt rows. Every text below is synthetic.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from memtrunk_memory.injection import injection
from tests.settings_support import reset_settings_caches
from tests.test_injection_max_row_chars import BUDGET, _contents, _row
from tests.test_injection_row_excerpt import QUERY, _head, _text

CAP = 500
TS = "2023-05-29T13:28:00Z"
QUARTER = BUDGET // 4


def _row_of(index: int, role: str, tier: str, length: int = 3000, **planted: str) -> dict[str, Any]:
    words = _text(length // 6 + 1, {250: "zebra", 253: "river"} if planted else None)
    return _row(index, words[:length].rstrip(), role=role, tier=tier, ts=TS)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in (
        "MEMORY_INJECTION_MAX_ROW_CHARS",
        "MEMORY_INJECTION_ROW_EXCERPT",
        "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    reset_settings_caches()
    yield
    reset_settings_caches()


@pytest.fixture
def pack(monkeypatch: pytest.MonkeyPatch) -> Callable[..., injection.RenderedRecallBlock]:
    def render(
        rows: list[dict[str, Any]],
        *,
        exempt: int = 0,
        excerpt: bool = False,
        budget: int = BUDGET,
        cap: int = CAP,
        **kwargs: Any,
    ) -> injection.RenderedRecallBlock:
        monkeypatch.setattr(injection, "effective_injection_max_chars", lambda: budget)
        monkeypatch.setattr(injection, "effective_injection_max_row_chars", lambda: cap)
        monkeypatch.setattr(injection, "effective_injection_row_cap_exempt_rows", lambda: exempt)
        monkeypatch.setattr(injection, "effective_injection_row_excerpt", lambda: excerpt)
        return injection.build_recalled_memory_block_with_ids(rows, **kwargs)

    return render


NOT_TURNS = [
    ("summary", "episodic"),
    ("fact", "semantic"),
    ("procedure", "procedural"),
]


@pytest.mark.parametrize(("role", "tier"), NOT_TURNS)
def test_a_digest_fact_or_procedure_row_longer_than_the_limit_stays_whole(
    role: str, tier: str, pack: Callable[..., Any]
) -> None:
    digest = _row_of(1, role, tier)
    (shown,) = _contents(pack([digest]).text)
    assert shown == digest["content"] and len(shown) > CAP


def test_a_captured_turn_longer_than_the_limit_is_cut_as_before(
    pack: Callable[..., Any],
) -> None:
    turn = _row_of(1, "user", "episodic")
    (shown,) = _contents(pack([turn]).text)
    assert shown == _head(turn["content"], CAP)


def test_a_turn_and_a_digest_in_one_block_get_different_ceilings(
    pack: Callable[..., Any],
) -> None:
    rows = [_row_of(1, "summary", "episodic"), _row_of(2, "assistant", "episodic")]
    digest, turn = _contents(pack(rows).text)
    assert len(digest) > CAP and len(turn) == CAP


@pytest.mark.parametrize(("role", "tier"), NOT_TURNS)
def test_a_digest_row_is_never_excerpted(role: str, tier: str, pack: Callable[..., Any]) -> None:
    digest = _row_of(1, role, tier, planted="zebra")
    (shown,) = _contents(pack([digest], excerpt=True, query=QUERY).text)
    assert shown == digest["content"]


def test_a_captured_turn_is_still_excerpted(pack: Callable[..., Any]) -> None:
    turn = _row_of(1, "user", "episodic", planted="zebra")
    (shown,) = _contents(pack([turn], excerpt=True, query=QUERY).text)
    assert shown.startswith("...") and "zebra" in shown and len(shown) <= CAP


def test_a_digest_row_above_the_quarter_ceiling_is_cut_there_not_at_the_limit(
    pack: Callable[..., Any],
) -> None:
    digest = _row_of(1, "summary", "episodic", QUARTER + 1000)
    (shown,) = _contents(pack([digest]).text)
    assert shown == _head(digest["content"], QUARTER)


def test_a_digest_row_does_not_count_as_one_of_the_first_exempt_rows(
    pack: Callable[..., Any],
) -> None:
    rows = [
        _row_of(1, "summary", "episodic"),
        _row_of(2, "user", "episodic"),
        _row_of(3, "user", "episodic"),
    ]
    digest, first, second = (len(text) for text in _contents(pack(rows, exempt=1).text))
    assert digest > CAP and first > CAP and second == CAP


def test_a_digest_row_that_follows_the_exempt_turns_is_still_whole(
    pack: Callable[..., Any],
) -> None:
    rows = [_row_of(1, "user", "episodic"), _row_of(2, "user", "episodic")]
    rows.append(_row_of(3, "fact", "semantic"))
    lengths = [len(text) for text in _contents(pack(rows, exempt=1).text)]
    assert lengths[0] > CAP and lengths[1] == CAP and lengths[2] > CAP


def test_a_document_row_keeps_the_quarter_ceiling(pack: Callable[..., Any]) -> None:
    document = _row_of(1, "doc", "knowledge")
    rendered = pack([document])
    assert len(rendered.text or "") > len(document["content"]) and document["content"] in (
        rendered.text or ""
    )


@pytest.mark.parametrize(("role", "tier"), NOT_TURNS)
def test_the_row_limit_changes_nothing_for_a_block_of_digest_rows_at_any_budget(
    role: str, tier: str, pack: Callable[..., Any]
) -> None:
    rows = [_row_of(n, role, tier, 900 + n * 37) for n in range(1, 12)]
    for budget in range(300, 2400, 3):
        limited = pack(rows, budget=budget, cap=100)
        assert (limited.text, limited.rendered_ids) == (
            (plain := pack(rows, budget=budget, cap=0)).text,
            plain.rendered_ids,
        ), budget


def test_the_stub_guard_still_stops_a_turn_at_the_edge_of_the_budget(
    pack: Callable[..., Any],
) -> None:
    rows = [_row_of(n, "user", "episodic", 900) for n in range(1, 12)]
    stubs = 0
    for budget in range(300, 2400, 3):
        capped = pack(rows, budget=budget, cap=100)
        assert all(len(text) >= 40 for text in _contents(capped.text)), budget
        stubs += any(len(text) < 40 for text in _contents(pack(rows, budget=budget, cap=0).text))
    assert stubs > 0
