"""The run time of the text scans grows in proportion to the input, and their matches stay fixed.

Each run time case compares the CPU time of one public function at two input sizes. The large
input is 16 times the small one. A linear scan costs about 16 times more there, and up to about 36
times when the large input leaves the CPU cache. A scan that grows with the square of the input
costs about 250 times more. The limit lies between the two. No case has an absolute time limit.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable

import pytest

from memtrunk_memory.observability import injection_signals
from memtrunk_memory.observability.injection_signals import (
    AttributionResult,
    clean_reply_length,
    detect_attribution,
)
from memtrunk_memory.retrieval.query_construction import classify_question_type
from memtrunk_memory.retrieval.temporal import parse_time_window
from memtrunk_memory.shared.entities import extract_entity_mentions
from memtrunk_memory.shared import pricing_catalog
from memtrunk_memory.shared.pricing_catalog import get_effective_pricing

_GROWTH = 16
_RATIO_LIMIT = 80
_SAMPLE_SECONDS = 0.005
_REPLY = "I checked the notes and there is nothing more to add here."
_MEMORY = "the memory content that is long enough to compare"
_NOW = "2026-12-22T10:00:00.000Z"


def _seconds_per_call(call: Callable[[], object]) -> float:
    """CPU seconds of one call. A short call repeats until the sample is well above the timer
    resolution."""
    calls, start = 0, time.thread_time()
    while True:
        call()
        calls += 1
        if (spent := time.thread_time() - start) >= _SAMPLE_SECONDS:
            return spent / calls


def _best(call: Callable[[], object], repeats: int, *, enough: float = 0.0) -> float:
    """The smallest of *repeats* samples. A sample at or under *enough* ends the run early."""
    best = _seconds_per_call(call)
    for _ in range(repeats - 1):
        if best <= enough:
            break
        best = min(best, _seconds_per_call(call))
    return best


def _fill(unit: str, size: int) -> str:
    return unit * (size // len(unit))


def _numbered(shape: str, size: int) -> str:
    """Distinct words of one shape, about *size* characters in total."""
    return " ".join(shape.format(i) for i in range(size // (len(shape) + 2)))


# Each factory builds the input for one size and returns the call that the case times.
_CASES: dict[str, tuple[int, Callable[[int], Callable[[], object]]]] = {
    "entities, dotted run": (
        2_000,
        lambda n: lambda t=_fill("a.", n): extract_entity_mentions(t),
    ),
    "entities, slash run": (
        2_000,
        lambda n: lambda t=_fill("a/", n): extract_entity_mentions(t),
    ),
    "entities, hyphen run": (
        2_000,
        lambda n: lambda t=_fill("a-", n): extract_entity_mentions(t),
    ),
    "attribution, hyphen run": (
        1_000,
        lambda n: lambda t=_fill("a-", n): detect_attribution(_REPLY, t),
    ),
    "attribution, digit run": (
        1_000,
        lambda n: lambda t=_fill("1-", n): detect_attribution(_REPLY, t),
    ),
    "attribution, many hashes in one chain": (
        2_000,
        lambda n: lambda t=_fill("deadbeef-", n) + "/x": detect_attribution(_REPLY, t),
    ),
    "attribution, many tokens and a long reply": (
        6_000,
        lambda n: (
            lambda r=_fill("zzzz qqqq ", n * 4), m=_numbered("v{}_x", n): detect_attribution(r, m)
        ),
    ),
    "attribution, many phrases and a long reply": (
        6_000,
        lambda n: (
            lambda r=_fill("zzzz qqqq ", n * 4), m=_numbered("w{}q", n): detect_attribution(r, m)
        ),
    ),
    "reply, block openings without an end": (
        6_000,
        lambda n: lambda t=_fill("<recalled_memory>\n", n): detect_attribution(t, _MEMORY),
    ),
    "question type, repeated lead-in": (
        4_000,
        lambda n: lambda t=_fill("how long had ", n): classify_question_type(t),
    ),
    "time window, many month mentions": (
        6_000,
        lambda n: lambda t=_fill("5 may in june ", n): parse_time_window(t, now=_NOW),
    ),
    "time window, blank run after month and day": (
        1_000,
        lambda n: lambda t="may 5" + " " * n + "x": parse_time_window(t, now=_NOW),
    ),
    "time window, blank run after day and month": (
        1_000,
        lambda n: lambda t="5 may" + " " * n + "x": parse_time_window(t, now=_NOW),
    ),
    "pricing, model name of brackets": (
        4_000,
        lambda n: lambda t=_fill("[", n): get_effective_pricing("anthropic", t),
    ),
}


@pytest.mark.parametrize("name", _CASES)
def test_run_time_grows_in_proportion_to_the_input(name: str):
    size, factory = _CASES[name]
    small, large = factory(size), factory(size * _GROWTH)
    enabled = gc.isenabled()
    gc.disable()
    try:
        limit = _best(small, 5) * _RATIO_LIMIT
        measured = _best(large, 5, enough=limit)
    finally:
        if enabled:
            gc.enable()
    assert measured <= limit, f"the large input costs {measured / limit * _RATIO_LIMIT:.0f} times"


@pytest.mark.parametrize(
    ("text", "mentions"),
    [
        ("see src/app/main.py.", ["src/app/main.py"]),
        ("open docs/api.md/notes now", ["docs/api.md"]),
        ("--/lib/x.py", ["lib/x.py"]),
        ("a/b.py.verylongextension", ["a/b.py"]),
        ("a//b/c.py", ["b/c.py"]),
        ("x.y/z and foo/bar.py-baz/qux.md", ["foo/bar.py-baz/qux.md"]),
        ("dir/a.b/c end", ["dir/a.b"]),
        ("over ./src/mod.ts:12", ["src/mod.ts"]),
        ("ab.py.c/d.md", ["ab.py.c/d.md"]),
        ("open src/app/main.py then run.sh", ["src/app/main.py", "run.sh"]),
    ],
)
def test_path_mentions_keep_their_edges(text: str, mentions: list[str]):
    assert extract_entity_mentions(text) == mentions


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("deadbeef-x/y", {"deadbeef", "-x/y", "y"}),
        ("ADR" + "-5-x/y", {"ADR" + "-5", "-x/y", "y"}),
        ("a_b-c/d", {"a_b-c/d", "d"}),
        ("lib/core.py-old/x", {"lib/core.py", "core.py", "-old/x", "x"}),
        ("a/--", set()),
        ("a/b-- c", {"a/b", "b"}),
        ("some-dir/file.name.md", {"some-dir/file.name", "file.name"}),
        ("x-y.pyz and z-w.py", {"z-w.py"}),
        ("../up/one.tar", {"up/one.tar", "one.tar"}),
        ("v1.2.3.foo/bar", {"v1.2.3.foo"}),
        ("dead/beef99 --x.json", {"dead/beef99", "beef99", "x.json"}),
    ],
)
def test_distinctive_tokens_keep_their_edges(text: str, tokens: set[str]):
    assert injection_signals._distinctive_tokens(text) == tokens


@pytest.mark.parametrize(
    ("haystack", "needles"),
    [
        ("xxabcyy", ["abd", "bc"]),
        ("ushers", ["he", "she", "his", "hers"]),
        ("aaab", ["aab"]),
        ("abababc", ["ababc", "zz"]),
        ("abcd", ["bcde", "cd"]),
        ("abcd", ["abcde", "bcx", "d d"]),
        ("", ["a"]),
        ("é/_ é", ["_ é"]),
        ("xcd", ["zzzz", "yyyy", "cd"]),
    ],
)
@pytest.mark.parametrize("batch_chars", [1, 4, 65_536])
def test_one_pass_search_equals_the_direct_search(
    haystack: str, needles: list[str], batch_chars: int, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(injection_signals, "_FEW_NEEDLES", 0)
    monkeypatch.setattr(injection_signals, "_SHORT_HAYSTACK", 0)
    monkeypatch.setattr(injection_signals, "_MIN_BATCH_CHARS", batch_chars)
    expected = any(needle in haystack for needle in needles)
    assert injection_signals._contains_any(haystack, needles) is expected


@pytest.mark.parametrize(
    ("tail", "result"),
    [
        (" then v99999_x here", AttributionResult(attributed=True, method="token")),
        (
            " then W99999Q W99998Q W99997Q W99996Q",
            AttributionResult(attributed=True, method="ngram"),
        ),
        (" then nothing", AttributionResult(attributed=False, method="none")),
    ],
)
def test_attribution_above_the_direct_search_limits(tail: str, result: AttributionResult):
    memory = " ".join(
        [_numbered("v{}_x", 6_000), "v99999_x", _numbered("w{}q", 6_000)]
        + ["w99999q w99998q w99997q w99996q"]
    )
    reply = _fill("zzzz qqqq ", 8_000) + tail
    assert detect_attribution(reply, memory) == result


@pytest.mark.parametrize(("body_chars", "kept"), [(50_000, False), (50_001, True)])
def test_recalled_block_cap_keeps_its_boundary(body_chars: int, kept: bool):
    reply = f"<recalled_memory>\n{'x' * body_chars}\n</recalled_memory>"
    assert clean_reply_length(reply) == (len(reply) if kept else 0)


def test_recalled_block_takes_the_first_opening():
    reply = "a\n<recalled_memory>\n<recalled_memory>\nx\n</recalled_memory>\nb"
    assert clean_reply_length(reply) == len("a\n\nb")


def test_two_recalled_blocks_both_go():
    block = "<recalled_memory>\n{}\n</recalled_memory>"
    reply = f"{block.format('first')}\nmiddle words\n{block.format('second')}\nend"
    assert clean_reply_length(reply) == len("middle words\n\nend")


def test_recalled_block_after_an_opening_over_the_cap_still_goes():
    head = "<recalled_memory>\n" + "x" * 50_000
    reply = f"{head}\n<recalled_memory>\ny\n</recalled_memory>"
    assert clean_reply_length(reply) == len(head)


@pytest.mark.parametrize(
    ("model", "base"),
    [
        ("a[1m]", "a"),
        ("a]b[1m]", "a]b"),
        ("a[1m]\n", "a"),
        ("a[1]b", "a[1]b"),
        ("a1m]", "a1m]"),
        ("a[1m", "a[1m"),
        ("a\nb[1m]", "a\nb[1m]"),
    ],
)
def test_bracket_suffix_keeps_its_edges(model: str, base: str):
    assert pricing_catalog._strip_bracket_suffix(model) == base


@pytest.mark.parametrize(
    ("query", "question_type"),
    [
        ("how long had I waited when it failed", "temporal-reasoning"),
        ("How LONG did\nit take before that", "temporal-reasoning"),
        ("how long had it run? it stopped before noon", None),
        ("how long hadx it been before", None),
    ],
)
def test_duration_question_stays_inside_one_clause(query: str, question_type: str | None):
    assert classify_question_type(query) == question_type


@pytest.mark.parametrize(
    ("query", "window"),
    [
        ("in May 5", ("2026-05-04", "2026-05-07")),
        ("5 may in june", ("2026-05-04", "2026-07-02")),
        ("may 2023 and in march", ("2023-04-30", "2026-04-02")),
        ("of 3 june 2024 since 2 May", ("2024-06-02", "2026-05-04")),
        ("may 5 , 2024", ("2024-05-04", "2024-05-07")),
        ("5 may,2024", ("2024-05-04", "2024-05-07")),
        ("May 5th  2024", ("2024-05-04", "2024-05-07")),
        ("5 may ,\n2024 then", ("2024-05-04", "2024-05-07")),
    ],
)
def test_time_window_skips_a_month_inside_a_date(query: str, window: tuple[str, str]):
    assert parse_time_window(query, now=_NOW) == tuple(f"{day}T00:00:00.000Z" for day in window)
