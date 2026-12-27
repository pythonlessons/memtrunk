"""The turn filter and the window split of the subagent turn facts stage, and their stalls."""

from __future__ import annotations

import asyncio
import threading
from functools import partial
from typing import Any

import pytest

from memtrunk_memory.ingestion import subagent_turn_facts as stage
from memtrunk_memory.ingestion import subagent_turn_windows as turn_windows
from memtrunk_memory.ingestion import summarizer as summarizer_module
from tests._cpu_ratio import cpu_seconds
from tests.test_subagent_turn_facts import (
    REPLY,
    TS,
    _run,
    _seed,
    _summarizer,
    fake_embedder,  # noqa: F401
    owner_consent,  # noqa: F401
)

# --- the filter and the window split -------------------------------------------------------------


def _turn(chars: int, role: str = "assistant") -> dict[str, Any]:
    return {"role": role, "content": "x" * chars, "ts": TS}


def test_the_turn_filter_keeps_assistant_text_in_order_and_scrubs_credentials():
    rows = [
        _turn(5),
        _turn(5, role="user"),
        {"role": "assistant", "content": "   ", "ts": TS},
        {"role": "assistant", "content": "key sk-" + "a" * 40 + " here", "ts": TS},
    ]
    kept = stage.assistant_text_turns(rows)
    assert [turn["role"] for turn in kept] == ["assistant", "assistant"]
    assert "a" * 40 not in kept[1]["content"]


def test_windows_close_at_sixty_turns_and_keep_the_closing_turn():
    windows = stage.make_windows([_turn(10) for _ in range(130)])
    assert [len(window) for window in windows] == [60, 60, 10]


def test_windows_close_at_the_character_limit_and_keep_the_closing_turn():
    windows = stage.make_windows([_turn(60_000), _turn(60_000), _turn(10), _turn(99_999), _turn(1)])
    assert [len(window) for window in windows] == [2, 2, 1]
    exact = stage.make_windows([_turn(50_000), _turn(50_000), _turn(1)])
    assert [len(window) for window in exact] == [2, 1]
    below = stage.make_windows([_turn(50_000), _turn(49_999), _turn(1)])
    assert [len(window) for window in below] == [3]
    assert stage.make_windows([]) == []
    assert stage.make_windows([_turn(stage.WINDOW_CHARS)]) == [[_turn(stage.WINDOW_CHARS)]]


# --- the bounded filter and the event loop -------------------------------------------------------


def _row(number: int, content: str, role: str = "assistant") -> dict[str, Any]:
    return {"role": role, "content": content, "ts": f"t{number}"}


def _rows(count: int, content: str) -> list[dict[str, Any]]:
    return [_row(number, content) for number in range(count)]


def _mixed_rows() -> list[dict[str, Any]]:
    """Rows that the filter keeps, between rows that it skips or drops."""
    contents = [
        ("Assistant turn about the memory service.", "assistant"),
        ("A user turn.", "user"),
        ("   ", "assistant"),
        ("<fact>" * 51, "assistant"),
        ("key sk-" + "a" * 40 + " here", "assistant"),
    ]
    return [_row(number, *contents[number % len(contents)]) for number in range(500)]


@pytest.mark.parametrize(
    ("rows", "sizes"),
    [
        pytest.param(_rows(500, "a turn"), [60] * 6, id="turn-count"),
        pytest.param(_rows(14, "x" * 50_000), [2] * 6, id="character-limit"),
        pytest.param(_rows(40, "<fact>" * 40), [5] * 6, id="tag-limit"),
        pytest.param(_rows(30, ("<fact>" * 49).ljust(30_000, "x")), [3] * 6, id="scan-budget"),
        pytest.param(_mixed_rows(), [60, 60, 60, 20], id="skipped-and-dropped-rows"),
        pytest.param(_rows(307, "a turn"), [60] * 5 + [7], id="last-window-is-partial"),
        pytest.param(_rows(130, "a turn"), [60, 60, 10], id="fewer-windows-than-the-limit"),
        pytest.param([_row(0, "a user turn", "user")], [], id="no-assistant-turn"),
    ],
)
def test_the_bounded_filter_gives_the_first_windows_of_the_full_filter(rows, sizes):
    full = stage.make_windows(stage.assistant_text_turns(rows))
    bounded = turn_windows.first_windows(rows)
    assert bounded == full[: stage.MAX_WINDOWS]
    assert [len(window) for window in bounded] == sizes


def _count_scrubs(monkeypatch) -> list[int]:
    """The length of each text that the filter scrubs from now on."""
    lengths: list[int] = []
    scrub = turn_windows.scrub_for_storage
    monkeypatch.setattr(
        turn_windows, "scrub_for_storage", lambda text: lengths.append(len(text)) or scrub(text)
    )
    return lengths


async def test_the_stage_scrubs_only_the_turns_of_the_windows_it_keeps(
    db_engine_concurrent, monkeypatch
):
    scrubs = _count_scrubs(monkeypatch)
    summarizer = _summarizer()
    assert await _run(await _seed(400), summarizer) == "written"
    assert summarizer.complete_single_attempt.await_count == stage.MAX_WINDOWS
    assert len(scrubs) == stage.MAX_WINDOWS * stage.WINDOW_TURNS


def test_a_window_that_closes_on_the_scan_budget_costs_one_more_scrub(monkeypatch):
    """Only the next turn shows that the last window is full."""
    scrubs = _count_scrubs(monkeypatch)
    windows = turn_windows.first_windows(_rows(30, ("<fact>" * 49).ljust(30_000, "x")))
    for window in windows:
        assert sum(turn["grammarTags"] for turn in window) < stage.WINDOW_GRAMMAR_TAGS
        assert sum(len(turn["content"]) for turn in window) < stage.WINDOW_CHARS
    assert len(scrubs) == sum(len(window) for window in windows) + 1


async def test_the_stage_runs_the_turn_filter_off_the_event_loop(db_engine_concurrent, monkeypatch):
    """Each scrub asks the event loop for an answer and waits for it. A filter on the loop thread
    blocks the loop, so no answer comes and the wait ends at its deadline."""
    loop = asyncio.get_running_loop()
    scrub = turn_windows.scrub_for_storage
    answers: list[bool] = []

    def ask_the_loop(text: str) -> str:
        # One missing answer is enough, so the later scrubs do not wait.
        if all(answers):
            answered = threading.Event()
            loop.call_soon_threadsafe(answered.set)
            answers.append(answered.wait(timeout=5))
        return scrub(text)

    monkeypatch.setattr(turn_windows, "scrub_for_storage", ask_the_loop)
    assert await _run(await _seed()) == "written"
    assert answers == [True, True, True]


async def test_a_run_whose_turns_are_all_dropped_records_no_turns(db_engine_concurrent):
    summarizer = _summarizer()
    turn_ids = await _seed(text=lambda _: "<fact>" * 51)
    assert await _run(turn_ids, summarizer) == "no_turns"
    summarizer.complete_single_attempt.assert_not_awaited()


# The bounded filter scrubs 12 of the 400 turns below, which needs about 0.2 s of CPU time. A
# scrub of all 400 turns needs about 5 s.
SESSION_CPU_LIMIT_S = 1.5


def test_a_large_session_cannot_stall_the_turn_filter():
    prose = ("The worker reads the archive bucket each night. " * 1_400)[:65_000]
    rows = _rows(400, prose)
    assert len(turn_windows.first_windows(rows)) == stage.MAX_WINDOWS
    assert cpu_seconds(partial(turn_windows.first_windows, rows)) < SESSION_CPU_LIMIT_S


# --- text that attacks the parser ----------------------------------------------------------------

UNCLOSED_TAGS = ["<fact>", "<title>", "<decision>", "<procedure>", "&lt;fact>", "&#60;title>"]


# The slowest window of the shipped parser needs 0.004 s of CPU time. The previous quadratic parser
# needed 0.14 s. The limit is 25 times the first value and stays below the second.
WINDOW_CPU_LIMIT_S = 0.1


def _slowest_window_cpu_seconds(*contents: str) -> float:
    """The most CPU time that one window needs, from its kept turns to its claims.

    The timed part renders the prompt and parses the claims with both provenance checks. The turn
    filter and the window split run outside it. ``cpu_seconds`` says why the clock is CPU time
    with the collector off.
    """

    def run_window(window):
        transcript = "\n".join(summarizer_module._render_turn(turn) for turn in window)
        prompt = summarizer_module._digest_user_prompt(transcript, "", [])
        stage._window_claims(REPLY, window, prompt)

    rows = [{"role": "assistant", "content": text, "ts": TS} for text in contents]
    windows = stage.make_windows(stage.assistant_text_turns(rows))
    return max((cpu_seconds(partial(run_window, window)) for window in windows), default=0.0)


def _open_tags(chars: int, tags: int = 49, tag: str = "<fact>") -> str:
    return tag * tags + "x" * (chars - tags * len(tag))


# The filter needs about 0.06 s of CPU time for the two turns of the case below. A tag count that
# scans forward from each tag needs more than the limit.
TAG_TURN_CPU_LIMIT_S = 0.5


@pytest.mark.parametrize("tag", UNCLOSED_TAGS)
def test_a_turn_full_of_unclosed_grammar_tags_cannot_stall_the_event_loop(tag):
    """The tag bound drops the full turn after the filter reads it. The second turn holds as many
    tags as the bound allows, so it makes a window. The CPU limit on the filter guards this case.
    The window here is too small to show a parser that scans to the end for each tag."""
    full = tag * (60_000 // len(tag))
    at_the_bound = (tag * stage.MAX_TURN_GRAMMAR_TAGS).ljust(60_000, "x")
    rows = [_row(0, full), _row(1, at_the_bound)]
    ((turn,),) = turn_windows.first_windows(rows)
    assert (turn["ts"], turn["grammarTags"]) == ("t1", stage.MAX_TURN_GRAMMAR_TAGS)
    assert cpu_seconds(partial(turn_windows.first_windows, rows)) < TAG_TURN_CPU_LIMIT_S
    assert _slowest_window_cpu_seconds(full, at_the_bound) < WINDOW_CPU_LIMIT_S


@pytest.mark.parametrize("tag", UNCLOSED_TAGS)
def test_many_turns_that_each_stay_under_the_tag_bound_cannot_stall_it_either(tag):
    """Each turn holds 45 tags, so the window bounds are what limit the total cost."""
    contents = [tag * 45 + f" turn {n} " + "x" * 1_000 for n in range(200)]
    rows = [{"role": "assistant", "content": text, "ts": TS} for text in contents]
    kept = stage.assistant_text_turns(rows)
    windows = stage.make_windows(kept)
    assert len(kept) == 200 and len(windows) > 1
    assert max(sum(t["grammarTags"] for t in window) for window in windows) < 250
    assert _slowest_window_cpu_seconds(*contents) < WINDOW_CPU_LIMIT_S


@pytest.mark.parametrize(
    "contents",
    [
        pytest.param([_open_tags(1_048_576)], id="one-1MiB-turn"),
        pytest.param([_open_tags(5_000_000)], id="one-5MB-turn"),
        pytest.param([_open_tags(20_000)] * 4 + [_open_tags(1_048_576)], id="four-small-and-1MiB"),
        pytest.param([_open_tags(99_000), _open_tags(1_048_576)], id="one-99k-and-1MiB"),
        pytest.param([_open_tags(65_536)] * 40, id="forty-turns-at-the-character-cap"),
        pytest.param([_open_tags(20_000)] * 80, id="eighty-turns-of-20k"),
    ],
)
def test_a_large_turn_with_tags_cannot_stall_the_event_loop(contents):
    assert _slowest_window_cpu_seconds(*contents) < WINDOW_CPU_LIMIT_S


def test_a_stored_turn_keeps_only_its_first_characters():
    (turn,) = stage.assistant_text_turns(
        [{"role": "assistant", "content": "a" * 70_000 + "TAIL", "ts": TS}]
    )
    assert len(turn["content"]) == stage.MAX_TURN_CHARS and "TAIL" not in turn["content"]


def test_a_window_closes_before_a_turn_that_would_exceed_the_scan_budget():
    turns = [
        {"role": "assistant", "content": "x" * 30_000, "grammarTags": 49, "ts": TS}
        for _ in range(6)
    ]
    windows = stage.make_windows(turns)
    for window in windows:
        tags = sum(t["grammarTags"] for t in window)
        chars = sum(len(t["content"]) for t in window)
        assert len(window) == 1 or tags * chars <= stage.WINDOW_SCAN_BUDGET
    assert [len(window) for window in windows] == [3, 3]


def test_the_tag_bound_drops_only_the_turn_that_exceeds_it():
    rows = [
        {"role": "assistant", "content": "<fact>" * 51, "ts": TS},
        {"role": "assistant", "content": "<fact>" * 50, "ts": TS},
        {
            "role": "assistant",
            "content": "plain text with a < b and a closing </fact> tag",
            "ts": TS,
        },
    ]
    assert [turn["grammarTags"] for turn in stage.assistant_text_turns(rows)] == [50, 0]


def test_the_window_closes_when_its_turns_hold_the_tag_budget():
    turns = [{"role": "assistant", "content": "t", "grammarTags": 40, "ts": TS} for _ in range(11)]
    assert [len(window) for window in stage.make_windows(turns)] == [5, 5, 1]
