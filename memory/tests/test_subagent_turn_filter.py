"""The turn filter and the window split of the subagent turn facts stage, and their stalls."""

from __future__ import annotations

from functools import partial
from typing import Any

import pytest

from memtrunk_memory.ingestion import subagent_turn_facts as stage
from memtrunk_memory.ingestion import summarizer as summarizer_module
from tests._cpu_ratio import cpu_seconds
from tests.test_subagent_turn_facts import REPLY, TS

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


@pytest.mark.parametrize("tag", UNCLOSED_TAGS)
def test_a_turn_full_of_unclosed_grammar_tags_cannot_stall_the_event_loop(tag):
    assert _slowest_window_cpu_seconds(tag * (60_000 // len(tag))) < WINDOW_CPU_LIMIT_S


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
