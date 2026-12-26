"""Claude Code skill-load blocks are detected and never count as text of a person.

The harness sends each skill body as a text block that starts with a fixed prefix, plus a
bare ``<skill-format>`` tag block in front of preloaded skills. Three layouts exist:
A (Skill tool call, no user text), B (typed ``/skill args``) and C (preloaded skills).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from memtrunk_memory import api
from memtrunk_memory.shared.content_filters import (
    classify_client_utility,
    is_harness_user_turn,
    without_skill_load_blocks,
)
from tests import _cpu_ratio as cpu_ratio

_PREFIX = "Base directory for this skill: "
_BODY = _PREFIX + "/w/.claude/skills/demo\n\n# Demo skill\n" + "x" * 5000
_REMINDER = "<system-reminder>\nthe date is today\n</system-reminder>"
_SKILL_TAG_OPEN = "<command-message>x</command-message><skill-format>"


def _body(content: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": content}]}


def _text(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def _tag_block(name: str) -> dict[str, str]:
    return _text(
        f"<command-message>{name}</command-message>\n"
        f"<command-name>{name}</command-name>\n"
        "<skill-format>true</skill-format>"
    )


def _layout_a() -> dict[str, Any]:
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "Launching skill: demo"}
    return _body([result, _text(_BODY)])


def _layout_b(args: str = "fix the parser") -> dict[str, Any]:
    typed = (
        "<command-message>demo</command-message>\n<command-name>/demo</command-name>\n"
        f"<command-args>{args}</command-args>"
    )
    return _body([_text(typed), _text(_BODY)])


def _layout_c(prompt: str = "implement the change") -> dict[str, Any]:
    return _body([_text(prompt), _tag_block("demo"), _text(_BODY)])


def _texts(content: Any) -> list[str]:
    return [block["text"] for block in content if block.get("type") == "text"]


def test_layout_a_is_a_harness_turn() -> None:
    assert classify_client_utility(_layout_a()) == "harness_turn"


def test_layout_a_with_a_trailing_reminder_is_a_harness_turn() -> None:
    body = _layout_a()
    body["messages"][0]["content"].append(_text(_REMINDER))
    assert classify_client_utility(body) == "harness_turn"


def test_layout_a_with_a_tag_block_is_a_harness_turn() -> None:
    body = _body([_tag_block("demo"), _text(_BODY)])
    assert classify_client_utility(body) == "harness_turn"


def test_layout_b_keeps_the_typed_args() -> None:
    body = _layout_b()
    assert classify_client_utility(body) is None
    kept = without_skill_load_blocks(body["messages"][0]["content"])
    assert len(kept) == 1
    assert "<command-args>fix the parser</command-args>" in kept[0]["text"]


def test_layout_c_keeps_only_the_real_prompt() -> None:
    body = _layout_c()
    assert classify_client_utility(body) is None
    assert _texts(without_skill_load_blocks(body["messages"][0]["content"])) == [
        "implement the change"
    ]


def test_layout_c_with_two_skills_keeps_only_the_real_prompt() -> None:
    content = [
        _text("implement the change"),
        _tag_block("one"),
        _text(_BODY),
        _tag_block("two"),
        _text(_BODY),
    ]
    assert classify_client_utility(_body(content)) is None
    assert without_skill_load_blocks(content) == [_text("implement the change")]


def test_layout_c_with_a_trailing_reminder_is_not_a_harness_turn() -> None:
    body = _layout_c()
    body["messages"][0]["content"].append(_text(_REMINDER))
    assert classify_client_utility(body) is None


def test_a_real_prompt_that_is_a_side_request_literal_still_classifies_after_a_skill_load() -> None:
    body = _body([_text(_BODY), _text("Describe your most recent action in 3-5 words")])
    assert classify_client_utility(body) == "side_request"


def test_a_skill_load_before_a_harness_literal_keeps_the_harness_class() -> None:
    literal = "The previous response failed to produce a valid tool call"
    body = _body([_text(_BODY), _text(literal)])
    assert classify_client_utility(body) == "harness_turn"


def test_a_quoted_prefix_is_not_dropped() -> None:
    quoted = f"The log says {_PREFIX}/w/skills/x so check it"
    content = [_text(quoted)]
    assert without_skill_load_blocks(content) is content
    assert classify_client_utility(_body(content)) is None


def test_a_prefix_without_its_trailing_space_is_not_dropped() -> None:
    content = [_text("Base directory for this skill:/w/skills/x")]
    assert without_skill_load_blocks(content) is content


def test_a_tag_block_with_args_or_over_the_length_bound_is_not_dropped() -> None:
    long_tag = _text(_tag_block("demo")["text"] + " " * 1100)
    typed = _text("<command-message>d</command-message>\n<command-args>a</command-args>")
    content = [_text("real"), long_tag, typed]
    assert without_skill_load_blocks(content) is content


def test_a_skill_format_tag_block_that_holds_typed_args_is_kept() -> None:
    typed = _text(
        "<command-message>demo</command-message>\n"
        "<command-name>/demo</command-name>\n"
        "<command-args>fix the parser</command-args>\n"
        "<skill-format>true</skill-format>"
    )
    content = [typed]
    assert without_skill_load_blocks(content) is content
    assert classify_client_utility(_body(content)) != "harness_turn"
    assert classify_client_utility(_body([typed, _text(_BODY)])) != "harness_turn"


def test_a_tag_block_at_the_length_bound_is_dropped() -> None:
    tag = _tag_block("demo")["text"]
    at_bound = _text(tag + " " * (1024 - len(tag)))
    assert len(at_bound["text"]) == 1024
    assert without_skill_load_blocks([at_bound]) == []
    assert without_skill_load_blocks([_text(at_bound["text"] + " ")]) == [
        _text(at_bound["text"] + " ")
    ]


def test_a_command_message_without_the_skill_format_tag_is_not_dropped() -> None:
    content = [_text("<command-message>demo</command-message>\n<command-name>/demo</command-name>")]
    assert without_skill_load_blocks(content) is content


def test_a_trailing_reminder_block_does_not_hide_the_body() -> None:
    content = [_text("real prompt"), _text(_BODY), _text(_REMINDER)]
    assert without_skill_load_blocks(content) == [_text("real prompt"), _text(_REMINDER)]


def test_non_text_and_malformed_blocks_stay() -> None:
    content = [
        {"type": "image"},
        {"type": "text", "text": 5},
        "not-a-dict",
        None,
        _text(_BODY),
    ]
    assert without_skill_load_blocks(content) == content[:4]


def test_identity_is_kept_when_nothing_is_dropped() -> None:
    content = [_text("one"), _text("two")]
    assert without_skill_load_blocks(content) is content
    assert without_skill_load_blocks([]) == []


def test_content_that_is_not_a_list_is_returned_unchanged() -> None:
    assert without_skill_load_blocks(_BODY) is _BODY
    assert without_skill_load_blocks(None) is None
    assert classify_client_utility(_body(_BODY)) is None


def test_a_skill_load_in_an_earlier_user_message_is_ignored() -> None:
    body = {
        "messages": [
            {"role": "user", "content": [_text(_BODY)]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "A real question"},
        ]
    }
    assert classify_client_utility(body) is None


def test_stored_skill_text_is_not_a_harness_turn_for_promotion() -> None:
    """Promotion deletes every stored row that is_harness_user_turn matches. Stored text is
    one string, so a skill-load text must stay False or that sweep would erase real history."""
    assert is_harness_user_turn("user", _BODY) is False
    assert is_harness_user_turn("user", f"implement the change\n{_BODY}") is False


def test_the_filter_is_part_of_the_public_api() -> None:
    assert api.without_skill_load_blocks is without_skill_load_blocks
    assert "without_skill_load_blocks" in api.__all__


_FILLERS = {
    "spaces": " ",
    "newlines": "\n",
    "tabs_and_spaces": " \t",
    "tag_open": "<command-message>",
    "prefix_repeat": _PREFIX,
    "angle": "<",
}
_REGEX_HOSTILE_FILLER = "<system-reminder>"


def _huge(filler: str, size: int) -> str:
    return (filler * (size // len(filler) + 1))[:size]


def _contents(huge: str) -> list[list[dict[str, str]]]:
    return [
        [_text(huge)],
        [_text(_PREFIX + huge)],
        [_text(_SKILL_TAG_OPEN + huge)],
        [_text(huge), _tag_block("demo"), _text(_PREFIX + huge)],
        [_text("real"), _text(huge)],
    ]


def _strip_all(contents: list[list[dict[str, str]]]) -> list[Any]:
    return [without_skill_load_blocks(content) for content in contents]


def _classify_all(contents: list[list[dict[str, str]]]) -> list[Any]:
    return [classify_client_utility(_body(content)) for content in contents]


def _assert_linear(work: Callable[[Any], object], build: Callable[[int], Any], size: int) -> None:
    """Fail when the CPU time of *work* grows much faster than its input, from *size* up."""
    # A rescan from each tag or block, or a backtrack over a run, takes at least 8 * 10^8 steps
    # at four times *size*. It cannot stay under the floor, so faster work needs no longer input.
    cpu_ratio.assert_grows_linearly(build, size, work, fast_is_linear=True)


@pytest.mark.parametrize("filler", [*_FILLERS.values(), _REGEX_HOSTILE_FILLER])
def test_without_skill_load_blocks_is_linear_up_to_200000_characters(filler: str) -> None:
    _assert_linear(_strip_all, lambda size: _contents(_huge(filler, size)), 50_000)


@pytest.mark.parametrize("name", sorted(_FILLERS))
def test_a_block_of_many_characters_classifies_linearly(name: str) -> None:
    _assert_linear(_classify_all, lambda size: _contents(_huge(_FILLERS[name], size)), 200_000)


def test_a_50000_character_skill_body_never_reaches_the_text_regexes() -> None:
    """The body block drops before ``strip_injected_context`` runs, so a body full of
    unclosed reminder tags costs nothing. ``tests/test_content_filters.py`` pins that the
    same text as a prompt is also linear."""

    def contents(size: int) -> list[list[dict[str, str]]]:
        huge = _huge(_REGEX_HOSTILE_FILLER, size)
        return [
            [_text(_PREFIX + huge)],
            [_text(_PREFIX + huge), _text(_REMINDER)],
            [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}, _text(_PREFIX + huge)],
        ]

    assert _classify_all(contents(50_000)) == ["harness_turn"] * 3
    _assert_linear(_classify_all, contents, 200_000)


def test_many_small_blocks_classify_linearly() -> None:
    def tags(count: int) -> list[dict[str, str]]:
        return [_text("<command-message>a</command-message><skill-format>")] * count

    def mixed(count: int) -> list[dict[str, str]]:
        return [_text("real")] + [_text(_BODY[:200])] * count

    def classify(content: list[dict[str, str]]) -> str | None:
        return classify_client_utility(_body(content))

    _assert_linear(classify, tags, 20_000)
    _assert_linear(classify, mixed, 20_000)


def test_a_50000_character_skill_body_with_no_prompt_is_a_harness_turn() -> None:
    body = _body(
        [
            {"type": "tool_result", "tool_use_id": "t", "content": "ok"},
            _text(_PREFIX + "x" * 50_000),
        ]
    )
    assert classify_client_utility(body) == "harness_turn"
