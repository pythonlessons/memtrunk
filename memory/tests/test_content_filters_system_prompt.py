"""Tests for classify_client_utility on a helper that its system prompt identifies."""

from __future__ import annotations

import pytest

from memtrunk_memory.shared.content_filters import classify_client_utility, is_harness_user_turn

# The opening sentence of the progress-label helper, written out here and not read from the module.
_LABEL_PROMPT = (
    "You write a 3-5 word progress label for a background agent, "
    "from short notes about what it is doing."
)
_LABEL_NOTES = "Reading the router module, then running its tests"


def _user(content):
    return {"messages": [{"role": "user", "content": content}]}


def _with_system(system, content=_LABEL_NOTES):
    return {"system": system, "messages": [{"role": "user", "content": content}]}


def _text_block(text):
    return {"type": "text", "text": text}


@pytest.mark.parametrize(
    "system",
    [
        _LABEL_PROMPT,
        f"{_LABEL_PROMPT}\nReply with the label only.",
        [_text_block(_LABEL_PROMPT)],
        [_text_block("x-client: header"), _text_block(f"{_LABEL_PROMPT} Be brief.")],
        [{"type": "image"}, "stray", _text_block(_LABEL_PROMPT)],
    ],
    ids=["string", "string-with-more", "one-block", "after-another-block", "after-odd-blocks"],
)
def test_the_progress_label_system_prompt_is_a_side_request(system):
    assert classify_client_utility(_with_system(system)) == "side_request"


@pytest.mark.parametrize(
    "system",
    [
        None,
        "",
        [],
        5,
        {"text": _LABEL_PROMPT},
        [None, 5, {"type": "text"}, {"type": "text", "text": 5}],
        f"You are a coding agent. {_LABEL_PROMPT}",
        [_text_block(f"Never say: {_LABEL_PROMPT}")],
        _LABEL_PROMPT[:-3],
    ],
)
def test_another_or_a_malformed_system_prompt_keeps_the_turn_normal(system):
    assert classify_client_utility(_with_system(system)) is None


def test_a_user_who_quotes_the_progress_label_prompt_has_a_normal_turn():
    assert classify_client_utility(_user(_LABEL_PROMPT)) is None
    assert classify_client_utility(_with_system("You are a coding agent.", _LABEL_PROMPT)) is None
    assert not is_harness_user_turn("user", _LABEL_PROMPT)


def test_an_unrelated_system_prompt_keeps_the_class_of_the_user_turn():
    harness = _with_system("You are a coding agent.", "The previous response failed to produce a valid tool call")
    assert classify_client_utility(harness) == "harness_turn"
