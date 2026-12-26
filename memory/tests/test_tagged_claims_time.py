"""The provenance check of a digest reply takes linear time and reads any text of a conversation.

Each timed case takes well under one second. A quadratic form of it takes many seconds. The limit
is in processor time, so a busy host does not fail it.
"""

from __future__ import annotations

import time

import pytest

from memtrunk_memory.ingestion import summarizer, tagged_claims

LIMIT_SEC = 3.0


def _prompt(text: str) -> str:
    return summarizer._digest_user_prompt(summarizer._neutralize_digest_tags(text), "")


@pytest.mark.parametrize(
    "text",
    [
        "<fact " * 10_000 + ">" + "." * 200_000 + "</fact>",
        "a" + "\u0301\u0316" * 100_000,
        "a" + "&#769;&#790;" * 100_000,
        "a" + "\uff9e\u0316" * 100_000,
    ],
    ids=[
        "many_openings_before_one_long_run",
        "a_long_run_of_combining_marks",
        "marks_written_as_references",
        "marks_that_only_their_plain_form_shows",
    ],
)
def test_the_check_takes_linear_time(text):
    prompt = _prompt(text)
    start = time.process_time()

    summarizer._forged_digest_values(prompt)

    assert time.process_time() - start < LIMIT_SEC


@pytest.mark.parametrize("digits", ["1" * 5_000, "0" * 5_000 + "65"], ids=["large", "zeros"])
def test_a_long_character_reference_does_not_end_the_digest(digits):
    reply = f"<digest><summary>The user talked about &#{digits}; today.</summary></digest>"

    parsed = summarizer.parse_digest_xml(reply, prompt=_prompt(f"see &#{digits}; here"))

    assert parsed["summary"].startswith("The user talked about")


def test_a_reference_with_leading_zeros_keeps_its_character():
    assert tagged_claims.claim_key("&#0000000000065;pple") == "apple"


def test_a_few_marks_on_one_letter_stay():
    assert tagged_claims.claim_key("a" + "\u0316" * 30) == "a" + "\u0316" * 30
