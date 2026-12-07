"""The ``judgePromptVersion`` query field of the usefulness summary and stats reads."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from memtrunk_memory.admin.wire import UsefulnessDaysQuery, UsefulnessStatsQuery

_MODELS = (UsefulnessDaysQuery, UsefulnessStatsQuery)


@pytest.mark.parametrize("model", _MODELS)
def test_the_field_is_optional_and_defaults_to_none(model) -> None:
    assert model.model_validate({}).judgePromptVersion is None
    assert model.model_validate({"judgePromptVersion": None}).judgePromptVersion is None


@pytest.mark.parametrize("model", _MODELS)
@pytest.mark.parametrize(
    "version",
    ["v3", "extended-v1", "ext.2:beta_1", "A", "0", "a" * 96, "1.2.3", "x:y", "Ab_9.-:"],
)
def test_a_plain_version_label_is_accepted_unchanged(model, version: str) -> None:
    assert model.model_validate({"judgePromptVersion": version}).judgePromptVersion == version


@pytest.mark.parametrize("model", _MODELS)
@pytest.mark.parametrize(
    "version",
    [
        "",
        " ",
        " v3",
        "v3 ",
        "v 3",
        "v3\n",
        "\nv3",
        "v3\t",
        "a" * 97,
        "a" * 50_000,
        "v3;drop",
        "v3/../x",
        "v3'",
        'v3"',
        "v3%20",
        "v3é",
        "в3",
        "v3​",
        "v3\x00",
        "ｖ３",
    ],
)
def test_a_string_outside_the_pattern_or_the_length_cap_is_rejected(model, version: str) -> None:
    with pytest.raises(ValidationError) as caught:
        model.model_validate({"judgePromptVersion": version})
    assert [error["loc"] for error in caught.value.errors()] == [("judgePromptVersion",)]


@pytest.mark.parametrize("model", _MODELS)
@pytest.mark.parametrize("value", [3, 3.5, True, ["v3"], {"a": "b"}])
def test_a_non_string_is_rejected(model, value) -> None:
    with pytest.raises(ValidationError):
        model.model_validate({"judgePromptVersion": value})


def test_the_new_field_leaves_the_other_query_fields_as_they_were() -> None:
    days = UsefulnessDaysQuery.model_validate({"days": "7", "judgePromptVersion": "v3"})
    assert (days.days, days.judgePromptVersion) == (7, "v3")
    stats = UsefulnessStatsQuery.model_validate(
        {"days": 7, "configFingerprint": "abc", "judgePromptVersion": "v3"}
    )
    assert (stats.days, stats.configFingerprint, stats.judgePromptVersion) == (7, "abc", "v3")
    assert UsefulnessDaysQuery.model_validate({}).days == 30
    assert UsefulnessStatsQuery.model_validate({}).configFingerprint is None
