"""Short unquoted values after ``:``, texts that stay, and JSON texts that stay valid.

Each secret-shaped value is built from parts at run time, so a secret scanner finds nothing here.
"""

from __future__ import annotations

import json

import pytest

from memtrunk_memory.shared.text_scrub import REDACTED, scrub_for_storage, scrub_secret_shapes

# Upper, lower and three digits.
RANDOM12 = "Zq8v" + "T2mL" + "p4Xw"


def _assert_hidden(text: str, expected: str) -> None:
    assert scrub_secret_shapes(text) == expected
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


def _assert_kept(text: str) -> None:
    assert scrub_secret_shapes(text) == text
    assert scrub_for_storage(text) == text


@pytest.mark.parametrize("template", ["password: {}", "Token : {}", "db_secret: {} at the host"])
@pytest.mark.parametrize(
    "value",
    [RANDOM12, "Ab1" + "cdef2", "abc!" + "12de", "abcdefg" + "|12", "Abcdefg" + "42"],
    ids=["mixed", "upper-lower-2-digits", "strong-symbol", "symbol-last", "digits-at-the-end"],
)
def test_a_random_short_value_after_a_colon_is_hidden(template: str, value: str) -> None:
    _assert_hidden(template.format(value), template.format(REDACTED))


@pytest.mark.parametrize(
    "text",
    [
        "password: Optional[str]",
        "token: next_page_2",
        "password: string",
        "token: Base64Url",
        "token: base64Url",
        "def f(token: Base64Url, size: int)",
        "secret: Argon2Hash",
        "password: SecretStr",
        "token: 12:30:45",
        "token: 2026-01-02",
        "token: v1.24.3",
        "token: 8f3a2c1b9d",
        "token: user-1234",
        "password: " + "Abcdef" + "g4",
        "password: " + "abc12def",
        "PASSWORD: ${DB_PW_12}",
        "password: %DB_PW_12%",
        "token: /etc/k12/Ab34x",
        "password: hashPw12(raw)",
    ],
)
def test_a_plain_text_after_a_colon_stays(text: str) -> None:
    _assert_kept(text)


@pytest.mark.parametrize(("length", "hidden"), [(7, False), (8, True), (15, True), (16, False)])
def test_the_colon_rule_covers_8_to_15_characters(length: int, hidden: bool) -> None:
    # A lower-case key, two digits and a strong symbol, but no upper-case letter.
    text = "password: " + ("ab!12" + "cdefghijklm")[:length]
    assert (scrub_secret_shapes(text) == f"password: {REDACTED}") is hidden
    assert hidden or scrub_secret_shapes(text) == text


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        (f"x-api-key: {RANDOM12}", True),
        ("X-API-Key: " + "node2abc", False),
        ("x-api-key: " + "getKey12(x)", False),
        ("x-api-key: ${API_KEY_12}", False),
    ],
)
def test_a_short_header_value_follows_the_colon_rule(text: str, hidden: bool) -> None:
    expected = text.replace(RANDOM12, REDACTED) if hidden else text
    assert scrub_secret_shapes(text) == expected


@pytest.mark.parametrize(
    "text",
    ['PASSWORD="Prod-Cluster"', 'SECRET: "Main_Vault"', 'x-api-key: "node2abc"'],
)
def test_a_quoted_word_under_16_characters_stays(text: str) -> None:
    _assert_kept(text)


def test_a_value_under_8_characters_before_a_written_escape_stays() -> None:
    _assert_kept("TOKEN=Ab1\\nmore")


@pytest.mark.parametrize(
    "plain",
    [
        f"PASSWORD={RANDOM12}\\",
        f"PASSWORD={RANDOM12}\\\\",
        f"PASSWORD={RANDOM12}!{RANDOM12}\\",
        f"password={RANDOM12}{RANDOM12}\\",
        f'say "PASSWORD={RANDOM12}{RANDOM12}" now',
        f"x-api-key: {RANDOM12}{RANDOM12}\\",
        f"token={'aB3' * 90}\\",
        f"password: {RANDOM12}\\",
        f'secret="{RANDOM12}\\',
    ],
    ids=["short", "two", "long", "lower-key", "quote", "header", "over-256", "colon", "open-quote"],
)
def test_a_json_text_stays_valid(plain: str) -> None:
    once = scrub_for_storage(json.dumps({"k": plain}))

    assert REDACTED in json.loads(once)["k"]
    assert RANDOM12 not in once and "aB3aB3" not in once
    assert scrub_for_storage(once) == once
