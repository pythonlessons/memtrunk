"""Quoted, short and hex secret values, temporary AWS key ids and further key names.

Each secret-shaped value is built from parts at run time, so a secret scanner finds nothing here.
The run time cases of these forms are in ``test_text_scrub_shapes.py``.
"""

from __future__ import annotations

import json

import pytest

from memtrunk_memory.shared.text_scrub import (
    REDACTED,
    scrub_for_storage,
    scrub_secret_shapes,
)

SYMBOLIC = "Zz9!" * 5
MIXED8 = "Ab3" + "defg9"
LOWER_SYMBOL = "ab1!" + "cdefghijklmn"
HEX32 = "0f1e2d3c" * 4
BASE32 = "JBSWY3DP" + "EHPK3PXP" + "2345" + "ABCD"
ASIA_ID = "ASIA" + "Q7" * 8
JWT_LIKE = "eyJ" + "a" * 20 + "." + "b" * 30 + "." + "c" * 30
AKIA_ID = "AKIA" + "Q" * 16


def _assert_hidden(text: str, expected: str) -> None:
    assert scrub_secret_shapes(text) == expected
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


def _assert_kept(text: str) -> None:
    assert scrub_secret_shapes(text) == text
    assert scrub_for_storage(text) == text


@pytest.mark.parametrize(
    "template",
    [
        'PASSWORD="{}"',
        "PASSWORD='{}'",
        "PASSWORD=`{}`",
        'password="{}" tail',
        'Password: "{}"',
        'api_key : "{}"',
        '{{"password": "{}"}}',
        '{{"Client_Secret":"{}", "a": 1}}',
        "{{'token': '{}'}}",
        '{{\\"token\\": \\"{}\\"}}',
        'export TOKEN=\\"{}\\"',
        "`SECRET`: `{}`",
        '{{"x-api-key": "{}"}}',
        'db.passwd = "{}";',
    ],
)
@pytest.mark.parametrize("value", [SYMBOLIC, MIXED8], ids=["long", "short"])
def test_a_quoted_value_is_hidden_and_the_key_and_quotes_stay(template: str, value: str) -> None:
    _assert_hidden(template.format(value), template.format(REDACTED))


def test_a_scrubbed_json_text_stays_valid_json() -> None:
    inner = json.dumps({"password": SYMBOLIC, "note": "keep"})
    text = json.dumps({"token": MIXED8, "output": inner})
    out = json.loads(scrub_for_storage(text))
    assert out["token"] == REDACTED
    assert json.loads(out["output"]) == {"password": REDACTED, "note": "keep"}


@pytest.mark.parametrize(
    "value",
    ["Ab1(x)[y]{z}<w>", "Ab1'c`defg", "Ab1\\\\cdefghij"],
    ids=["brackets", "other-quote-kinds", "backslash"],
)
def test_a_quoted_value_may_hold_characters_that_an_unquoted_value_excludes(value: str) -> None:
    _assert_hidden(f'password="{value}"', f'password="{REDACTED}"')


@pytest.mark.parametrize(
    "text",
    [
        f'password="{MIXED8} {MIXED8}"',
        f'password="{MIXED8}"{MIXED8}',
        f'password="{MIXED8}\\"{MIXED8}"',
        f'password="{MIXED8}',
        f"password=\"{MIXED8}'",
        f'password=\\\\\\"{MIXED8}\\\\\\"',
    ],
    ids=["whitespace", "own-quote", "escaped-own-quote", "unclosed", "mismatched", "twice-escaped"],
)
def test_a_quoted_form_that_is_a_documented_gap(text: str) -> None:
    out = scrub_secret_shapes(text)
    # A quote of its own kind ends the value there, so only the own-quote form is cut.
    assert out == (text.replace(MIXED8, REDACTED, 1) if f'"{MIXED8}"{MIXED8}' in text else text)


@pytest.mark.parametrize(("length", "hidden"), [(4096, True), (4097, False)])
def test_a_quoted_value_over_4096_characters_stays(length: int, hidden: bool) -> None:
    text = f'password="{("aB3" * 1400)[:length]}"'
    assert (scrub_secret_shapes(text) == f'password="{REDACTED}"') is hidden
    assert hidden or scrub_secret_shapes(text) == text


@pytest.mark.parametrize("template", ['password="{}"', 'password: "{}"', "PASSWORD={}", "token={}"])
@pytest.mark.parametrize(("length", "hidden"), [(7, False), (8, True)])
def test_a_short_value_starts_at_8_characters(template: str, length: int, hidden: bool) -> None:
    text = template.format(MIXED8[:length])
    assert (scrub_secret_shapes(text) == template.format(REDACTED)) is hidden
    assert hidden or scrub_secret_shapes(text) == text


@pytest.mark.parametrize("template", ['password="{}"', "password={}"])
@pytest.mark.parametrize(("length", "hidden"), [(15, True), (16, False)])
def test_from_16_characters_a_lower_case_key_needs_upper_lower_and_digit(
    template: str, length: int, hidden: bool
) -> None:
    text = template.format(LOWER_SYMBOL[:length])
    assert (scrub_secret_shapes(text) == template.format(REDACTED)) is hidden
    assert hidden or scrub_secret_shapes(text) == text


@pytest.mark.parametrize("symbol", list("!@#$%^&*+=~?|;"))
def test_a_strong_symbol_makes_a_short_value_look_random(symbol: str) -> None:
    value = f"abc1{symbol}def2"
    _assert_hidden(f"password={value}", f"password={REDACTED}")
    _assert_hidden(f"password='{value}'", f"password='{REDACTED}'")


@pytest.mark.parametrize("symbol", list("_-./:,"))
def test_a_weak_symbol_does_not_make_a_short_value_look_random(symbol: str) -> None:
    _assert_kept(f"password=abc1{symbol}def2")
    _assert_kept(f'password="abc1{symbol}def2"')


@pytest.mark.parametrize(
    "value",
    ["abcdefg1", "ABCDEFG1", "Abcdefgh", "1234567!", "abcdefg!"],
    ids=["lower-digit", "upper-digit", "no-digit", "no-letter-digits", "no-digit-symbol"],
)
def test_a_short_value_that_does_not_look_random_stays(value: str) -> None:
    _assert_kept(f"password={value}")
    _assert_kept(f'"password": "{value}"')


@pytest.mark.parametrize("text", [f"password: {MIXED8}", f"TOKEN : {MIXED8}"])
def test_a_short_unquoted_value_after_a_colon_stays(text: str) -> None:
    _assert_kept(text)


@pytest.mark.parametrize("tail", ["\\", "\\n", "\\r\\n", "\\tU=x"])
def test_an_escape_behind_a_short_value_stays(tail: str) -> None:
    _assert_hidden(f'"TOKEN={MIXED8}{tail}"', f'"TOKEN={REDACTED}{tail}"')
    _assert_kept(f'"TOKEN=build12{tail}"')


@pytest.mark.parametrize(
    "text",
    [
        "token=getToken2()",
        "password=Ab3defg9[0]",
        "secret=Base64Map<string>",
        "token=sha256sum0123456789abcd(data)",
    ],
    ids=["call", "subscript", "generic", "long-call"],
)
def test_an_unquoted_value_that_a_bracket_cuts_stays(text: str) -> None:
    _assert_kept(text)


@pytest.mark.parametrize(
    "template", ["{{user=bob, password={}}}", "(token={})", "[secret={}]", "<p>password={}</p>"]
)
def test_a_short_value_before_a_closing_bracket_is_hidden(template: str) -> None:
    out = scrub_secret_shapes(template.format(MIXED8))
    assert out == template.format(REDACTED)


@pytest.mark.parametrize(
    "template", ["token={}", "api_key: {}", "PASSWORD={}", 'secret="{}"', '"Token": "{}"']
)
@pytest.mark.parametrize("value", [HEX32, BASE32], ids=["hex32", "base32"])
def test_a_hex_or_base32_value_of_two_character_classes_is_hidden(
    template: str, value: str
) -> None:
    _assert_hidden(template.format(value), template.format(REDACTED))


@pytest.mark.parametrize("template", ["token={}", "token: {}", 'token="{}"', "TOKEN={}"])
@pytest.mark.parametrize(("length", "hidden"), [(19, False), (20, True)])
def test_a_hex_value_starts_at_20_characters(template: str, length: int, hidden: bool) -> None:
    text = template.format(HEX32[:length])
    assert (scrub_secret_shapes(text) == template.format(REDACTED)) is hidden
    assert hidden or scrub_secret_shapes(text) == text


@pytest.mark.parametrize(
    ("value", "hidden"),
    [
        ("a" * 17 + "123", False),
        ("a" * 16 + "1234", True),
        ("1234567890" * 2, False),
        ("abcd1234_efgh5678_ijkl", False),
    ],
    ids=["3-digits", "4-digits", "digits-only", "with-underscores"],
)
def test_the_gate_of_a_hex_value(value: str, hidden: bool) -> None:
    for text in (f"token={value}", f'token="{value}"'):
        assert (REDACTED in scrub_secret_shapes(text)) is hidden


@pytest.mark.parametrize("tail", [".", ",", ";", "&page=2", ", next", ".\\n"])
def test_punctuation_behind_a_hex_value_stays(tail: str) -> None:
    _assert_hidden(f"token={HEX32}{tail}", f"token={REDACTED}{tail}")


def test_a_secret_behind_a_hex_value_in_the_same_run_is_still_hidden() -> None:
    second = "abc1!" + "def2"
    _assert_hidden(f"?token={HEX32}&password={second}", f"?token={REDACTED}&password={REDACTED}")


def test_a_dotted_path_that_starts_with_a_long_run_stays() -> None:
    _assert_kept(f"token={HEX32}.refresh")


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        (ASIA_ID, True),
        (f"id {ASIA_ID}, ok", True),
        (ASIA_ID[:-1], False),
        (ASIA_ID + "Q", False),
        ("X" + ASIA_ID, False),
        ("7" + ASIA_ID, False),
        ("ASIB" + "Q7" * 8, False),
    ],
    ids=["alone", "prose", "15-after", "17-after", "letter-before", "digit-before", "other-prefix"],
)
def test_a_temporary_aws_key_id(text: str, hidden: bool) -> None:
    assert scrub_secret_shapes(text) == (text.replace(ASIA_ID, REDACTED) if hidden else text)


@pytest.mark.parametrize(
    "key",
    ["PASSWD", "PRIVATE_KEY", "ACCESS_KEY", "passwd", "private_key", "Access_Key", "SSH_PASSWD"],
)
@pytest.mark.parametrize("sep", ["=", ": "])
def test_a_further_key_name_hides_its_value(key: str, sep: str) -> None:
    _assert_hidden(f"{key}{sep}{SYMBOLIC}", f"{key}{sep}{REDACTED}")
    _assert_hidden(f'"{key}": "{MIXED8}"', f'"{key}": "{REDACTED}"')


@pytest.mark.parametrize("text", [f"PWD={SYMBOLIC}", f'OLDPWD="{SYMBOLIC}"'])
def test_the_shell_working_directory_is_not_a_secret(text: str) -> None:
    _assert_kept(text)


@pytest.mark.parametrize(
    ("template", "hidden"),
    [
        ('TOKEN="{}"', False),
        ('x-api-key: "{}"', True),
        ('token="{}"', False),
    ],
    ids=["upper-key", "header-name", "lower-key"],
)
def test_a_long_quoted_value_passes_the_gate_of_its_unquoted_twin(
    template: str, hidden: bool
) -> None:
    text = template.format("abcdefgh" + "12345678")
    assert (scrub_secret_shapes(text) == template.format(REDACTED)) is hidden


@pytest.mark.parametrize("template", ['token="{}"', 'password="{}"', '{{"x-api-key": "{}"}}'])
@pytest.mark.parametrize("secret", [JWT_LIKE, AKIA_ID], ids=["jwt", "akia"])
def test_a_shape_inside_a_declined_quoted_value_is_still_found(template: str, secret: str) -> None:
    _assert_hidden(template.format(secret), template.format(REDACTED))


NORMAL_TEXT = [
    "MODE=fast",
    "PYTHON_VERSION=3.14.1",
    "upgraded from 12.4.0.1 to 12.5.0",
    "token=secrets.token_urlsafe(32)",
    "password: Optional[str]",
    "PASSWORD=required",
    "api_key=settings.api_key",
    '"token": "string"',
    '{"type": "password", "name": "q"}',
    "max_tokens=2048",
    "TOKEN_COUNT=1234567890",
    'secret = load_secret("name")',
    "token: next_page_2",
    '"token": "next_page_2"',
    "API_KEY=${API_KEY}",
    "API_KEY=$OPENAI_API_KEY",
    'API_KEY="<your-key>"',
    'password="changeme"',
    "fixed in commit 9fceb02d0ae598e95dc970b74767f19372d61af8 yesterday",
    "session c6af9659-a814-4791-a3fb-45f07872a5e4 ended",
    "edit /srv/app/Service2/pkg/module_v3.py now",
    "see https://example.com/Docs2/getting-started?page=3 first",
    "TOKEN=abc",
    "AsiaPacific1 and ASIAN markets",
    "passwd: files systemd",
]

PLACEHOLDERS = [
    'API_KEY="<your-key-2>"',
    'API_KEY="${OPENAI_KEY_V2}"',
    'token="$token_v2"',
    'token="%TOKEN_V2%"',
    "TOKEN=$KEY_V2X",
    "TOKEN=<KEY-V2X>",
    "password=%DB_PASS2%",
]


@pytest.mark.parametrize("text", NORMAL_TEXT + PLACEHOLDERS)
def test_normal_text_and_placeholders_stay(text: str) -> None:
    _assert_kept(text)


def test_a_mixed_case_value_behind_a_dollar_sign_is_not_a_placeholder() -> None:
    _assert_hidden(f'password="${MIXED8}"', f'password="{REDACTED}"')


@pytest.mark.parametrize(
    "text",
    [
        f'"password": "{REDACTED}"',
        f"token='{REDACTED}'",
        f'\\"secret\\": \\"{REDACTED}\\"',
        f"token={REDACTED}&Page=2",
        f"TOKEN={REDACTED};next=1!",
        f"TOKEN={REDACTED}.",
        f"password={REDACTED}\\",
        'password="sk-' + "a" * 30 + '"',
        "password=sk-" + "a" * 30 + "&page=2X",
        'API_KEY="sk-' + "a" * 30 + '!Ab1"',
        f"Cookie: token={HEX32}; id={ASIA_ID}",
    ],
)
def test_a_second_pass_changes_no_redacted_text(text: str) -> None:
    once = scrub_for_storage(text)
    assert scrub_for_storage(once) == once
    assert scrub_secret_shapes(once) == once
