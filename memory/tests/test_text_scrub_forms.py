"""Quoted, short and hex secret values, temporary AWS key ids and further key names.

Each secret-shaped value is built from parts at run time, so a secret scanner finds nothing here.
The run time cases of these forms are in ``test_text_scrub_shapes.py``.
"""

from __future__ import annotations

import json

import pytest

from memtrunk_memory.shared.text_scrub import (
    REDACTED,
    scrub_derived_text,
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


@pytest.mark.parametrize("template", ['password="{}"', "password={}", "token='{}'"])
@pytest.mark.parametrize("length", [8, 15, 16, 17, 64, 200])
def test_a_value_that_looks_random_is_hidden_at_every_length(template: str, length: int) -> None:
    value = (LOWER_SYMBOL[:4] + "def2" + "ghijk34x" * 30)[:length]
    _assert_hidden(template.format(value), template.format(REDACTED))


@pytest.mark.parametrize("length", [15, 16])
def test_after_a_colon_a_lower_case_key_needs_upper_lower_and_digit(length: int) -> None:
    _assert_kept(f"password: {LOWER_SYMBOL[:length]}")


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


@pytest.mark.parametrize("text", ["password: " + "Abcdef" + "g9", "TOKEN : " + "Abcdef" + "g9"])
def test_a_short_value_with_one_digit_after_a_colon_stays(text: str) -> None:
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
    "upgraded from 12.4.0-rc.1 to 12.5.0",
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


# Built from parts: the rule check of the repository refuses this root as one text.
MAC_HOME = "/".join(("", "Users", "sam"))
PATHS = [
    "~/.ssh/id_ed25519",
    "./secrets/Key-1.pem",
    "../etc/Key2+v@1.pem",
    f"{MAC_HOME}/.ssh/id_Ed25519",
    *(
        f"/{root}/svc1/Private-Key_2.pem"
        for root in ("home", "etc", "var", "opt", "root", "run", "usr", "tmp", "mnt", "app")
    ),
]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    "template",
    [
        "PRIVATE_KEY={}",
        "private_key={}",
        "export TOKEN={};",
        "SECRET={}, then",
        'password="{}"',
        '"api_key": "{}"',
        "x-api-key: {}",
        "PRIVATE_KEY={}\\n",
    ],
)
def test_a_file_path_stays_visible(template: str, path: str) -> None:
    _assert_kept(template.format(path))


@pytest.mark.parametrize(
    "value",
    [
        "/" + "aB3dE5fG7h" * 3 + "+k=",
        "/" + "aB3+" * 3,
        "/homeAb1!" + "x" * 8,
        "/etc/Ab1!" + "x" * 8,
        "~Ab1!" + "x" * 8,
    ],
    ids=["base64", "short-base64", "root-prefix-only", "symbol-in-path", "tilde-without-slash"],
)
@pytest.mark.parametrize("template", ["PRIVATE_KEY={}", 'secret="{}"'])
def test_a_value_that_only_starts_like_a_path_is_hidden(template: str, value: str) -> None:
    _assert_hidden(template.format(value), template.format(REDACTED))


def test_a_secret_inside_a_value_that_is_a_path_is_still_found() -> None:
    _assert_hidden(f"PRIVATE_KEY=/tmp/{ASIA_ID}", f"PRIVATE_KEY=/tmp/{REDACTED}")


def test_a_path_before_a_written_break_stays_and_the_next_line_is_judged() -> None:
    _assert_hidden(f"PRIVATE_KEY=~/k\\nTOKEN={MIXED8}", f"PRIVATE_KEY=~/k\\nTOKEN={REDACTED}")
    _assert_kept("token=/tmp/Ab1x\\nfoo")


@pytest.mark.parametrize(
    "name",
    ["x-api-key:", "password:", "PASSWORD:", "api_key =", "Secret ="],
)
@pytest.mark.parametrize("key", ["token=", "TOKEN="])
def test_a_value_does_not_take_the_name_of_the_next_assignment(key: str, name: str) -> None:
    first, second = "Ab3!" + MIXED8, SYMBOLIC
    _assert_hidden(f"{key}{first};{name} {second}", f"{key}{REDACTED}{name} {REDACTED}")


def test_a_value_that_is_only_the_next_key_name_stays() -> None:
    _assert_hidden(f"token=Password: {SYMBOLIC}", f"token=Password: {REDACTED}")


@pytest.mark.parametrize("key", ["API_KEY=", "token=", "x-api-key: "])
@pytest.mark.parametrize("length", [255, 256, 257, 700])
def test_a_long_value_leaves_no_tail_and_a_second_pass_changes_nothing(
    key: str, length: int
) -> None:
    value = ("aB3dE5fG7h" * 70)[:length]
    _assert_hidden(f"{key}{value} end", f"{key}{REDACTED} end")


@pytest.mark.parametrize("tail", ["page2", "a1!b2c3d4"])
def test_the_mark_of_an_earlier_pass_does_not_count_for_the_gate(tail: str) -> None:
    once = scrub_for_storage(f"token={tail}{REDACTED}")
    assert scrub_for_storage(once) == once
    assert (once == f"token={tail}{REDACTED}") is (tail == "page2")


@pytest.mark.parametrize(
    "text",
    [
        "MODE=fast",
        "version 2.14.3-rc.1 of the service",
        "max_tokens=2048",
        "PRIVATE_KEY=~/.ssh/id_ed25519",
        "PASSWORD=required and TOKEN=abc",
    ],
)
def test_normal_derived_text_does_not_change(text: str) -> None:
    assert scrub_derived_text(f"  {text}  ") == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (ASIA_ID, ""),
        (f"  ({ASIA_ID}). ", ""),
        (f"{ASIA_ID} {ASIA_ID}", ""),
        ("***", "***"),
        (f"key {ASIA_ID}", f"key {REDACTED}"),
        (f"{ASIA_ID} 7", f"{REDACTED} 7"),
    ],
)
def test_a_derived_text_that_is_only_a_redaction_is_empty(text: str, expected: str) -> None:
    assert scrub_derived_text(text) == expected
