"""Secret-shape scrub: non-prefix credential shapes for text stored verbatim.

Idempotence is pinned on the fixed corpus below, not as a universal property: a redaction can
leave text that a later pass reads differently.
"""

from __future__ import annotations

import base64
import re
import time
from collections.abc import Callable

import pytest

from memtrunk_memory.shared.text_scrub import (
    REDACTED,
    scrub_for_storage,
    scrub_secret_shapes,
    scrub_secrets_text,
)
from tests import _cpu_ratio as cpu_ratio

HEX32_DOTTED = "ab12" * 8 + "." + "z" * 20
JWT_LIKE = "eyJ" + "a" * 20 + "." + "b" * 30 + "." + "c" * 30
AKIA_LIKE = "AKIA" + "Q" * 16
PEM_LIKE = (
    "-----BEGIN RSA PRIVATE KEY-----\n" + ("M" * 64 + "\n") * 3 + "-----END RSA PRIVATE KEY-----"
)
URL_USERINFO_PASSWORD = "p" * 24
PROXY_TOKEN_LIKE = "Aa0" * 14 + "A"
AWS_SECRET_VALUE = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
BASIC_CREDENTIALS = base64.b64encode(b"alice:hunter2hunter2").decode()
VENDOR_TOKENS = [
    "ghp_" + "a1B2" * 9,
    "gho_" + "a1B2" * 9,
    "ghu_" + "a1B2" * 9,
    "ghs_" + "a1B2" * 9,
    "ghr_" + "a1B2" * 9,
    "github_pat_" + "a1B2" * 9,
    "glpat-" + "a1B2" * 5,
    "xoxa-" + "a1B2" * 9,
    "xoxb-" + "a1B2" * 9,
    "xoxp-" + "a1B2" * 9,
    "xoxr-" + "a1B2" * 9,
]


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        pytest.param(f"the api key is {HEX32_DOTTED} in config", HEX32_DOTTED, id="dotted-hex"),
        pytest.param(f"token: {JWT_LIKE} end", JWT_LIKE, id="jwt"),
        pytest.param(f"aws key {AKIA_LIKE} here", AKIA_LIKE, id="akia"),
        pytest.param(f"cert:\n{PEM_LIKE}\ndone", PEM_LIKE, id="pem-block"),
        *[pytest.param(f"use {t} now", t, id=t.split("_")[0].split("-")[0]) for t in VENDOR_TOKENS],
    ],
)
def test_whole_match_shapes_redacted_and_prose_kept(text: str, secret: str) -> None:
    out = scrub_secret_shapes(text)
    assert secret not in out
    assert REDACTED in out
    prefix, _, suffix = text.partition(secret)
    assert out.startswith(prefix)
    assert out.endswith(suffix)


def test_pem_without_footer_redacts_header_and_following_body() -> None:
    body = "-----BEGIN PRIVATE KEY-----\n" + "M" * 64 + "\nrest of the message"
    out = scrub_secret_shapes(body)
    assert "M" * 64 not in out
    assert "-----BEGIN" not in out


def test_url_userinfo_password_redacted_scheme_user_host_survive() -> None:
    text = f"connect to https://svc-user:{URL_USERINFO_PASSWORD}@internal.example.com/path now"
    out = scrub_secret_shapes(text)
    assert URL_USERINFO_PASSWORD not in out
    assert "https://svc-user:" in out
    assert "@internal.example.com/path" in out


def test_kv_secret_value_redacted_key_name_survives() -> None:
    value = "Zz9!" * 5
    out = scrub_secret_shapes(f"export API_KEY={value} please")
    assert value not in out
    assert f"API_KEY={REDACTED}" in out


@pytest.mark.parametrize(
    "key",
    [
        "PASSWORD",
        "SECRET",
        "TOKEN",
        "API_KEY",
        "APIKEY",
        "AUTH_TOKEN",
        "SECRET_KEY",
        "SECRET_ACCESS_KEY",
    ],
)
def test_kv_every_key_name_and_colon_separator(key: str) -> None:
    value = "Zz9!" * 5
    out = scrub_secret_shapes(f"{key}: {value}")
    assert value not in out
    assert out.startswith(f"{key}: ")


def test_kv_low_entropy_value_survives() -> None:
    text = "export API_KEY=aaaaaaaaaaaaaaaaaaaa please"
    assert scrub_secret_shapes(text) == text


def test_proxy_token_url_segment_redacted_host_and_path_survive() -> None:
    text = f"point ANTHROPIC_BASE_URL at https://gateway.example.com/{PROXY_TOKEN_LIKE}/v1/messages"
    out = scrub_secret_shapes(text)
    assert PROXY_TOKEN_LIKE not in out
    assert "https://gateway.example.com/" in out
    assert out.endswith("/v1/messages")


def test_proxy_token_must_be_exactly_43_chars() -> None:
    for token in (PROXY_TOKEN_LIKE[:-1], PROXY_TOKEN_LIKE + "A"):
        text = f"https://gateway.example.com/{token}/v1/messages"
        assert scrub_secret_shapes(text) == text


@pytest.mark.parametrize(
    "token",
    ["a" * 43, "1" * 43, "aB" * 21 + "c", "a1" * 21 + "b", "a-" * 21 + "b"],
    ids=[
        "lower-only",
        "digits-only",
        "two-classes-letters",
        "two-classes-lower-digit",
        "lower-symbol",
    ],
)
def test_low_entropy_43_char_proxy_segment_survives(token: str) -> None:
    text = f"https://gateway.example.com/{token}/v1/messages"
    assert scrub_secret_shapes(text) == text


def test_three_character_classes_make_a_43_char_proxy_segment_redacted() -> None:
    assert len(PROXY_TOKEN_LIKE) == 43
    text = f"https://gateway.example.com/{PROXY_TOKEN_LIKE}/v1/messages"
    assert scrub_secret_shapes(text) == f"https://gateway.example.com/{REDACTED}/v1/messages"


def _jwt(first: int, second: int, third: int) -> str:
    return f"eyJ{'a' * first}.{'b' * second}.{'c' * third}"


def test_a_jwt_at_the_minimum_segment_lengths_is_redacted() -> None:
    assert scrub_secret_shapes(f"t {_jwt(5, 8, 8)} e") == f"t {REDACTED} e"


@pytest.mark.parametrize(
    "lengths", [(4, 8, 8), (5, 7, 8), (5, 8, 7)], ids=["header", "body", "sig"]
)
def test_a_jwt_one_below_a_minimum_segment_length_survives(lengths: tuple[int, int, int]) -> None:
    text = f"t {_jwt(*lengths)} e"
    assert scrub_secret_shapes(text) == text


def _pem(window: int, *, footer: bool) -> str:
    """A private key whose body window (what the pattern may consume before the footer) is *window* chars."""
    return (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        + "M" * (window - 1)
        + ("-----END RSA PRIVATE KEY-----" if footer else "")
    )


def test_a_pem_body_window_of_4096_chars_is_redacted_with_its_footer() -> None:
    assert scrub_secret_shapes(_pem(4096, footer=True)) == REDACTED


def test_a_pem_body_window_beyond_4096_chars_leaves_the_tail_and_footer_unredacted() -> None:
    assert scrub_secret_shapes(_pem(4096 + 904, footer=False)) == REDACTED + "M" * 904
    assert scrub_secret_shapes(_pem(4097, footer=True)) == (
        REDACTED + "M" + "-----END RSA PRIVATE KEY-----"
    )


def test_a_pem_body_stops_at_its_own_footer_and_leaves_following_text() -> None:
    assert scrub_secret_shapes(_pem(64, footer=True) + " tail") == f"{REDACTED} tail"


def test_exactly_32_hex_chars_before_a_dotted_token_are_redacted() -> None:
    text = f"key {'a' * 32}.{'z' * 20} end"
    assert scrub_secret_shapes(text) == f"key {REDACTED} end"
    assert scrub_secret_shapes(f"g{'a' * 32}.{'z' * 20}") == f"g{REDACTED}"


@pytest.mark.parametrize("hex_run", [31, 33, 40, 64], ids=["31", "33", "git-sha40", "sha256"])
def test_a_hex_run_that_is_not_exactly_32_before_a_dotted_token_survives(hex_run: int) -> None:
    text = f"key {'a' * hex_run}.{'z' * 20} end"
    assert scrub_secret_shapes(text) == text


@pytest.mark.parametrize(("tail", "redacted"), [(15, False), (16, True), (128, True)])
def test_the_dotted_token_after_32_hex_chars_needs_at_least_16_chars(
    tail: int, redacted: bool
) -> None:
    text = f"{'a' * 32}.{'z' * tail}"
    assert (scrub_secret_shapes(text) == REDACTED) is redacted


def test_vendor_token_inside_low_entropy_kv_is_still_redacted() -> None:
    token = "ghp_" + "a" * 30
    out = scrub_secret_shapes(f"TOKEN={token}")
    assert token not in out


BENIGN = [
    pytest.param("c6af9659-a814-4791-a3fb-45f07872a5e4", id="uuid-v4"),
    pytest.param("a" * 40, id="git-sha40"),
    pytest.param("commit 9fceb02d0ae598e95dc970b74767f19372d61af8 on develop", id="git-sha-prose"),
    pytest.param("f" * 64, id="sha256-no-key-context"),
    pytest.param("see RFC-422 for details", id="document-number"),
    pytest.param("cg_live_" + "a" * 6, id="display-prefix"),
    pytest.param("data:image/png;base64," + "AAAA" * 20, id="data-uri"),
    pytest.param("/srv/app/service/pkg/billing/module.py", id="posix-path"),
    pytest.param("/var/cache/module/" + "ab12" * 8 + ".json", id="hashed-filename"),
    pytest.param("helperTokenTtlMin=5", id="mixed-case-setting-name"),
    pytest.param("token=secrets.token_urlsafe(32)", id="source-code-snippet"),
    pytest.param("password=getpass.getpass()", id="lower-key-source-snippet"),
    pytest.param("postgresql+asyncpg://localhost:5432/memtrunk", id="pg-dsn-no-userinfo"),
    pytest.param("consolidate_to_procedural_and_semantic_rows", id="long-identifier"),
    pytest.param("bumped to 2.14.3", id="semver"),
    pytest.param("ghp_short and glpat-tiny and xoxb-no", id="short-vendor-prefix"),
    pytest.param("the ghp_ prefix marks a GitHub token", id="vendor-prefix-in-prose"),
    pytest.param("The quick brown fox jumps over the lazy dog. " * 20, id="prose"),
    pytest.param("https://example.com/docs/getting-started/overview", id="plain-url"),
    pytest.param("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----", id="public-cert"),
]


@pytest.mark.parametrize("text", BENIGN)
def test_benign_text_unchanged(text: str) -> None:
    assert scrub_secret_shapes(text) == text
    assert scrub_for_storage(text) == text


SECRET_CORPUS = [
    f"x {HEX32_DOTTED} y",
    f"jwt {JWT_LIKE}.",
    f"{AKIA_LIKE}",
    f"a\n{PEM_LIKE}\nb",
    f"https://u:{URL_USERINFO_PASSWORD}@h.example.com/p",
    "PASSWORD=" + "Zz9!" * 5,
    f"see https://gw.example.com/{PROXY_TOKEN_LIKE}?x=1",
    "TOKEN=" + VENDOR_TOKENS[0],
    f"Authorization: Bearer {'x' * 30} and {JWT_LIKE} and {AKIA_LIKE}",
    "sk-" + "a" * 30 + " " + VENDOR_TOKENS[5],
    f"https://user:sk-{'a' * 30}@host.example.com/",
    f"AWS_SECRET_ACCESS_KEY={AWS_SECRET_VALUE} x-api-key: 9f8e7d6c5b4a39281706f5e4d3c2b1a0",
    f"Authorization: Basic {BASIC_CREDENTIALS} and client_secret=Zz9!Zz9!Zz9!Zz9!Zz9!",
]


@pytest.mark.parametrize("text", SECRET_CORPUS + [p.values[0] for p in BENIGN])
def test_scrub_for_storage_is_idempotent_on_the_corpus(text: str) -> None:
    once = scrub_for_storage(text)
    assert scrub_for_storage(once) == once
    assert scrub_secret_shapes(once) == once


def test_scrub_for_storage_runs_both_passes() -> None:
    prefixed = "sk-" + "a" * 30
    out = scrub_for_storage(f"{prefixed} and {AKIA_LIKE}")
    assert prefixed not in out
    assert AKIA_LIKE not in out
    assert out.count(REDACTED) == 2


def test_empty_text_passthrough() -> None:
    assert scrub_secret_shapes("") == ""
    assert scrub_for_storage("") == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("here is sk-" + "a" * 30 + " ok", f"here is {REDACTED} ok"),
        ("Authorization: Bearer " + "x" * 30, f"Authorization: {REDACTED}"),
        ("the display prefix is sk-short for reference", None),
        ("run task_1234567890abcdefghij now", None),
        ("flag risk-1234567890abcdefghij here", None),
        (f"my key {AKIA_LIKE} stays", None),
        (f"https://u:{URL_USERINFO_PASSWORD}@h.example.com", None),
        ("PASSWORD=" + "Zz9!" * 5, None),
    ],
)
def test_existing_prefix_scrub_behaviour_unchanged(text: str, expected: str | None) -> None:
    assert scrub_secrets_text(text) == (text if expected is None else expected)


@pytest.mark.parametrize(
    ("text", "secret", "kept"),
    [
        (f"AWS_SECRET_ACCESS_KEY={AWS_SECRET_VALUE}", AWS_SECRET_VALUE, "AWS_SECRET_ACCESS_KEY="),
        (
            f"aws_secret_access_key = {AWS_SECRET_VALUE}",
            AWS_SECRET_VALUE,
            "aws_secret_access_key =",
        ),
        ("SECRET_KEY=Zz9!Zz9!Zz9!Zz9!Zz9!", "Zz9!Zz9!Zz9!Zz9!Zz9!", "SECRET_KEY="),
        ("DJANGO_SECRET_KEY: Zz9!Zz9!Zz9!Zz9!Zz9!", "Zz9!Zz9!Zz9!Zz9!Zz9!", "DJANGO_SECRET_KEY:"),
        ("CLIENT_SECRET=Zz9!Zz9!Zz9!Zz9!Zz9!", "Zz9!Zz9!Zz9!Zz9!Zz9!", "CLIENT_SECRET="),
        ("client_secret=Zz9!Zz9!Zz9!Zz9!Zz9!", "Zz9!Zz9!Zz9!Zz9!Zz9!", "client_secret="),
        ("Password: Zz9!Zz9!Zz9!Zz9!Zz9!", "Zz9!Zz9!Zz9!Zz9!Zz9!", "Password:"),
        ("db_password=Pa55w0rdPa55w0rd99", "Pa55w0rdPa55w0rd99", "db_password="),
        ("api_key = 9f8e7d6c5b4aXY281706f5e4", "9f8e7d6c5b4aXY281706f5e4", "api_key ="),
        (
            "X-API-Key: 9f8e7d6c5b4a39281706f5e4d3c2b1a0",
            "9f8e7d6c5b4a39281706f5e4d3c2b1a0",
            "X-API-Key:",
        ),
        ("x-api-key: ab12cd34ef56ab12cd34", "ab12cd34ef56ab12cd34", "x-api-key:"),
        ("X-API-KEY:ab12cd34ef56ab12cd34", "ab12cd34ef56ab12cd34", "X-API-KEY:"),
        (f"Authorization: Basic {BASIC_CREDENTIALS}", BASIC_CREDENTIALS, "Authorization: Basic "),
        (f"authorization:basic  {BASIC_CREDENTIALS}", BASIC_CREDENTIALS, "authorization:basic"),
        (
            f'-H "AUTHORIZATION: BASIC {BASIC_CREDENTIALS}"',
            BASIC_CREDENTIALS,
            '-H "AUTHORIZATION: BASIC',
        ),
    ],
    ids=[
        "aws-upper",
        "aws-lower",
        "secret-key",
        "prefixed-secret-key",
        "client-secret-upper",
        "client-secret-lower",
        "password-title-case",
        "prefixed-password-lower",
        "api-key-lower",
        "x-api-key-header",
        "x-api-key-lower-header",
        "x-api-key-no-space",
        "basic",
        "basic-lower-wide-gap",
        "basic-curl-header",
    ],
)
def test_widened_credential_forms_are_redacted_and_the_key_name_survives(
    text: str, secret: str, kept: str
) -> None:
    out = scrub_secret_shapes(text)
    assert secret not in out
    assert REDACTED in out
    assert kept in out
    assert scrub_for_storage(text) == out


def test_a_basic_credential_whose_decoded_form_is_not_user_and_password_survives() -> None:
    no_colon = base64.b64encode(b"alicehunter2hunter2").decode()
    binary = base64.b64encode(bytes(range(1, 20)) + b":x").decode()
    for value in (no_colon, binary, "authentication", "AAAAAAAA", "a" * 9):
        text = f"Authorization: Basic {value}"
        assert scrub_secret_shapes(text) == text, value


def test_a_urlsafe_and_unpadded_basic_credential_is_redacted() -> None:
    raw = b"svc?>:pass~~>>word99"
    for encoded in (
        base64.urlsafe_b64encode(raw).decode(),
        base64.b64encode(raw).decode().rstrip("="),
    ):
        out = scrub_secret_shapes(f"Authorization: Basic {encoded} tail")
        assert out == f"Authorization: Basic {REDACTED} tail"


@pytest.mark.parametrize(
    "key", ["token: ", "secret=", "x-api-key: ", "Authorization: Basic ", "api_key = "]
)
@pytest.mark.parametrize("secret", [JWT_LIKE, AKIA_LIKE, HEX32_DOTTED], ids=["jwt", "akia", "hex"])
def test_a_shape_behind_a_gated_key_is_still_found_when_the_gate_declines_the_value(
    key: str, secret: str
) -> None:
    out = scrub_secret_shapes(f"{key}{secret} tail")
    assert secret not in out
    assert out.endswith(" tail")


def test_a_url_password_behind_a_declined_key_value_is_still_redacted() -> None:
    text = f"token=https://svc-user:{URL_USERINFO_PASSWORD}@internal.example.com/path"
    out = scrub_secret_shapes(text)
    assert URL_USERINFO_PASSWORD not in out
    assert out.startswith("token=https://svc-user:")


def test_a_shape_behind_a_declined_upper_case_key_value_is_still_found() -> None:
    out = scrub_secret_shapes(f"TOKEN={'a' * 16}{AKIA_LIKE} tail")
    assert AKIA_LIKE not in out
    assert out == f"TOKEN={'a' * 16}{REDACTED} tail"


def test_a_shape_inside_a_declined_proxy_token_segment_is_still_found() -> None:
    segment = "a" * 23 + AKIA_LIKE
    assert len(segment) == 43
    out = scrub_secret_shapes(f"https://gateway.example.com/{segment}/v1/messages")
    assert AKIA_LIKE not in out
    assert out == f"https://gateway.example.com/{'a' * 23}{REDACTED}/v1/messages"


@pytest.mark.parametrize(("length", "redacted"), [(15, False), (16, True)])
def test_a_lower_case_key_value_needs_at_least_16_chars(length: int, redacted: bool) -> None:
    # One digit, so the rule for a short value after ":" does not apply.
    text = f"token: {('aB3' + 'cDe' * 5)[:length]}"
    assert (scrub_secret_shapes(text) == f"token: {REDACTED}") is redacted
    assert redacted or scrub_secret_shapes(text) == text


@pytest.mark.parametrize(
    "value",
    ["AbCdEfGhIjKlMnOpQr", "abcdef0123456789xyz", "ABCDEF0123456789XYZ"],
    ids=["no-digit", "no-upper-case", "no-lower-case"],
)
def test_a_lower_case_key_value_missing_one_of_upper_lower_digit_survives(value: str) -> None:
    text = f"token={value}"
    assert scrub_secret_shapes(text) == text
    assert scrub_secret_shapes("token=aB3" + value[3:]) == f"token={REDACTED}"


@pytest.mark.parametrize("bracket", list("()[]{}<>"))
def test_a_lower_case_key_value_stops_at_a_bracket_so_a_call_expression_survives(
    bracket: str,
) -> None:
    text = f"token=aB3aB3aB3a{bracket}aB3aB3aB3a"
    assert scrub_secret_shapes(text) == text


def test_a_lower_case_key_value_without_a_bracket_is_redacted_at_the_same_length() -> None:
    assert scrub_secret_shapes("token=aB3aB3aB3a_aB3aB3aB3a") == f"token={REDACTED}"


def test_an_upper_case_key_value_may_contain_brackets() -> None:
    assert scrub_secret_shapes("TOKEN=aB3aB3aB3a(aB3aB3aB3a)") == f"TOKEN={REDACTED}"


def test_x_api_key_header_requires_a_colon_separator() -> None:
    text = "X-API-Key=9f8e7d6c5b4a39281706f5e4d3c2b1a0"
    assert scrub_secret_shapes(text) == text


@pytest.mark.parametrize(
    ("prefix", "redacted"),
    [
        ("x-api-key: ", True),
        (" x-api-key: ", True),
        ("xx-x-api-key: ", True),
        ("_x-api-key: ", True),
        ("(x-api-key: ", True),
        ("ax-api-key: ", False),
        ("9X-API-KEY: ", False),
    ],
)
def test_x_api_key_header_needs_a_non_alphanumeric_left_boundary(
    prefix: str, redacted: bool
) -> None:
    text = f"{prefix}9f8e7d6c5b4a39281706f5e4d3c2b1a0"
    assert (scrub_secret_shapes(text) == f"{prefix}{REDACTED}") is redacted
    assert redacted or scrub_secret_shapes(text) == text


@pytest.mark.parametrize(
    ("prefix", "redacted"),
    [
        ("Authorization: Basic ", True),
        (" authorization: basic ", True),
        ("X-Authorization: Basic ", True),
        ("Proxy-Authorization: Basic ", True),
        ("_Authorization: Basic ", True),
        ("Xauthorization: Basic ", False),
        ("1Authorization: Basic ", False),
    ],
)
def test_basic_credential_needs_a_non_alphanumeric_left_boundary(
    prefix: str, redacted: bool
) -> None:
    text = f"{prefix}{BASIC_CREDENTIALS}"
    assert (scrub_secret_shapes(text) == f"{prefix}{REDACTED}") is redacted
    assert redacted or scrub_secret_shapes(text) == text


def _basic_value(encoded_len: int) -> str:
    return base64.b64encode(b"user:" + b"p" * (encoded_len * 3 // 4 - 5)).decode()


def test_a_basic_value_of_512_chars_is_redacted_whole() -> None:
    value = _basic_value(512)
    assert len(value) == 512
    assert (
        scrub_secret_shapes(f"Authorization: Basic {value}") == f"Authorization: Basic {REDACTED}"
    )


def test_a_basic_value_beyond_512_chars_leaves_its_tail_unredacted() -> None:
    value = _basic_value(516)
    assert len(value) == 516
    assert scrub_secret_shapes(f"Authorization: Basic {value}") == (
        f"Authorization: Basic {REDACTED}{value[512:]}"
    )


WIDENED_BENIGN = [
    pytest.param("the secret key is rotated every quarter", id="prose-secret-key"),
    pytest.param(
        "secret_key_ref = other_value_that_is_long_enough", id="identifier-secret-key-ref"
    ),
    pytest.param("rotate the SECRET_KEY_REF setting when you deploy", id="upper-identifier-suffix"),
    pytest.param("send x-api-key with every request", id="x-api-key-without-value"),
    pytest.param("curl -H 'x-api-key' https://api.example.com/v1", id="x-api-key-quoted-name-only"),
    pytest.param("x-api-key: YOUR_API_KEY_HERE_PLEASE", id="x-api-key-placeholder-no-digit"),
    pytest.param("x-api-key: <your-anthropic-api-key>", id="x-api-key-angle-placeholder"),
    pytest.param("x-api-key: short1", id="x-api-key-short-value"),
    pytest.param("authorization: basic authentication is the scheme", id="prose-basic-auth"),
    pytest.param("Authorization: Basic base64(user:password)", id="basic-docs-placeholder"),
    pytest.param("Authorization: Basic <credentials>", id="basic-angle-placeholder"),
    pytest.param("the Authorization header carries Basic or Bearer values", id="header-in-prose"),
    pytest.param("password = getpass.getpass('Password: ')", id="getpass-call"),
    pytest.param("token = request.headers.get_token_v2", id="identifier-with-digit-and-dots"),
    pytest.param("token=secrets.token_urlsafe(32)", id="token-urlsafe-call"),
    pytest.param("auth_token: Annotated[str, Field(min_length=1)]", id="typed-field"),
    pytest.param("Password: hunter2", id="short-password"),
    pytest.param("Password: Correct-Horse-Battery-Staple", id="long-no-digit-passphrase"),
    pytest.param("clientSecret=Zz9!Zz9!Zz9!Zz9!Zz9!", id="camel-case-key-not-covered"),
    pytest.param("max_tokens=4096 and mytoken=Zz9!Zz9!Zz9!Zz9!", id="token-inside-other-words"),
]


@pytest.mark.parametrize("text", WIDENED_BENIGN)
def test_widened_patterns_leave_benign_near_misses_unchanged(text: str) -> None:
    assert scrub_secret_shapes(text) == text
    assert scrub_for_storage(text) == text


def test_the_documented_gaps_stay_gaps() -> None:
    for text in ("password=abc123", "clientSecret=Zz9!Zz9!Zz9!Zz9!", "password := Zz9!Zz9!Zz9!"):
        assert scrub_secret_shapes(text) == text
    docstring = scrub_secret_shapes.__doc__ or ""
    for gap in ("under 8 characters", "letters only", "camelCase", "curl -u"):
        assert gap in docstring


SCALE_DOWN = 4
MAX_TIME_RATIO = cpu_ratio.MAX_RATIO
MIN_SMALL_SECONDS = 0.03
MAX_DOUBLINGS = 6
TIMING_RUNS = 4

Builder = Callable[[int], str]


def _cpu_seconds(scrub: Callable[[str], object], text: str) -> float:
    """One run, in CPU seconds of the calling thread.

    A loaded host stretches wall time, not CPU time. The scrub runs in the calling thread, so the
    thread clock is the right one. The process clock also counts a thread that an earlier test
    left running in the same worker, and that thread makes the small measurement too large."""
    start = time.thread_time()
    scrub(text)
    return time.thread_time() - start


def scaling_measure(
    build: Builder, count: int, scrub: Callable[[str], object] = scrub_for_storage
) -> tuple[float, float, float]:
    """Thread CPU seconds at ``count // 4``, thread CPU seconds at ``count``, and their ratio.

    Both inputs come from one builder, so they share a shape and differ only in size. Linear work
    gives a ratio near 4 and quadratic work a ratio near 16. The ratio divides by the small time
    or by ``cpu_ratio.FLOOR_SEC``, whichever is larger, so a run too fast to time cannot give a
    huge ratio.

    Each time is the fastest of its runs. The runs of the two sizes alternate: a round takes
    ``SCALE_DOWN`` small runs and one large run, because a small run costs about a quarter of a
    large one. ``cpu_ratio.settle`` runs ``TIMING_RUNS`` rounds, and more while the ratio is too
    high. A short slow burst of a shared host then does not decide the ratio. Three small runs in a
    row would sit inside one burst, and the inflated small time would hide quadratic growth.
    """
    small_text, large_text = build(count // SCALE_DOWN), build(count)

    def one_round() -> tuple[float, float]:
        small = min(_cpu_seconds(scrub, small_text) for _ in range(SCALE_DOWN))
        return small, _cpu_seconds(scrub, large_text)

    return cpu_ratio.settle(one_round, TIMING_RUNS)


def calibrated_count(build: Builder, scrub: Callable[[str], object], start: int = 8_000) -> int:
    """The first size, doubled from *start*, whose small input takes ``MIN_SMALL_SECONDS``.

    A small input of a few milliseconds lets host noise decide the ratio. At 30 ms one burst of a
    shared runner is small against the measured time. The size no longer depends on the speed of
    the host. The probe runs the small input only and stops after ``MAX_DOUBLINGS`` doublings.
    """
    count = start
    for _ in range(MAX_DOUBLINGS):
        if min(_cpu_seconds(scrub, build(count // SCALE_DOWN)) for _ in range(SCALE_DOWN)) >= (
            MIN_SMALL_SECONDS
        ):
            break
        count *= 2
    return count


def assert_scales_linearly(
    build: Builder, count: int, scrub: Callable[[str], object] = scrub_for_storage
) -> None:
    """Fail when the time grows much faster than the size, or when one scrub looks hung.

    A ratio under ``MAX_TIME_RATIO`` (8) passes. Linear work stays near 4, and ``scaling_measure``
    repeats a noisy run. Quadratic work reaches 16, so it fails. The test first raises *count*
    until the small input takes ``MIN_SMALL_SECONDS``, so noise cannot decide the ratio. The wall
    clock is not used and no absolute bound depends on the CPU, apart from the loose hang ceiling
    that no runner comes near.
    """
    count = calibrated_count(build, scrub, count)
    small, large, ratio = scaling_measure(build, count, scrub)
    detail = f"{small:.4f}s at {count // SCALE_DOWN}, {large:.4f}s at {count}, ratio {ratio:.1f}"
    assert ratio < MAX_TIME_RATIO, detail
    assert large < cpu_ratio.HANG_CEILING_SEC, detail


WIDENED_CASES = [
    pytest.param(lambda n: "x-api-key:" + " " * n, 100_000, id="x-api-key-then-whitespace"),
    pytest.param(lambda n: "x-api-key: " + "a1" * n, 50_000, id="x-api-key-long-value"),
    pytest.param(lambda n: ("x-api-key: " + "a" * 15 + " ") * n, 9000, id="x-api-key-near-miss"),
    pytest.param(lambda n: "X-API-KEY" * n, 12_000, id="x-api-key-repeated"),
    pytest.param(
        lambda n: "Authorization:" + " " * n + "Basic", 100_000, id="authorization-then-whitespace"
    ),
    pytest.param(lambda n: "Authorization: Basic " + "A" * n, 100_000, id="basic-long-value"),
    pytest.param(
        lambda n: "Authorization: Basic " + "A" * n + "=" * (n // 2),
        100_000,
        id="basic-long-padding",
    ),
    pytest.param(
        lambda n: ("Authorization: Basic " + "A" * 7 + " ") * n, 6000, id="basic-near-miss"
    ),
    pytest.param(lambda n: "Authorization: Basic " * n, 6000, id="basic-prefix-repeated"),
    pytest.param(lambda n: "Authorization" * n, 8000, id="authorization-repeated"),
    pytest.param(lambda n: "password" + " " * n + "=", 100_000, id="lower-key-then-whitespace"),
    pytest.param(lambda n: "password=" + "a1B2" * n, 50_000, id="lower-key-long-value"),
    pytest.param(lambda n: ("password=" + "a1B" * 5 + " ") * n, 7000, id="lower-key-near-miss"),
    pytest.param(lambda n: "secret_access_key" * n, 7000, id="aws-key-name-repeated"),
    pytest.param(lambda n: "SECRET_ACCESS_KEY=" * n, 7000, id="aws-key-name-repeated-with-sep"),
    pytest.param(lambda n: "Token=(" * n, 15_000, id="lower-key-bracket-run"),
    pytest.param(lambda n: "Token=" * n, 20_000, id="declined-value-resume-chain"),
    pytest.param(lambda n: "TOKEN=" * n, 20_000, id="upper-key-declined-value-resume-chain"),
    pytest.param(lambda n: "TOKEN=a " * n, 14_000, id="upper-key-short-value-chain"),
    pytest.param(lambda n: "token=token=token=Ab" * n, 6000, id="declined-value-nested-keys"),
    pytest.param(
        lambda n: "Authorization: Basic " * n + "x-api-key:" * (n * 5 // 3),
        3000,
        id="mixed-gated-keys",
    ),
    pytest.param(lambda n: 'token="' + "a" * n, 100_000, id="quoted-unclosed"),
    pytest.param(lambda n: ('token="' + "a" * 4000 + " ") * n, 26, id="quoted-long-near-miss"),
    pytest.param(lambda n: ('token="$' + "A" * 4000 + '!" ') * n, 26, id="quoted-near-placeholder"),
    pytest.param(lambda n: 'token="' * n, 15_000, id="quoted-opener-repeated"),
    pytest.param(lambda n: '"password": "' * n, 8000, id="json-opener-repeated"),
    pytest.param(lambda n: 'token=\\"' * n, 13_000, id="escaped-opener-repeated"),
    pytest.param(lambda n: "token=\"token='token=`" * n, 5000, id="quoted-overlapping-kinds"),
    pytest.param(lambda n: 'token=\\"' + "\\" * n, 100_000, id="quoted-backslash-run"),
    pytest.param(lambda n: 'password="aaaaaaaa" ' * n, 5000, id="quoted-declined-chain"),
    pytest.param(lambda n: "password=Ab1!efgh " * n, 6000, id="short-value-chain"),
    pytest.param(lambda n: "password=abcdefgh " * n, 6000, id="short-declined-chain"),
    pytest.param(lambda n: ("token=" + "a1" * 9 + "a ") * n, 4000, id="hex-19-near-miss"),
    pytest.param(lambda n: "token=" + "1" * n, 100_000, id="hex-digits-only"),
]


@pytest.mark.parametrize(("build", "count"), WIDENED_CASES)
def test_widened_patterns_scale_linearly_on_100k_chars(build: Builder, count: int) -> None:
    assert len(build(count)) >= 100_000
    assert_scales_linearly(build, count)


ADVERSARIAL = [
    pytest.param(lambda n: " " * n, 100_000, id="whitespace"),
    pytest.param(lambda n: "=" * n, 100_000, id="equals-run"),
    pytest.param(lambda n: "A" * n, 100_000, id="upper-run"),
    pytest.param(lambda n: "a" * n, 100_000, id="hex-run"),
    pytest.param(lambda n: "TOKEN" + " " * n + "=", 100_000, id="key-then-whitespace"),
    pytest.param(lambda n: "TOKEN=" + " " * n, 100_000, id="kv-then-whitespace"),
    pytest.param(
        lambda n: "-----BEGIN RSA PRIVATE KEY-----" + ("x" * 79 + "\n") * n, 1300, id="pem-no-end"
    ),
    pytest.param(lambda n: "-----BEGIN " + "A" * n, 100_000, id="unterminated-pem-header"),
    pytest.param(lambda n: "-----BEGIN PRIVATE KEY-----" * n, 4000, id="pem-header-repeated"),
    pytest.param(lambda n: "://" * n, 33_000, id="many-scheme-separators"),
    pytest.param(lambda n: "a://" * n, 25_000, id="many-scheme-hosts"),
    pytest.param(lambda n: "a:" * n, 50_000, id="colon-run"),
    pytest.param(lambda n: ("user:" + "p" * 10 + "@") * n, 6000, id="at-run"),
    pytest.param(lambda n: ("eyJ" + "a" * 10 + ".") * n, 7000, id="jwt-near-miss"),
    pytest.param(lambda n: ("TOKEN=" + "a" * 10 + " ") * n, 7000, id="kv-near-miss"),
    pytest.param(lambda n: ("https://host/" + "a" * 42 + " ") * n, 5000, id="proxy-near-miss"),
    pytest.param(lambda n: "https://" + "h" * n, 100_000, id="long-host"),
    pytest.param(lambda n: "ghp_" * n, 25_000, id="vendor-prefix-repeated"),
    pytest.param(lambda n: "ghp_" + "a" * n, 100_000, id="vendor-long-body"),
    pytest.param(lambda n: "sk-" * n, 33_000, id="prefix-pass-repeated"),
    pytest.param(lambda n: "ASIA" * n, 25_000, id="asia-repeated"),
    pytest.param(lambda n: ("ASIA" + "Q" * 15 + " ") * n, 3000, id="asia-near-miss"),
    pytest.param(lambda n: "PRIVATE_KEY=" * n, 9000, id="private-key-repeated"),
    pytest.param(lambda n: "access_key:" * n, 10_000, id="access-key-repeated"),
    pytest.param(lambda n: "passwd=" * n, 15_000, id="passwd-repeated"),
]


@pytest.mark.parametrize(("build", "count"), ADVERSARIAL)
def test_adversarial_input_scales_linearly(build: Builder, count: int) -> None:
    assert len(build(count)) >= 50_000
    assert_scales_linearly(build, count)


def _quadratic_scrub(text: str) -> str:
    """A stand-in for a regression: this pattern retries the run of "a" from every start."""
    return REDACTED if re.search(r"a*b", text) else text


def test_the_scaling_guard_fails_for_a_quadratic_scrub() -> None:
    with pytest.raises(AssertionError, match=r"ratio (\d+)\.\d") as caught:
        assert_scales_linearly(lambda n: "a" * n, 8_000, _quadratic_scrub)
    assert float(caught.value.args[0].split("ratio ")[1].split()[0]) > MAX_TIME_RATIO


def test_the_scaling_guard_passes_for_a_linear_scrub_even_when_it_is_fast() -> None:
    assert_scales_linearly(lambda n: "a" * n, 100_000, str.upper)
    assert_scales_linearly(lambda n: "a" * n, 100_000, lambda text: sum(map(ord, text)))
