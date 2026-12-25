"""The scrub in encoded text: JSON, ``repr``, percent-encoding and terminal color codes.

Every secret shape here is built at run time from parts, so the repository secret scan finds no
credential in this file.
"""

from __future__ import annotations

import ast
import base64
import json
import random
from collections.abc import Callable, Iterator

import pytest
from test_text_scrub_shapes import assert_scales_linearly

from memtrunk_memory.shared.text_scrub import REDACTED, scrub_for_storage

SECRET = "Zz9!" + "Qq7#Ww5$Ee3%"
BODY = "a1B2" * 9
HEX = "ab12cd34" * 3
BASIC = base64.b64encode(b"alice:" + b"hunter2" * 2).decode()
KEY_NAMES = [
    "PASSWORD",
    "PASSWD",
    "SECRET_ACCESS_KEY",
    "SECRET_KEY",
    "SECRET",
    "TOKEN",
    "API_KEY",
    "APIKEY",
    "AUTH_TOKEN",
    "PRIVATE_KEY",
    "ACCESS_KEY",
]
PREFIXES = [
    "sk-",
    "sk_",
    "cg_" + "live_",
    *(f"gh{kind}_" for kind in "pousr"),
    "github_" + "pat_",
    "gl" + "pat-",
    *("xo" + f"x{kind}-" for kind in "abpr"),
]
PEM_BODY = "M" * 64
PEM = "-----BEGIN " + "PRIVATE KEY-----" + PEM_BODY + "-----END " + "PRIVATE KEY-----"
PGP_HEADER = "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----"
PGP_FOOTER = "-----END PGP " + "PRIVATE KEY BLOCK-----"
PGP = f"{PGP_HEADER}\n\n{PEM_BODY}\n=abcd\n{PGP_FOOTER}"
PROXY_TOKEN = "Aa0" * 14 + "A"
_LONG = "a1B2" * 64


def _forms() -> Iterator[tuple[str, str, str]]:
    """``(id, text, secret)`` for each form that the scrub finds."""
    for prefix in PREFIXES:
        yield prefix, prefix + BODY, prefix + BODY
    yield "bearer", "Bearer " + BODY, BODY
    dotted = "ab12" * 8 + "." + "z" * 20
    yield "dotted-hex", dotted, dotted
    jwt = "ey" + "J" + "a" * 20 + "." + "b" * 30 + "." + "c" * 30
    yield "jwt", jwt, jwt
    for prefix in ("AK" + "IA", "AS" + "IA"):
        yield prefix, prefix + "Q7" * 8, prefix + "Q7" * 8
    yield "pem", PEM, PEM_BODY
    yield "pgp", PGP, PEM_BODY
    password = SECRET.replace("#", "x")
    yield "url-userinfo", f"https://user:{password}@h.example.com/p", password
    yield "proxy-url", "https://gw.example.com/" + PROXY_TOKEN, PROXY_TOKEN
    for name in KEY_NAMES:
        for key in (name, name.lower(), name.title()):
            yield f"{key}=", f"{key}={SECRET}", SECRET
            yield f"{key}:", f"{key}: {SECRET}", SECRET
    yield "quoted", f'password="{SECRET}"', SECRET
    yield "json-pair", f'"password": "{SECRET}"', SECRET
    yield "header", "X-API-" + f"Key: {HEX}", HEX
    yield "header-quoted", f'x-api-key="{HEX}"', HEX
    yield "basic", f"Authorization: Basic {BASIC}", BASIC


FORMS = list(_forms())
FORM_PARAMS = [pytest.param(text, secret, id=name) for name, text, secret in FORMS]
_CONTROLS = ["n", "t", "r", "b", "f", "u000a", "u000A", "u0009", "u001b", "u0085", "u2028"]
_CONTROLS += ["x0a", "x1b", "x85", "xa0", "u00a0", "U0000000a"]
ESCAPES = [
    slashes + name
    for slashes in ("\\", "\\\\")
    for name in [*_CONTROLS, "r" + "\\" * len(slashes) + "n"]
]


@pytest.mark.parametrize(("text", "secret"), FORM_PARAMS)
def test_a_secret_is_hidden_around_every_escape(text: str, secret: str) -> None:
    """At the start of a line, after a space and directly behind the escape. The escape and the
    text on both sides stay, and a second pass changes nothing."""
    hidden = scrub_for_storage(text)
    assert secret not in hidden and REDACTED in hidden
    for escape in ESCAPES:
        for before in ("", f"line one{escape} ", f"line one{escape}"):
            out = scrub_for_storage(f"{before}{text}{escape}next line")
            assert out == f"{before}{hidden}{escape}next line", (escape, before)
            assert scrub_for_storage(out) == out, (escape, before)


# What can stand directly before a secret: real characters first, then written sequences.
BEFORE = [
    "\n",
    "\r\n",
    "\t",
    "\b",
    "\f",
    "\v",
    "\a",
    "\0",
    "\x01",
    "\xa0",
    "\u200b",
    "\U0001f600",
    '"',
    "'",
    *ESCAPES,
    r"\v",
    r"\a",
    r"\0",
    "%0A",
    "%3d",
    "\x1b[0m",
    "\x1b[K",
    "\x1b[38;5;196m",
    r"\033[32m",
]


def _encoded(text: str) -> Iterator[tuple[str, int, Callable[[str], str]]]:
    """*text* as it is, then through ``json.dumps`` and through ``repr`` one to three times. The
    last item of each tuple reads one level back."""
    yield text, 0, str
    for encode, decode in ((json.dumps, json.loads), (repr, ast.literal_eval)):
        out = text
        for level in range(1, 4):
            out = encode(out)
            yield out, level, decode


@pytest.mark.parametrize(("text", "secret"), FORM_PARAMS)
def test_a_secret_is_hidden_at_every_position_of_encoded_text(text: str, secret: str) -> None:
    for before in BEFORE:
        for encoded, level, decode in _encoded(before + text):
            # A quoted value inside quotes that are escaped twice is a documented gap.
            if '"' in text and decode is json.loads and level > 1:
                continue
            out = scrub_for_storage(encoded)
            assert secret not in out, (before, encoded)
            for _ in range(level):
                out = decode(out)


@pytest.mark.parametrize("before", ["\\012", "%250A", "\x1b[2J"])
def test_the_documented_borders_that_stay_gaps(before: str) -> None:
    text = before + "sk-" + BODY
    assert scrub_for_storage(text) == text


@pytest.mark.parametrize(
    "gap",
    [" ", "\n", "%20", "%09", "%0A", "%0d", r"\n", r"\r\n", r"\t", r"\f", r"\v", r"\\n", "%20 "],
)
def test_the_gap_behind_bearer_can_be_written(gap: str) -> None:
    assert scrub_for_storage(f"x Bearer{gap}{BODY} y") == f"x {REDACTED} y"


@pytest.mark.parametrize(
    "first",
    [
        pytest.param("Bearer ", id="doubled-word"),
        pytest.param("Bearer x.", id="word-inside-a-short-match"),
        pytest.param(r"line one\nBearer ", id="doubled-word-behind-an-escape"),
    ],
)
def test_a_second_bearer_is_read_when_the_first_one_takes_no_token(first: str) -> None:
    out = scrub_for_storage(f"{first}Bearer {BODY} end")
    assert out == f"{first}{REDACTED} end"


@pytest.mark.parametrize("gap", [" " * 20, " \r\n%0A"])
def test_a_long_first_bearer_match_takes_the_token_behind_its_last_word(gap: str) -> None:
    assert scrub_for_storage(f"x Bearer{gap}Bearer {BODY} end") == f"x {REDACTED} end"


@pytest.mark.parametrize("gap", [r"\n", r"\\n", r"\\\\n"])
@pytest.mark.parametrize(("size", "hidden"), [(9, False), (10, True)])
def test_the_length_rule_does_not_count_backslashes(gap: str, size: int, hidden: bool) -> None:
    text = "Bearer" + gap + "s" * size
    assert scrub_for_storage(text) == (REDACTED if hidden else text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(f"a\n{PGP}\nb", id="real-lines"),
        pytest.param(f"a\n{PGP_HEADER}\nVersion: 1\n\n{PEM_BODY}\n{PGP_FOOTER}\nb", id="headers"),
    ],
)
def test_a_pgp_private_key_block_is_hidden_with_header_and_footer(text: str) -> None:
    assert scrub_for_storage(text) == f"a\n{REDACTED}\nb"
    assert json.loads(scrub_for_storage(json.dumps(text))) == f"a\n{REDACTED}\nb"


@pytest.mark.parametrize(
    ("lines", "hidden"),
    [pytest.param(100, True, id="a-large-key"), pytest.param(260, False, id="beyond-the-bound")],
)
def test_a_long_pgp_block_is_hidden_up_to_its_bound(lines: int, hidden: bool) -> None:
    body = (PEM_BODY + "\n") * lines
    out = scrub_for_storage(f"{PGP_HEADER}\n\n{body}{PGP_FOOTER}")
    assert (out == REDACTED) is hidden
    assert out.startswith(REDACTED) and (PGP_FOOTER in out) is not hidden


def test_a_pgp_private_key_block_without_a_footer_is_hidden() -> None:
    assert scrub_for_storage(f"a {PGP_HEADER}\n{PEM_BODY}") == f"a {REDACTED}"


@pytest.mark.parametrize("escape", [r"\x0a", r"\xa0", r"\u00a0", r"\U0000000a", r"\\x0a"])
def test_an_unquoted_value_ends_at_each_form_of_a_written_break(escape: str) -> None:
    out = scrub_for_storage(f"password={SECRET}{escape}next line")
    assert out == f"password={REDACTED}{escape}next line"


@pytest.mark.parametrize("sequence", [r"\x41", r"\U00000041", "%0A", r"\v", r"\a", r"\0"])
def test_an_unquoted_value_keeps_what_is_no_written_break(sequence: str) -> None:
    assert scrub_for_storage(f"password={SECRET}{sequence}tail") == f"password={REDACTED}"


@pytest.mark.parametrize(("text", "secret"), FORM_PARAMS)
def test_scrubbed_json_gives_the_scrub_of_the_decoded_text(text: str, secret: str) -> None:
    for gap in ("\n", "\r\n", "\t", "\f"):
        for decoded in (text + gap + "next line", f"line one{gap}{text}{gap}next line"):
            out = json.loads(scrub_for_storage(json.dumps(decoded)))
            assert secret not in out
            assert out == scrub_for_storage(decoded), decoded


@pytest.mark.parametrize(("text", "secret"), FORM_PARAMS)
def test_json_inside_json_stays_valid_and_hides_the_secret(text: str, secret: str) -> None:
    decoded = f"line one\n{text}\nnext line"
    out = scrub_for_storage(json.dumps(json.dumps(decoded)))
    # A quoted value inside quotes that are escaped twice stays, as the documented gaps say.
    if '"' not in text:
        assert json.loads(json.loads(out)) == scrub_for_storage(decoded)
    else:
        json.loads(json.loads(out))


NORMAL_TEXT = [
    r"C:\new\task",
    r"C:\temp\sk-tools\readme",
    r"C:\new\tokens\risk-score-report-2024",
    "a task-force reviews the risk-score of the flask-application-server",
    r"\bsk-[A-Za-z0-9]{20,}",
    r"\bsk_[a-z]+",
    r"\bBearer\s+[A-Za-z0-9._\-]+",
    r"\newcommand{\token}[1]{\textbf{#1}}",
    r'name = "\nsk-learn"',
    r"print('\nPassword: ')",
    r"prompt = 'token:\n' + value",
    r"print('\nPASSWORD=\n')",
    r"password=/etc/app/Key9\nNext",
    r"password=abc\nnext",
    r"password:\n\n\n\n next",
    r"password:\u000a\u000a next",
    r"password=/etc/app/Key9\\\\nNext",
    r"password=\nAbc12345(x)",
    r"Bearer\nscheme",
    r"\bBearer [a-z]+",
    "100% sure of the risk-score [mean] of each task-force; 5m later",
]


@pytest.mark.parametrize("text", NORMAL_TEXT)
def test_normal_text_with_backslashes_stays(text: str) -> None:
    assert scrub_for_storage(text) == text
    encoded = json.dumps(text)
    assert scrub_for_storage(encoded) == encoded


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(r"C:\new\nsk-" + BODY, r"C:\new\n" + REDACTED, id="path-folder"),
        pytest.param(r"\bsk-" + BODY, r"\b" + REDACTED, id="regex-with-a-key"),
        pytest.param(r"C:\Temp\Nsk-" + BODY, r"C:\Temp\N" + REDACTED, id="upper-case-letter"),
        pytest.param(r"C:\dir\ask-" + BODY, r"C:\dir\a" + REDACTED, id="folder-that-starts-with-a"),
        pytest.param("100%ofsk-" + BODY, "100%of" + "sk-" + BODY, id="percent-without-a-byte"),
    ],
)
def test_an_ambiguous_text_with_a_key_form_is_hidden(text: str, expected: str) -> None:
    assert scrub_for_storage(text) == expected


def _lines(*lines: str, escape: str = r"\n") -> str:
    return escape.join(lines)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            _lines(f"API_KEY={SECRET}", "PORT=8080", "REGION=eu-west-1", "DEBUG=True"),
            _lines(f"API_KEY={REDACTED}", "PORT=8080", "REGION=eu-west-1", "DEBUG=True"),
            id="plain-lines-stay",
        ),
        pytest.param(
            _lines(f"API_KEY={SECRET}", "/opt/sam/File9.txt"),
            _lines(f"API_KEY={REDACTED}", "/opt/sam/File9.txt"),
            id="path-line-stays",
        ),
        pytest.param(
            _lines(f"API_KEY={SECRET}", f"DB_PASSWORD={SECRET}", "done"),
            _lines(f"API_KEY={REDACTED}", f"DB_PASSWORD={REDACTED}", "done"),
            id="a-known-key-is-read-on-its-own",
        ),
        pytest.param(
            _lines(f"API_KEY={SECRET}", "Ab1!x"),
            _lines(f"API_KEY={REDACTED}", "Ab1!x"),
            id="a-short-random-line-stays",
        ),
        pytest.param(
            _lines(f"API_KEY={SECRET}", f"Authorization: Basic {BASIC}"),
            _lines(f"API_KEY={REDACTED}", f"Authorization: Basic {REDACTED}"),
            id="a-header-line-is-read-on-its-own",
        ),
        pytest.param(
            _lines("API_KEY=" + "ab12cd34ef56gh78", "next"),
            _lines(f"API_KEY={REDACTED}", "next"),
            id="only-the-whole-value-passes-the-gate",
        ),
        pytest.param(
            _lines("password=Ab1efgh1", "call(x)"),
            _lines(f"password={REDACTED}", "call(x)"),
            id="a-bracket-on-the-next-line",
        ),
        pytest.param(
            _lines("secret=", SECRET, "next"),
            _lines("secret=", REDACTED, "next"),
            id="the-break-behind-the-separator-stays",
        ),
        pytest.param(
            _lines("password:", "", "Ab1efgh1"),
            _lines("password:", "", REDACTED),
            id="only-the-text-behind-the-breaks-passes-the-gate",
        ),
        pytest.param(
            "secret=\\\\u2028\\\\\\\\n" + SECRET,
            "secret=\\\\u2028\\\\\\\\n" + REDACTED,
            id="breaks-of-two-levels-are-no-part-of-the-value",
        ),
        pytest.param(
            _lines("password=", "secret=", f"DB_TOKEN: {SECRET}"),
            _lines("password=", "secret=", f"DB_TOKEN: {REDACTED}"),
            id="breaks-alone-are-never-replaced",
        ),
        pytest.param(
            f"TOKEN={REDACTED}{REDACTED};Page2",
            f"TOKEN={REDACTED}{REDACTED}",
            id="two-marks-hide-the-rest",
        ),
        pytest.param(
            "TOKEN=\\u2028" + REDACTED + REDACTED,
            "TOKEN=\\u2028" + REDACTED + REDACTED,
            id="two-marks-behind-a-break-stay",
        ),
        pytest.param(
            _lines("password=", "secret=", f"DB_TOKEN: {SECRET}", escape=r"\u2028"),
            _lines("password=", "secret=", f"{REDACTED}TOKEN: {REDACTED}", escape=r"\u2028"),
            id="breaks-with-digits-alone-are-never-replaced",
        ),
        pytest.param(
            "secret=\\\\u2028\\\\\\\\nabc1!def",
            "secret=\\\\u2028\\\\\\\\n" + REDACTED,
            id="breaks-that-look-random-do-not-end-the-gate",
        ),
        pytest.param(
            f"password={_LONG}xy;api_key: {SECRET}",
            f"password={REDACTED}api_key: {REDACTED}",
            id="a-long-value-stops-before-a-joined-key",
        ),
        pytest.param(
            _lines("", f"Bearer SECRET_KEY={SECRET}"),
            _lines("", REDACTED),
            id="a-prefix-hides-a-value-that-goes-on",
        ),
        pytest.param(
            f"token={'ab12' * 8};page=2abc\\nnext",
            f"token={REDACTED};page=2abc\\nnext",
            id="a-hex-value-ends-at-punctuation",
        ),
        pytest.param(
            _lines("", f"Bearer {PEM}"),
            _lines("", f"{REDACTED}{REDACTED}"),
            id="a-prefix-leaves-the-block-header",
        ),
        pytest.param(
            _lines("x-api-key: " + HEX, "abc123"),
            _lines("x-api-key: " + REDACTED, "abc123"),
            id="header-value",
        ),
        pytest.param(
            f"password={SECRET}" + r"\u001b[0m",
            f"password={REDACTED}" + r"\u001b[0m",
            id="terminal-colour",
        ),
        pytest.param(
            _lines("password=" + "a1B2" * 100, "next line"),
            _lines(f"password={REDACTED}", "next line"),
            id="long-value",
        ),
        pytest.param(
            _lines("password=" + "a1B2" * 64, "next line"),
            _lines(f"password={REDACTED}", "next line"),
            id="value-of-exactly-256-characters",
        ),
        pytest.param(
            _lines(f"Bearer SECRET_TOKEN: {SECRET}", "end"),
            _lines(f"{REDACTED}TOKEN: {REDACTED}", "end"),
            id="prefix-token-that-ends-in-a-key-name",
        ),
        pytest.param(
            _lines("", "gh" + f"p_{BODY}_token={SECRET}"),
            _lines("", f"{REDACTED}token={REDACTED}"),
            id="host-token-that-ends-in-a-key-name",
        ),
        pytest.param(
            f"API_KEY={SECRET};Authorization: Basic {BASIC}",
            f"API_KEY={REDACTED}Authorization: Basic {REDACTED}",
            id="a-value-stops-before-a-joined-header",
        ),
        pytest.param(
            f'API_KEY={SECRET};x-api-key=\\"{HEX}\\"',
            f'API_KEY={REDACTED}x-api-key=\\"{REDACTED}\\"',
            id="a-value-stops-before-a-key-with-an-escaped-quote",
        ),
    ],
)
def test_a_written_break_ends_an_unquoted_value(text: str, expected: str) -> None:
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


@pytest.mark.parametrize(
    "tail",
    [
        pytest.param(f"DB_PASS={SECRET}", id="value-of-an-unknown-key"),
        pytest.param(SECRET, id="random-line"),
        pytest.param("fsk" + "a1B2" * 6 + ":", id="random-name"),
        pytest.param("0123456789" * 2, id="long-run-of-digits"),
        pytest.param("AK" + "IA" + "Q7" * 8 + "SECRET_KEY:", id="key-id-before-a-key-name"),
        pytest.param("next" + "\\n" + SECRET, id="second-line"),
        pytest.param("Zz9Qq7Ww5E_token:abc", id="random-name-that-ends-in-a-key-name"),
    ],
)
def test_a_value_stays_whole_when_a_further_line_looks_like_a_secret(tail: str) -> None:
    out = scrub_for_storage(f"API_KEY={SECRET}\\n{tail}")
    assert out == f"API_KEY={REDACTED}"


@pytest.mark.parametrize(
    ("lines", "kept"),
    [pytest.param(10, True, id="within-the-reach"), pytest.param(400, False, id="beyond-it")],
)
def test_a_long_value_is_cut_at_a_break_within_the_reach_only(lines: int, kept: bool) -> None:
    tail = "\\nab" * lines
    out = scrub_for_storage("token=" + "a1B2" * 70 + tail)
    assert out == f"token={REDACTED}{tail if kept else ''}"


def test_an_escape_of_a_printable_character_is_a_part_of_the_value() -> None:
    assert scrub_for_storage(f"password={SECRET}\\u0026tail") == f"password={REDACTED}"


def test_a_redaction_mark_does_not_keep_a_value_whole() -> None:
    once = scrub_for_storage(f"x-api-key: {HEX}\\nabc1.sk-{BODY}")
    assert once == f"x-api-key: {REDACTED}\\nabc1.sk-{BODY}".replace(f"sk-{BODY}", REDACTED)
    assert scrub_for_storage(once) == once


@pytest.mark.parametrize(
    "before",
    [
        pytest.param("PRIVATE_KEY=", id="block-as-the-value"),
        pytest.param("PRIVATE_KEY=\\n", id="block-behind-a-break"),
        pytest.param(f"SECRET_KEY={SECRET}\\n", id="value-before-the-block"),
        pytest.param("TOKEN=x\\nuser=Abc12345\\n", id="random-line-before-the-block"),
        pytest.param("TOKEN=" + "a1B2" * 70 + "\\n", id="long-value-before-the-block"),
        pytest.param("TOKEN=" + "a1B2" * 70, id="long-value-joined-to-the-block"),
    ],
)
def test_an_unquoted_value_leaves_the_key_block_header_to_the_block(before: str) -> None:
    out = scrub_for_storage(before + PEM)
    assert PEM_BODY not in out
    assert "-----" not in out
    assert scrub_for_storage(out) == out


_PIECES = [text for _, text, _ in FORMS] + [
    "next",
    "line2",
    "PORT=8080",
    "/opt/sam/File9.txt",
    "task-force",
    r"C:\new\task",
    "Step 1:",
]


@pytest.mark.parametrize("seed", range(4))
def test_random_json_texts_stay_valid_and_hide_every_secret(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(250):
        level = rng.randint(1, 2)
        # A quoted value inside quotes that are escaped twice is a documented gap.
        allowed = [p for p in _PIECES if level == 1 or '"' not in p]
        pieces = [rng.choice(allowed) for _ in range(rng.randint(1, 6))]
        decoded = "".join(p + rng.choice((" ", "\n", "\t", "\r\n")) for p in pieces)
        text = decoded
        for _ in range(level):
            text = json.dumps(text)
        out = scrub_for_storage(text)
        assert scrub_for_storage(out) == out, decoded
        for _ in range(level):
            out = json.loads(out)
        assert not [s for _, t, s in FORMS if t in pieces and s in out], decoded


Builder = Callable[[int], str]

SCALING_CASES = [
    pytest.param(lambda n: "\\n" * n, 50_000, id="escape-run"),
    pytest.param(lambda n: "\\u000a" * n, 20_000, id="unicode-escape-run"),
    pytest.param(lambda n: "\\" * n, 100_000, id="backslash-run"),
    pytest.param(lambda n: "\\nsk-" * n, 20_000, id="prefix-behind-escapes"),
    pytest.param(lambda n: "\\nghp_" * n, 20_000, id="host-prefix-behind-escapes"),
    pytest.param(lambda n: ("\\f" + "a" * 31 + " ") * n, 3000, id="hex-near-miss"),
    pytest.param(lambda n: "\\u0009ASIA" * n, 10_000, id="key-id-behind-escapes"),
    pytest.param(lambda n: "\\nTOKEN=" * n, 13_000, id="key-behind-escapes"),
    pytest.param(lambda n: "token=" + "\\" * n, 100_000, id="value-of-backslashes"),
    pytest.param(lambda n: "password=" + "\\\\" * n, 50_000, id="value-of-double-backslashes"),
    pytest.param(lambda n: "token=" + "\\n" * n, 50_000, id="value-of-escapes"),
    pytest.param(lambda n: "token=" + _LONG + "\\nab" * n, 25_000, id="long-value-short-lines"),
    pytest.param(
        lambda n: ("TOKEN=" + "ab1-" * 64 + "\\n;") * n, 400, id="long-values-joined-by-breaks"
    ),
    pytest.param(
        lambda n: ("x-api-key:" + _LONG + "\\n") * n, 400, id="long-headers-joined-by-breaks"
    ),
    pytest.param(lambda n: "token=" + _LONG + "\\" * n, 100_000, id="long-value-backslashes"),
    pytest.param(lambda n: ("token=Zz9!Zz9!" + "\\nab" * 20 + " ") * n, 1500, id="many-lines"),
    pytest.param(lambda n: "token=Zz9!Zz9!\\n" * n, 7000, id="value-chain-over-breaks"),
    pytest.param(lambda n: "token=\\ntoken=\\n" * n, 7000, id="declined-chain-over-breaks"),
    pytest.param(lambda n: "Bearer " + "a" * 20 + "-token" * n, 17_000, id="token-of-key-names"),
    pytest.param(lambda n: ("sk-" + "a" * 14 + "_token: ") * n, 4000, id="many-named-tokens"),
    pytest.param(
        lambda n: ("https://host/" + "a" * 43 + "\\n") * n, 2000, id="proxy-segments-before-breaks"
    ),
    pytest.param(lambda n: "-----BEGIN\\n" * n, 9000, id="block-words"),
    pytest.param(lambda n: PGP_HEADER * n, 3000, id="pgp-header-repeated"),
    pytest.param(lambda n: "%0A" * n, 34_000, id="percent-run"),
    pytest.param(lambda n: "%20sk-" * n, 17_000, id="prefix-behind-percent"),
    pytest.param(lambda n: "[38;5;196m" * n, 10_000, id="color-code-run"),
    pytest.param(lambda n: "[0mASIA" * n, 15_000, id="key-id-behind-color-codes"),
    pytest.param(lambda n: "\\x0asecret" * n, 10_000, id="key-behind-hex-escapes"),
    pytest.param(lambda n: "s" * n, 100_000, id="first-letter-of-a-prefix-run"),
    pytest.param(lambda n: "x" * n, 100_000, id="first-letter-of-a-header-run"),
    pytest.param(lambda n: "Bearer" + "\\" * n, 100_000, id="bearer-then-backslashes"),
    pytest.param(lambda n: "Bearer" + "\\n" * n, 50_000, id="bearer-then-escapes"),
    pytest.param(lambda n: "Bearer%20" * n, 12_000, id="bearer-percent-repeated"),
    pytest.param(lambda n: "Bearer\\n" * n, 13_000, id="bearer-escape-repeated"),
    pytest.param(lambda n: "Bearer " * n, 15_000, id="bearer-word-repeated"),
    pytest.param(lambda n: ("Bearer" + " " * 50) * n, 2000, id="bearer-word-with-long-gaps"),
    pytest.param(lambda n: "Bearer x." * n, 12_000, id="bearer-inside-short-matches"),
    pytest.param(lambda n: ("Bearer" + " \\n" * 50) * n, 1000, id="long-gaps-without-a-token"),
    pytest.param(lambda n: "token=" + "\\x0a" * n, 25_000, id="value-of-hex-escapes"),
]


@pytest.mark.parametrize(("build", "count"), SCALING_CASES)
def test_escapes_scale_linearly(build: Builder, count: int) -> None:
    assert len(build(count)) >= 100_000
    assert_scales_linearly(build, count)
