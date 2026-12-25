"""A token that holds or meets a key name, a long value and a private key block.

Every secret shape here is built at run time from parts, so the repository secret scan finds no
credential in this file.
"""

from __future__ import annotations

import base64
import json
import random
import re
import string
from collections.abc import Callable

import pytest
from test_text_scrub_shapes import assert_scales_linearly

from memtrunk_memory.shared.text_scrub import (
    REDACTED,
    scrub_for_storage,
    scrub_secret_shapes,
    scrub_secrets_text,
)

BEARER = "Bear" + "er "
SK = "sk" + "-"
VENDOR = "gh" + "p_"
SECRET = "Aa1Bb2Cc3" + "Dd4Ee5Ff6Gg7Hh8"
BODY = "a1B2" * 6
HEX = "9f8e7d6c5b4a3928" + "1706f5e4d3c2b1a0"
UUID = "550e8400-e29b-41d4-" + "a716-446655440000"
PEM_BODY = "M" * 64
PEM = "-----BEGIN " + "PRIVATE KEY-----" + PEM_BODY + "-----END " + "PRIVATE KEY-----"
PGP_HEADER = "-----BEGIN PGP " + "PRIVATE KEY BLOCK-----"
PGP_FOOTER = "-----END PGP " + "PRIVATE KEY BLOCK-----"
LOWER = "zcgugslnczxjexbeulzu"
BASIC = base64.b64encode(b"alice:" + b"hunter2" * 2).decode()
UNREAD = "9f8e7d6c5b4a" + "3210fedcQ"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(f"{BEARER}token={UUID}, expires 3600", f"{REDACTED}, expires 3600", id="uuid"),
        pytest.param(f"{BEARER}token={HEX}:", f"{REDACTED}:", id="hex"),
        pytest.param(f"{BEARER}api_key=live-{UUID[:18]}, ok", f"{REDACTED}, ok", id="live-key"),
        pytest.param(f"({BEARER}access_token={SECRET})", f"({REDACTED})", id="closing-bracket"),
        pytest.param(f"{SK}proj-abc123-secret={SECRET};", f"{REDACTED};", id="sk-with-a-key-name"),
        pytest.param(f"{BEARER}token={SECRET}!Qq7#Ww5 end", f"{REDACTED} end", id="value-goes-on"),
        pytest.param(f"{BEARER}token={SECRET}#abcdefgh", REDACTED, id="rest-that-is-not-random"),
        pytest.param(f"{BEARER}TOKEN={SECRET}!(Qq7#Ww5)", REDACTED, id="upper-key-takes-brackets"),
        pytest.param(
            f'{BEARER}token={SECRET}!x\\" end', f'{REDACTED}\\" end', id="backslash-stays"
        ),
    ],
)
def test_a_key_name_inside_a_token_keeps_no_part_of_the_value(text: str, expected: str) -> None:
    for scrub in (scrub_secrets_text, scrub_for_storage):
        assert scrub(text) == expected
        assert scrub(expected) == expected


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(f"{BEARER}token={SECRET},Zz9!Qq7#Ww5", id="value-behind-the-match"),
        pytest.param(f"{SK}abcdefghij/{BEARER}{BODY}", id="match-that-ends-in-the-word"),
        pytest.param(f"{BEARER}{BODY}/{BEARER}{BODY}", id="chain-of-words"),
    ],
)
def test_a_token_behind_a_written_escape_hides_the_value_behind_it(text: str) -> None:
    assert scrub_for_storage("x\\n" + text) == f"x\\n{REDACTED}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            f"x\\n{SK}abcdefghij/Authorization=Basic YWxpY2U6aHVudGVyMmh1bnRlcjI=",
            f"x\\n{REDACTED}Authorization=Basic {REDACTED}",
            id="basic-header",
        ),
        pytest.param(
            f"x\\n{SK}abcdefghij-----BEGIN " + PEM.removeprefix("-----BEGIN "),
            f"x\\n{REDACTED}{REDACTED}",
            id="key-block-header",
        ),
        pytest.param(
            f"x\\n{SK}abcdefghijklmnopqrhttps://user:{SECRET}@h.example.com/p",
            f"x\\n{REDACTED}https://user:{REDACTED}@h.example.com/p",
            id="url-scheme",
        ),
        pytest.param(
            f"x\\n{SK}abcdefghijklmnop/{BEARER}note",
            f"x\\n{REDACTED} note",
            id="short-token-behind-the-word",
        ),
    ],
)
def test_the_end_of_a_match_that_a_later_pattern_needs_stays(text: str, expected: str) -> None:
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            f"{VENDOR}{BODY}_token={UUID}, ok", f"{REDACTED}token={REDACTED}, ok", id="key-name"
        ),
        pytest.param(f"{VENDOR}{BODY}={UUID}, ok", f"{REDACTED}, ok", id="no-key-name"),
        pytest.param(f"{VENDOR}{BODY}= spaced", f"{REDACTED}= spaced", id="nothing-follows"),
        pytest.param(f"{VENDOR}{BODY}: {UUID}", f"{REDACTED}: {UUID}", id="colon-no-name"),
    ],
)
def test_a_host_token_hides_what_an_equals_sign_joins_to_it(text: str, expected: str) -> None:
    assert scrub_secret_shapes(text) == expected
    assert scrub_secret_shapes(expected) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            f"{BEARER}token={SECRET}!{BEARER}TOKEN={LOWER}", REDACTED, id="value-takes-the-word"
        ),
        pytest.param(
            f"{BEARER}token={SECRET}!x;Authorization:Basic {BASIC}",
            f"{REDACTED};Authorization:Basic {REDACTED}",
            id="value-takes-a-basic-header",
        ),
        pytest.param(
            f"{VENDOR}{BODY}_token={SECRET}!;Authorization=Basic {BASIC}",
            f"{REDACTED}token={REDACTED};Authorization=Basic {REDACTED}",
            id="named-value-takes-a-basic-header",
        ),
        pytest.param(
            f"{VENDOR}{BODY}={SECRET};Authorization=Basic {BASIC}",
            f"{REDACTED};Authorization=Basic {REDACTED}",
            id="joined-value-takes-a-basic-header",
        ),
        pytest.param(
            f"PASSWORD={SECRET}!Authorization=Basic {BASIC}",
            f"PASSWORD={REDACTED}Authorization=Basic {REDACTED}",
            id="key-value-takes-a-basic-header",
        ),
        pytest.param(
            f"token={UUID}{PEM}", f"token={REDACTED}{REDACTED}", id="gate-reads-the-block-word"
        ),
        pytest.param(
            "TOKEN=" + "a1B2" * 400 + PEM,
            f"TOKEN={REDACTED}{REDACTED}",
            id="very-long-value-before-a-block",
        ),
    ],
)
def test_a_hidden_value_leaves_what_a_later_pattern_needs(text: str, expected: str) -> None:
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


def test_a_basic_header_that_no_pattern_reads_does_not_stay() -> None:
    out = scrub_for_storage(f"PASSWORD={SECRET}Authorization=Basic {BASIC}")
    assert out == f"PASSWORD={REDACTED} {BASIC}"
    assert scrub_for_storage(out) == out


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(f"AUTHORIZATION={UNREAD}", id="header-without-basic"),
        pytest.param(f"Authorization:{UNREAD}", id="header-with-a-colon"),
        pytest.param(f"X-API-KEY={UNREAD}", id="header-name-with-equals"),
    ],
)
def test_a_key_form_that_no_pattern_reads_does_not_end_a_value(line: str) -> None:
    out = scrub_for_storage(f"API_KEY={SECRET}\\n{line}")
    assert UNREAD[:12] not in out and SECRET not in out


@pytest.mark.parametrize("key", ["password=", "Token:", "X-API-Key:"])
def test_a_key_form_that_a_pattern_reads_ends_a_value(key: str) -> None:
    out = scrub_for_storage(f"API_KEY={SECRET}\\n{key}{HEX}")
    assert out == f"API_KEY={REDACTED}\\n{key}{REDACTED}"


# The prefix rule without the borders behind a written sequence, as the property below needs it.
_PLAIN_PREFIX = re.compile(
    "|".join(
        r"(?<![A-Za-z0-9_\-])" + prefix + r"[A-Za-z0-9_\-\.=/+]+"
        for prefix in ("cg_" + "live_", SK, "sk_", "bear" + r"er\s+")
    ),
    re.IGNORECASE,
)
# What a mark may show: the name of a key and the ends that a later pattern needs.
_SHOWN = re.compile(
    r"(?i)password|passwd|secret_access_key|secret_key|secret|token|api_key|apikey|auth_token"
    r"|private_key|access_key|x-api-key|authorization=basic|authorization|-----begin|https?"
)
_PIECES = [BEARER, "Bearer\t", SK, "sk_", "cg_" + "live_", "-", ".", "/", "=", ":", ",", ";", "!"]
_PIECES += ["(", ")", '"', " ", "\n", "%20", "\\n", "token=", "api_key: ", "SECRET=", "x-api-key="]
_PIECES += ["Authorization", "Basic ", "https://", "-----BEGIN ", "Bearer"]


@pytest.mark.parametrize("seed", range(4))
def test_the_prefix_pass_hides_every_run_that_the_plain_prefix_rule_hides(seed: int) -> None:
    rng = random.Random(seed)
    alphabet = string.ascii_letters + string.digits
    for _ in range(1500):
        pieces = [
            rng.choice(_PIECES) if rng.random() < 0.7 else "".join(rng.choices(alphabet, k=12))
            for _ in range(rng.randint(2, 9))
        ]
        text = "".join(pieces)
        hidden = [m[0] for m in _PLAIN_PREFIX.finditer(text) if len(m[0]) > 16]
        plain = _PLAIN_PREFIX.sub(lambda m: REDACTED if len(m[0]) > 16 else m[0], text)
        out = scrub_secrets_text(text)
        for part in (part for match in hidden for part in _SHOWN.split(match)):
            for i in range(len(part) - 5):
                run = part[i : i + 6]
                assert run in plain or run not in out, (text, out)


# Where the key name stands in the token. None is the middle, which also takes a second name.
LONG_PLACES = [0, None, *range(250, 261)]
LONG_BEHIND = ["", ",next", ")next", ";next", ":next", '"next', "\nnext", "\\nnext", ")", "\\n"]
LONG_FORMS = ["API_KEY=", "api_key=", BEARER, SK, VENDOR]


def _chars(mix: str, size: int, rng: random.Random) -> str:
    """*size* characters of one mix. ``accept`` passes the value gate and the others do not."""
    if mix == "uuid":
        groups = (8, 4, 4, 4, 12)
        parts = ("".join(rng.choices("0123456789abcdef", k=k)) for _ in range(size) for k in groups)
        return "-".join(parts)[:size]
    alphabet = {
        "accept": string.ascii_letters + string.digits,
        "hex": "0123456789abcdef",
        "lower": string.ascii_lowercase,
    }[mix]
    out = rng.choices(alphabet, k=size)
    mark = {"accept": "Qz7", "hex": "1234", "lower": ""}[mix]
    for i in range(0, size - len(mark), 11):
        out[i : i + len(mark)] = mark
    return "".join(out)


def _is_hidden_whole(form: str, mix: str, at: int) -> bool:
    """True when a pattern takes the whole value, so that no part of it may stay."""
    if form in (BEARER, SK) or (form == VENDOR and at >= 11):
        return True
    return mix != "lower" and not (mix == "uuid" and form != "API_KEY=")


def _shows(part: str, out: str) -> bool:
    grams = {out[i : i + 8] for i in range(len(out) - 7)}
    return any(part[i : i + 8] in grams for i in range(len(part) - 7))


@pytest.mark.parametrize("length", [300, 600, 2000])
@pytest.mark.parametrize("mix", ["accept", "hex", "uuid", "lower"])
@pytest.mark.parametrize("form", LONG_FORMS, ids=["upper-key", "lower-key", "bearer", "sk", "host"])
def test_a_long_token_with_a_key_name_inside_shows_no_part(
    form: str, mix: str, length: int
) -> None:
    rng = random.Random(f"{mix}{length}")
    for name, place in [("token=", place) for place in LONG_PLACES] + [("SECRET=", None)]:
        at = length // 2 if place is None else place
        head, rest = _chars(mix, at, rng), _chars(mix, length - at - len(name), rng)
        for behind in LONG_BEHIND:
            text = form + head + name + rest + behind
            out = scrub_for_storage(text)
            where = (name, at, behind)
            assert scrub_for_storage(out) == out, where
            if not _is_hidden_whole(form, mix, at):
                continue
            assert not _shows(head, out) and not _shows(rest, out), where
            if form in (BEARER, SK):
                alone = scrub_secrets_text(text)
                assert not _shows(head, alone) and not _shows(rest, alone), where
                assert scrub_secrets_text(alone) == alone, where
                # The shape pass alone does not know the prefix. It never splits the value.
                shapes = scrub_secret_shapes(text)
                assert rest in shapes or not (_shows(rest, shapes)), where
            else:
                shapes = scrub_secret_shapes(text)
                assert not _shows(head, shapes) and not _shows(rest, shapes), where


@pytest.mark.parametrize("before", ["_", ";"])
@pytest.mark.parametrize("at", range(249, 258))
def test_a_key_name_at_the_bound_of_a_value_does_not_cut_it(at: int, before: str) -> None:
    head = ("a1B2" * 70)[:at]
    for key in ("API_KEY=", "X-API-Key:"):
        out = scrub_for_storage(f"{key}{head}{before}token={UUID} end")
        assert out == f"{key}{REDACTED} end"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            json.dumps({"file": "a.py", "content": f'H = r"{PGP_HEADER}"\nprint(1)\n', "exit": 0}),
            id="header-constant-in-json",
        ),
        pytest.param(f"The `{PGP_HEADER}` line starts a key. Do not log it.", id="prose"),
        pytest.param(f"{PGP_HEADER} is the first line of an armored key.", id="start-of-prose"),
        pytest.param(json.dumps([f'if line == "{PGP_HEADER}":', "skip()"]), id="scanner-code"),
    ],
)
def test_a_text_that_only_names_the_pgp_header_stays(text: str) -> None:
    assert scrub_for_storage(text) == text


def test_a_header_and_a_footer_as_constants_in_code_are_hidden_as_one_block() -> None:
    content = f'A = "{PGP_HEADER}"\nB = "{PGP_FOOTER}"\nC = 1\n'
    out = json.loads(scrub_for_storage(json.dumps({"content": content, "exit": 0})))
    assert out == {"content": f'A = "{REDACTED}"\nC = 1\n', "exit": 0}


@pytest.mark.parametrize("levels", [1, 2])
def test_a_cut_pgp_key_in_a_json_string_is_hidden_to_the_end_of_the_string(levels: int) -> None:
    value: object = {"content": f"{PGP_HEADER}\n\n{PEM_BODY}\n{PEM_BODY}", "exit": 0}
    text = json.dumps(value)
    for _ in range(levels - 1):
        text = json.dumps(text)
    out: object = scrub_for_storage(text)
    assert PEM_BODY not in str(out)
    for _ in range(levels):
        out = json.loads(str(out))
    assert out == {"content": REDACTED, "exit": 0}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(f"a {PGP_HEADER}", f"a {REDACTED}", id="header-at-the-end"),
        pytest.param(f"{PGP_HEADER}  \r\n{PEM_BODY}", REDACTED, id="spaces-before-the-break"),
        pytest.param(f'{PGP_HEADER}\nabc" tail', f'{REDACTED}" tail', id="quote-ends-the-block"),
        pytest.param(
            f'{PGP_HEADER}\nabc\\\\\\" tail', f'{REDACTED}\\\\\\" tail', id="backslashes-stay"
        ),
        pytest.param(
            f"{PGP_HEADER}\nabc\n{PGP_HEADER}\ndef", REDACTED * 2, id="next-header-ends-the-block"
        ),
        pytest.param(
            f"{PGP_HEADER} x {PGP_HEADER}\nabc\n{PGP_FOOTER}",
            f"{PGP_HEADER} x {REDACTED}",
            id="next-header-ends-the-search-for-a-footer",
        ),
        pytest.param(
            f'{PGP_HEADER}\nComment: "x"\n{PEM_BODY}\n{PGP_FOOTER} end',
            f"{REDACTED} end",
            id="quote-in-a-block-with-a-footer",
        ),
    ],
)
def test_the_ends_of_a_pgp_block(text: str, expected: str) -> None:
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


@pytest.mark.parametrize(
    ("lines", "hidden"),
    [pytest.param(100, True, id="a-large-key"), pytest.param(260, False, id="beyond-the-bound")],
)
def test_a_cut_pgp_block_is_hidden_up_to_its_bound(lines: int, hidden: bool) -> None:
    out = scrub_for_storage(f"{PGP_HEADER}\n\n" + (PEM_BODY + "\n") * lines)
    assert (out == REDACTED) is hidden
    assert out.startswith(REDACTED)


Builder = Callable[[int], str]
_HOSTILE = [
    *(
        pytest.param(unit, size, id=f"{name}-{size}")
        for name, unit in (("header-lines", PGP_HEADER + "\n"), ("joined-headers", PGP_HEADER))
        for size in (50_000, 100_000, 200_000)
    ),
    pytest.param(PGP_HEADER + " ", 200_000, id="headers-without-a-break"),
    pytest.param(PGP_HEADER + "\n" + "x" * 200 + "\n", 200_000, id="cut-blocks"),
    pytest.param(PGP_HEADER + "\n" + "\\" * 200 + "\n", 200_000, id="cut-blocks-of-backslashes"),
    pytest.param(PGP_HEADER + "\n" + "-" * 200 + "\n", 200_000, id="cut-blocks-of-dashes"),
]


@pytest.mark.parametrize(("unit", "size"), _HOSTILE)
def test_a_run_of_pgp_headers_scales_linearly(unit: str, size: int) -> None:
    assert_scales_linearly(lambda n: unit * n, size // len(unit) + 1)


SCALING_CASES = [
    pytest.param(lambda n: (SK + "a" * 14 + "_token=a!") * n, 4000, id="one-long-value"),
    pytest.param(lambda n: (SK + "a" * 14 + ".token=ab;\\n") * n, 4000, id="many-short-values"),
    pytest.param(lambda n: (SK + "a" * 14 + ".token=ab; ") * n, 4000, id="many-spaced-values"),
    pytest.param(lambda n: BEARER + ("a" * 20 + "/" + BEARER) * n, 4000, id="chain-of-words"),
    pytest.param(lambda n: (VENDOR + "a" * 20 + "=x;") * n, 4000, id="host-tokens-with-equals"),
    pytest.param(lambda n: (VENDOR + "a" * 20 + "_token=x ") * n, 4000, id="host-tokens-named"),
    pytest.param(lambda n: (VENDOR + "a" * 20 + "=" + "," * 2000) * n, 60, id="punctuation-runs"),
    pytest.param(
        lambda n: ("TOKEN=" + "ab1-" * 64 + "token=\\n") * n, 400, id="names-at-the-bound"
    ),
    pytest.param(lambda n: "API_KEY=Zz9!Qq7#" + "\\nAuthorization=x" * n, 8000, id="unread-keys"),
]


@pytest.mark.parametrize(("build", "count"), SCALING_CASES)
def test_token_values_scale_linearly(build: Builder, count: int) -> None:
    assert len(build(count)) >= 100_000
    assert_scales_linearly(build, count)
