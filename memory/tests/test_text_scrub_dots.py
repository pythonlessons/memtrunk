"""A token that holds dots, and the text that a value holds behind a mark.

Every secret shape here is built at run time from parts, so the repository secret scan finds no
credential in this file.
"""

from __future__ import annotations

import base64
import json
import random
import string
from collections.abc import Callable

import pytest
from test_text_scrub_shapes import assert_scales_linearly

from memtrunk_memory.shared.text_scrub import REDACTED, scrub_for_storage, scrub_secret_shapes

ALNUM = string.ascii_letters + string.digits
BEARER = "Bear" + "er "
PEM_HEADER = "-----BEGIN " + "PRIVATE KEY-----"
PEM_FOOTER = "-----END " + "PRIVATE KEY-----"
RSA_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"
GH = {name: "gh" + name + "_" for name in ("p", "o", "u", "s", "r")}
XOX = {name: "xo" + f"x{name}-" for name in ("a", "b", "p", "r")}
PAT = "github" + "_pat_"
GLPAT = "gl" + "pat-"
SK = "sk" + "-"
TOKEN = GH["p"] + "Qw7Er8Ty9" * 4
GHS = GH["s"] + "Qw7Er8Ty9" * 4


def _chars(rng: random.Random, size: int, alphabet: str = ALNUM) -> str:
    return "".join(rng.choices(alphabet, k=size))


def _mixed(rng: random.Random, size: int) -> str:
    """*size* characters that hold an upper-case letter, a lower-case letter and a digit."""
    return "Aq7" + _chars(rng, size - 3)


def _jwt(rng: random.Random, payload: int = 40, signature: int = 43) -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
    return f"{header.decode().rstrip('=')}.eyJ{_mixed(rng, payload - 3)}.{_mixed(rng, signature)}"


# Each builder gives the token and a part of it that must not stay.
def _prefixed(prefix: str, size: int = 36) -> Callable[[random.Random], tuple[str, str]]:
    def build(rng: random.Random) -> tuple[str, str]:
        body = _mixed(rng, size)
        return prefix + body, body[-12:]

    return build


def _jwt_token(rng: random.Random) -> tuple[str, str]:
    token = _jwt(rng)
    return token, token[-12:]


def _key_id(rng: random.Random) -> tuple[str, str]:
    body = "Q7" + _chars(rng, 14, string.ascii_uppercase + string.digits)
    return "AK" + "IA" + body, body


def _key_block(rng: random.Random) -> tuple[str, str]:
    body = _mixed(rng, 64)
    return PEM_HEADER + body + PEM_FOOTER, body[:12]


KINDS = {
    **{f"gh{name}": _prefixed(prefix) for name, prefix in GH.items()},
    **{f"xox{name}": _prefixed(prefix + "1234567890-") for name, prefix in XOX.items()},
    "github-pat": _prefixed(PAT, 59),
    "glpat": _prefixed(GLPAT, 20),
    "sk": _prefixed(SK, 40),
    "jwt": _jwt_token,
    "key-id": _key_id,
    "key-block": _key_block,
}
FORMS: dict[str, Callable[[str], str]] = {
    "key": lambda value: f"PASSWORD={value}",
    "export": lambda value: f"export API_KEY={value}",
    "colon": lambda value: f"token: {value}",
    "quoted": lambda value: f'"token": "{value}"',
    # A key block holds spaces, so it stands in a query and not in the user part.
    "url": lambda value: (
        f"https://h.example.com/cb?token={value}"
        if " " in value
        else f"https://x-access-token:{value}@github.com/a/b"
    ),
    "bearer": lambda value: f"Authorization: {BEARER}{value}",
    "json": lambda value: json.dumps({"env": f"TOKEN={value}", "exit": 0}),
}


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(
    "separator", [".", ",", ";", "&", "\\"], ids=["dot", "comma", "semi", "amp", "slash"]
)
@pytest.mark.parametrize("kind", KINDS)
def test_the_text_behind_a_token_in_a_value_does_not_stay(
    kind: str, separator: str, form: str
) -> None:
    rng = random.Random(f"{kind}{separator}{form}")
    token, part = KINDS[kind](rng)
    # Letters of one case only, so no gate of a value takes them for a secret on their own.
    behind = "z" + _chars(rng, 19, string.ascii_lowercase)
    out = scrub_for_storage(FORMS[form](token + separator + behind))
    assert REDACTED in out
    assert part not in out and behind not in out, out
    assert scrub_for_storage(out) == out


def _installation_token(rng: random.Random, length: int) -> tuple[str, str, str]:
    """A ghs_<app id>_<JWT> token of *length* characters, its payload and its signature."""
    start = f"{GH['s']}123456_"
    rest = length - len(start) - len(_jwt(rng).split(".")[0]) - 2
    token = start + _jwt(rng, rest // 2, rest - rest // 2)
    assert len(token) == length
    _, payload, signature = token.split(".")
    return token, payload, signature


@pytest.mark.parametrize("form", [*FORMS, "bare"])
@pytest.mark.parametrize("length", [154, 334, 586, 826])
def test_an_installation_token_with_dots_shows_no_part(length: int, form: str) -> None:
    token, payload, signature = _installation_token(random.Random(length), length)
    wrap = FORMS.get(form, lambda value: f"the run used {value} and passed")
    out = scrub_for_storage(wrap(token))
    for part in (payload, signature):
        assert part[:8] not in out and part[-8:] not in out, out
    assert scrub_for_storage(out) == out


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(GLPAT + "Ab1" * 9 + ".01.0w1234567", id="routable-glpat"),
        pytest.param(GH["s"] + "1_" + "Ab1" * 9 + ".eyJhIjoxfQ.Sg9_x-Y1", id="short-jwt-parts"),
    ],
)
def test_a_token_family_with_short_parts_takes_every_part(token: str) -> None:
    assert scrub_secret_shapes(f"got {token}, then") == f"got {REDACTED}, then"


@pytest.mark.parametrize("prefix", [GH["p"], GH["o"], GH["u"], GH["r"], PAT, *XOX.values()])
def test_a_long_part_behind_any_token_is_taken(prefix: str) -> None:
    body, part = "Ab1" * 12, "Cd2" * 6
    assert scrub_secret_shapes(f"got {prefix}{body}.{part}.{part}.") == f"got {REDACTED}."


# Texts in which a token mask can uncover what stands behind the token. Each entry is a text and
# the parts of it that must not stay.
def _behind_a_token_cases() -> list[object]:
    rng = random.Random(1)
    jwt, password, key = _jwt(rng), _mixed(rng, 12) + "!", _mixed(rng, 64)
    head, payload, signature = jwt.split(".")
    hex32, tail = _chars(rng, 32, "0123456789abcdef"), _mixed(rng, 24)
    body = _mixed(rng, 16)
    parts = [payload, signature]
    url = f"://bob:{password}@db.example:5432/x"
    block = f"{RSA_HEADER}{key}"
    cases = [
        ("hex-behind-percent", f"%0A{GH['p']}{hex32}.{tail}[", [tail]),
        ("scheme-behind-pat", f"\\u000a{PAT}{body}-----BEGINxamqp{url}", [password]),
        ("jwt-behind-color", f"\x1b[0m{GH['p']}{jwt}|{GH['p']}(", parts),
        ("scheme-behind-token", f"\x1b[0m{GH['p']}{body * 3}postgres{url}", [password]),
        ("jwt-before-a-key-block", f"\\u000a{GH['p']}{jwt}{block}@\\n", [*parts, key]),
        ("jwt-behind-newline", f" \\n{GH['p']}{jwt}, and", parts),
        ("hex-in-a-colon-value", f"password: {GH['p']}eyJ{hex32}.{tail}[\\t", [tail]),
        ("hex-before-a-quote", f'://\\n{GH["p"]}{hex32}.{tail}"', [tail]),
        ("jwt-behind-percent", f"%0A{GH['p']}{jwt}", parts),
        ("padded-jwt-in-a-colon-value", f'password: {GH["p"]}{jwt}=\\"', parts),
        ("jwt-behind-tab", f"api_key = AA/4=\\u000a\\t>\\t{GH['p']}{jwt}bearer", parts),
        ("jwt-before-a-url", f"\x1b[0m{GH['p']}{jwt}\\u000aamqp{url}", [*parts, password]),
        ("jwt-after-a-long-value", f">[api_key = {body * 20}-%0A{GH['p']}{jwt} ", parts),
        ("head-is-a-token", f"see {GH['p']}{head * 2}.{signature}", [signature]),
        (
            "key-block-in-a-url",
            f"https://bob:{block}{PEM_FOOTER}({password}@db.example/x",
            [password],
        ),
    ]
    return [pytest.param(text, hidden, id=name) for name, text, hidden in cases]


@pytest.mark.parametrize(("text", "hidden"), _behind_a_token_cases())
def test_a_token_mask_uncovers_nothing_behind_the_token(text: str, hidden: list[str]) -> None:
    out = scrub_for_storage(text)
    assert not [part for part in hidden if part[:8] in out], out


def _value_with_a_token(seed: int) -> tuple[str, list[str]]:
    """A KEY=value text of at most 256 value characters that starts with a token, and the parts that
    must not stay."""
    rng = random.Random(seed)
    key = rng.choice(
        ["PASSWORD=", "TOKEN=", "API_KEY=", "SECRET=", "DB_PASSWORD=", "client_secret=", "token: "]
    )
    prefix = rng.choice([*GH.values(), *XOX.values(), PAT, GLPAT])
    body = _mixed(rng, rng.randint(16, 60))
    dotted = [_mixed(rng, rng.randint(3, 30)) for _ in range(rng.choice([0, 0, 1, 2, 3]))]
    separator = rng.choice(
        [".", ",", ";", "&", "\\", ":", "!", "@", "#", "%", "|", "$", "+", "?", "/", "="]
    )
    behind = "Z" + _mixed(rng, rng.randint(12, 24))
    value = prefix + ".".join([body, *dotted]) + separator + behind
    assert len(value) <= 256
    return key + value, [body, behind, *(part for part in dotted if len(part) >= 8)]


@pytest.mark.parametrize("block", range(4))
def test_a_value_that_starts_with_a_token_shows_no_part(block: int) -> None:
    for seed in range(block * 500, (block + 1) * 500):
        text, hidden = _value_with_a_token(seed)
        out = scrub_for_storage(text)
        assert not [part for part in hidden if part in out], (seed, text, out)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            f"TOKEN={TOKEN}, next word", f"TOKEN={REDACTED}, next word", id="comma-and-word"
        ),
        pytest.param(f"TOKEN={TOKEN};", f"TOKEN={REDACTED};", id="semicolon-at-the-end"),
        pytest.param(f"TOKEN={TOKEN});", f"TOKEN={REDACTED});", id="closing-bracket"),
        pytest.param(f"TOKEN={TOKEN} zzsecretzz", f"TOKEN={REDACTED} zzsecretzz", id="space"),
        pytest.param(f"TOKEN={TOKEN};zzsecretzz", f"TOKEN={REDACTED}", id="joined"),
        pytest.param(f"TOKEN={TOKEN};zz;zz;.", f"TOKEN={REDACTED};.", id="punctuation-stays"),
        pytest.param(
            f"TOKEN={TOKEN}\\nNext line", f"TOKEN={REDACTED}\\nNext line", id="written-break"
        ),
        pytest.param(f"TOKEN={TOKEN}zz\\tNext", f"TOKEN={REDACTED}\\tNext", id="written-tab"),
        pytest.param(
            f"TOKEN={TOKEN};a\\nab12cd34EF56", f"TOKEN={REDACTED}", id="secret-behind-a-break"
        ),
        pytest.param(
            f"password:\\n{TOKEN};zzz", f"password:\\n{REDACTED}", id="breaks-before-the-mark"
        ),
        pytest.param(f"token={TOKEN}(zz)", f"token={REDACTED}(zz)", id="bracket-ends-a-lower-key"),
        pytest.param(f"TOKEN={TOKEN};(zz)", f"TOKEN={REDACTED}", id="upper-key-takes-brackets"),
        pytest.param(
            f"'token': '{TOKEN};(zz)'", f"'token': '{REDACTED}'", id="quoted-takes-brackets"
        ),
        pytest.param(
            f"x-api-key: {TOKEN};(zz)", f"x-api-key: {REDACTED}", id="header-takes-brackets"
        ),
        pytest.param(f'{{"token":"{TOKEN};zz"}}', f'{{"token":"{REDACTED}"}}', id="quote-ends"),
        pytest.param(f"token={TOKEN};zz\\", f"token={REDACTED}\\", id="final-backslash"),
        pytest.param(
            f"Authorization: {TOKEN};zz", f"Authorization: {REDACTED}", id="authorization"
        ),
        pytest.param(f"TOKEN={TOKEN}&zz end", f"TOKEN={REDACTED} end", id="no-key-behind"),
        pytest.param(
            f"TOKEN={TOKEN};p=2,q=;r=abc", f"TOKEN={REDACTED};p=2,q=;r=abc", id="short-values"
        ),
        pytest.param(f"TOKEN={TOKEN}&state=accepted", f"TOKEN={REDACTED}", id="long-value"),
    ],
)
def test_where_the_value_behind_a_mark_ends(text: str, expected: str) -> None:
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


SECRET = "Aa1Bb2Cc3" + "Dd4Ee5Ff6Gg7Hh8"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            f"TOKEN={TOKEN}&API_KEY={SECRET}", f"TOKEN={REDACTED}&API_KEY={REDACTED}", id="amp"
        ),
        pytest.param(
            f"TOKEN={TOKEN}.API_KEY={SECRET}", f"TOKEN={REDACTED}.API_KEY={REDACTED}", id="dot"
        ),
        pytest.param(
            f"TOKEN={TOKEN};zz&client_secret={SECRET}",
            f"TOKEN={REDACTED}&client_secret={REDACTED}",
            id="name-with-a-start",
        ),
        pytest.param(
            f"TOKEN={TOKEN}.id_PASSWORD={SECRET}",
            f"TOKEN={REDACTED}.id_PASSWORD={REDACTED}",
            id="name-with-a-start-behind-a-dot",
        ),
        pytest.param(
            f"TOKEN={TOKEN}&next_token=page2", f"TOKEN={REDACTED}&next_token=page2", id="page"
        ),
        pytest.param(
            f"TOKEN={TOKEN};zz,X-API-Key:{SECRET}",
            f"TOKEN={REDACTED},X-API-Key:{REDACTED}",
            id="header",
        ),
        pytest.param(
            f"TOKEN={TOKEN};password: {SECRET}",
            f"TOKEN={REDACTED};password: {REDACTED}",
            id="colon",
        ),
        pytest.param(
            f"TOKEN={GHS}.API_KEY={SECRET}",
            f"TOKEN={REDACTED}.API_KEY={REDACTED}",
            id="dot-behind-a-token-that-takes-every-part",
        ),
        pytest.param(
            f"TOKEN={TOKEN};zz,x-api-key:abc",
            f"TOKEN={REDACTED},x-api-key:abc",
            id="short-header-value",
        ),
    ],
)
def test_a_next_key_name_is_read_on_its_own(text: str, expected: str) -> None:
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


def _shape_behind_cases() -> list[object]:
    rng = random.Random(2)
    head = _jwt(rng).split(".")[0]
    payload, signature = "eyJ" + _mixed(rng, 5), _mixed(rng, 43)
    jwt = f"{head}.{payload}.{signature}"
    hex32 = _chars(rng, 32, "0123456789abcdef")
    tail = _mixed(rng, 24)
    prefixes = {"ghp": GH["p"], "glpat": GLPAT, "xoxb": XOX["b"], "pat": PAT}
    cases = []
    for name, prefix in prefixes.items():
        start = prefix + _mixed(rng, 16)
        cases.append(
            pytest.param(f"got {start}.{jwt} ok", f"got {REDACTED}.{REDACTED} ok", id=f"{name}-jwt")
        )
        cases.append(
            pytest.param(
                f"got {start}.{hex32}.{tail} ok", f"got {REDACTED}.{REDACTED} ok", id=f"{name}-hex"
            )
        )
        # A JWT that starts inside a part, behind other characters of it.
        cases.append(
            pytest.param(
                f"got {start}.id_{jwt} ok", f"got {REDACTED}.id_{REDACTED} ok", id=f"{name}-inside"
            )
        )
    for name, prefix in prefixes.items():
        start = prefix + _mixed(rng, 16)
        # No dot between the token and the shape, so the token takes the whole shape.
        cases.append(
            pytest.param(f"got {start}{jwt} ok", f"got {REDACTED} ok", id=f"{name}-joined-jwt")
        )
        cases.append(
            pytest.param(f"got {prefix}{jwt} ok", f"got {REDACTED} ok", id=f"{name}-is-a-jwt")
        )
    cases.append(
        pytest.param(
            f"got {GLPAT}{_mixed(rng, 8)}_{hex32}.{'z' * 20} ok",
            f"got {REDACTED} ok",
            id="joined-hex",
        )
    )
    chain = f"{hex32}.{_mixed(rng, 20)}_{hex32}.{_mixed(rng, 20)}_{hex32}.{tail}"
    cases.append(
        pytest.param(
            f"got {GH['o']}{_mixed(rng, 4)}_{chain} ok", f"got {REDACTED} ok", id="hex-chain"
        )
    )
    # Here the next key starts within the first 16 characters behind a dot.
    close = f"{hex32}.Qz{hex32}.Qz{hex32}.{tail}"
    cases.append(
        pytest.param(
            f"got {GH['o']}{_mixed(rng, 4)}_{close} ok", f"got {REDACTED} ok", id="hex-chain-close"
        )
    )
    # A run of 40 hex characters is no dotted hex key, so it stays a part of the token.
    long_hex = _chars(rng, 40, "0123456789abcdef")
    cases.append(
        pytest.param(
            f"got {GH['p']}{_mixed(rng, 16)}.{long_hex}.{tail} ok",
            f"got {REDACTED} ok",
            id="long-hex",
        )
    )
    return cases


@pytest.mark.parametrize(("text", "expected"), _shape_behind_cases())
def test_a_token_leaves_a_whole_shape_behind_it_to_its_rule(text: str, expected: str) -> None:
    assert scrub_for_storage(text) == expected
    assert scrub_for_storage(expected) == expected


def _url_user_cases() -> list[object]:
    rng = random.Random(3)
    jwt, key_id = _jwt(rng), "AK" + "IA" + "Q7" + _chars(rng, 14, string.ascii_uppercase)
    dotted = _chars(rng, 32, "0123456789abcdef") + "." + _mixed(rng, 24)
    users = {"jwt": jwt, "key-id": key_id, "hex": dotted}
    return [pytest.param(user, id=name) for name, user in users.items()]


@pytest.mark.parametrize("user", _url_user_cases())
def test_a_shape_in_the_user_part_in_front_of_a_long_password_is_hidden(user: str) -> None:
    out = scrub_for_storage(f"redis://{user}:{'zq' * 150}@db.example/0")
    assert out == f"redis://{REDACTED}:{REDACTED}@db.example/0"


@pytest.mark.parametrize("inside", ["jwt", "key"])
def test_a_long_url_password_with_a_secret_inside_is_hidden_whole(inside: str) -> None:
    rng = random.Random(4)
    middle = _jwt(rng) if inside == "jwt" else ";token=" + _mixed(rng, 20)
    out = scrub_for_storage(f"redis://bob:{'zq' * 150}{middle}{'qz' * 40}@db.example/0")
    # A key value inside the password takes the host with it.
    assert out in (f"redis://bob:{REDACTED}@db.example/0", f"redis://bob:{REDACTED}")
    assert scrub_for_storage(out) == out


def test_a_secret_inside_a_long_password_can_shorten_it_below_the_bound() -> None:
    password = "zq" * 50 + _jwt(random.Random(5), 90, 90) + "qz" * 20
    out = scrub_for_storage(f"redis://bob:{password}@db.example/0")
    assert out == f"redis://bob:{REDACTED}@db.example/0"


def test_text_joined_behind_a_long_password_of_a_key_name_user_is_part_of_the_value() -> None:
    out = scrub_for_storage(f"redis://token:{'Zq7' * 100}@db.example/0#zzsecretzz")
    assert out == f"redis://token:{REDACTED}"


def test_a_long_part_in_front_of_a_url_is_a_part_of_the_token() -> None:
    part = "Ab1" * 8
    assert scrub_for_storage(f"got {GHS}.{part}://x ok") == f"got {REDACTED}://x ok"


@pytest.mark.parametrize("port", ["8080,", "443;"])
def test_a_list_behind_a_port_is_no_long_url_password(port: str) -> None:
    text = f"http://localhost:{port}" + "field," * 50 + "owner@example.com"
    assert scrub_for_storage(text) == text


@pytest.mark.parametrize(
    "password",
    [
        pytest.param("8080,abc", id="short"),
        pytest.param("8080," + "a" * 251, id="256-characters"),
        pytest.param("123456," + "a" * 300, id="more-digits-than-a-port"),
        pytest.param("8080." + "a" * 300, id="dot-behind-the-digits"),
    ],
)
def test_a_password_that_starts_with_digits_is_hidden(password: str) -> None:
    out = scrub_for_storage(f"redis://bob:{password}@db.example/0")
    assert out == f"redis://bob:{REDACTED}@db.example/0"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("https://x-access-token:{}@github.com/a/b", id="key-name-as-the-user"),
        pytest.param("redis://token:{}@db.example/0", id="other-scheme"),
    ],
)
def test_the_host_behind_a_masked_url_password_stays(text: str) -> None:
    out = scrub_for_storage(text.format(TOKEN))
    assert out == text.format(REDACTED)
    assert scrub_for_storage(out) == out


def test_text_behind_an_at_sign_outside_a_url_is_part_of_the_value() -> None:
    assert scrub_for_storage(f"password:{TOKEN}@zzsecretzz") == f"password:{REDACTED}"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("The token was {}.", id="full-stop"),
        pytest.param("Use {}.txt for the run.", id="file-name"),
        pytest.param("git remote {}.github.com", id="host-name"),
        pytest.param("release 1.2.3 of {}.example.internal.", id="domain-and-version"),
        pytest.param("see " + GLPAT + "Ab1" * 9 + ".txt and {}.md", id="file-behind-a-glpat"),
        pytest.param("see {}, then ./src/app.py and next_token=page2", id="path-and-page"),
        pytest.param("The key is {}: ask the owner.", id="colon"),
        pytest.param("token: {}, ok", id="value-comma-word"),
        pytest.param("see " + GHS + ".redis://db.example/{}", id="url-behind-a-dot"),
    ],
)
def test_normal_text_around_a_token_stays(text: str) -> None:
    expected = text.replace(GLPAT + "Ab1" * 9, REDACTED).replace(GHS, REDACTED).format(REDACTED)
    assert scrub_for_storage(text.format(TOKEN)) == expected


@pytest.mark.parametrize("length", [257, 300, 1000, 5000])
def test_a_long_url_password_is_hidden_to_the_host(length: int) -> None:
    password = ("zq!$'()*+,;=~._-" * 400)[:length]
    out = scrub_for_storage(f"connect redis://bob:{password}@db.example/0 now")
    assert out == f"connect redis://bob:{REDACTED}@db.example/0 now"


def test_a_long_url_password_does_not_run_through_json_fields() -> None:
    text = json.dumps(
        {"url": "http://localhost:8080", "ids": "7" * 300, "mail": "a@b.example"},
        separators=(",", ":"),
    )
    assert scrub_for_storage(text) == text


Builder = Callable[[int], str]
_DOTTED = GH["s"] + "1_" + "Ab1" * 8
SCALING_CASES = [
    pytest.param(lambda n: _DOTTED + "." * n, 65_000, id="dots"),
    pytest.param(lambda n: TOKEN + "." + "eyJ" * n, 22_000, id="jwt-starts-in-a-part"),
    pytest.param(lambda n: TOKEN + "eyJ" * n, 22_000, id="jwt-starts-in-a-token"),
    pytest.param(
        lambda n: TOKEN + ("_" + "a1" * 16 + "." + "Ab1" * 6) * n, 1300, id="joined-hex-keys"
    ),
    pytest.param(lambda n: (GH["p"] + "eyJ" + "a" * 20 + ".") * n, 2500, id="jwt-starts-in-tokens"),
    pytest.param(lambda n: TOKEN + "." + "a1" * n, 33_000, id="hex-part"),
    pytest.param(lambda n: TOKEN + ("." + "eyJ" + "a" * 20) * n, 2800, id="jwt-starts-in-parts"),
    pytest.param(lambda n: "http://h:8080," + "a," * n, 33_000, id="port-and-list"),
    pytest.param(lambda n: _DOTTED + ".a" * n, 33_000, id="one-character-parts"),
    pytest.param(lambda n: _DOTTED + ".a.a.a." * n, 9500, id="dotted-run"),
    pytest.param(lambda n: TOKEN + "." * n, 65_000, id="dots-behind-another-token"),
    pytest.param(lambda n: TOKEN + ("." + "a" * 15) * n, 4200, id="short-parts"),
    pytest.param(lambda n: _DOTTED + "a" * n, 65_000, id="token-characters"),
    pytest.param(lambda n: f"{REDACTED}." * n, 4400, id="marks"),
    pytest.param(lambda n: f"TOKEN={REDACTED}." * n, 3300, id="keyed-marks"),
    pytest.param(lambda n: f"TOKEN={TOKEN}." * n, 1400, id="keyed-tokens"),
    pytest.param(lambda n: f"TOKEN={_DOTTED}." * n, 1800, id="keyed-dotted-tokens"),
    pytest.param(lambda n: f"TOKEN={REDACTED};zz\\n" * n, 3000, id="marks-and-breaks"),
    pytest.param(lambda n: f"TOKEN={REDACTED};" + "\\nzz" * n, 16_500, id="one-mark-many-breaks"),
    pytest.param(lambda n: f"Authorization:{REDACTED};zz\\n" * n, 2500, id="authorization-marks"),
    pytest.param(
        lambda n: f"Authorization:\\n{REDACTED};zz\\n" * n, 2000, id="marks-behind-a-break"
    ),
    pytest.param(lambda n: f'Authorization="{REDACTED};zz\\n' * n, 2000, id="quoted-marks"),
    pytest.param(lambda n: f"X-API-KEY={REDACTED};zz\\n" * n, 2300, id="header-marks"),
    pytest.param(lambda n: "https://u:" + "a" * n, 65_000, id="password-without-a-host"),
    pytest.param(lambda n: "https://u:" * n, 6500, id="url-starts"),
    pytest.param(lambda n: f"{REDACTED}://u:" + "a" * n, 65_000, id="password-behind-a-mark"),
]


@pytest.mark.parametrize(("build", "count"), SCALING_CASES)
def test_dots_marks_and_passwords_scale_linearly(build: Builder, count: int) -> None:
    assert len(build(count)) >= 65_000
    assert_scales_linearly(build, count)
