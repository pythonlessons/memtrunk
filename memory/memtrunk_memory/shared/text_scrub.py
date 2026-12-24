"""Credential-shaped substring scrubbing for free text — stdlib-only so memory/ owns it.

The constants mirror the gateway's audit-redaction and secret-scrub modules (the gateway's
tests assert they cannot drift): memory/ may not import the gateway, and the scrub must run
wherever memory text is written or logged.
"""

from __future__ import annotations

import base64
import re
from typing import Final

REDACTED = "***redacted***"

_SECRET_VALUE_PREFIXES: tuple[str, ...] = ("cg_live_", "sk-", "sk_", "bearer ")
_MIN_CREDENTIAL_LEN = 16
_TOKEN_BODY = r"[A-Za-z0-9_\-\.=/+]+"
# A credential prefix only counts at a token start: without this left word
# boundary, sk-/sk_/bearer match INSIDE ordinary identifiers (task_x, risk-y,
# disk_z, torchbearer w) and blanket-redact conversation prose that is never
# retained raw. Applied per alternative — one lookbehind before the join would
# bind to the first branch only.
_LEFT_BOUNDARY = r"(?<![A-Za-z0-9_\-])"
_SECRET_TEXT_PATTERN = re.compile(
    "|".join(
        _LEFT_BOUNDARY
        + (re.escape(p.rstrip()) + r"\s+" if p.endswith(" ") else re.escape(p))
        + _TOKEN_BODY
        for p in _SECRET_VALUE_PREFIXES
    ),
    re.IGNORECASE,
)
# Necessary substrings of any _SECRET_TEXT_PATTERN match, in casefolded text. casefold (not lower)
# because re.IGNORECASE equates U+017F with "s" and U+212A with "k". "cg_l" stops short of the
# "i" in cg_live_: IGNORECASE also equates U+0131 (dotless i) with "i", which casefold leaves alone.
_SECRET_FAST_MARKERS: Final[tuple[str, ...]] = ("cg_l", "sk-", "sk_", "bearer")


def scrub_secrets_text(text: str) -> str:
    """Replace credential-shaped substrings in free text with REDACTED; keep the rest verbatim.

    Matches a cg_live_/sk-/sk_/Bearer-prefixed run over _MIN_CREDENTIAL_LEN chars —
    same shape the host's audit redaction treats as a live credential — but ONLY where the
    prefix starts a token (_LEFT_BOUNDARY): an identifier that merely contains one
    (task_/risk-/disk_/torchbearer) is prose and survives verbatim. Conversation
    prose around a match is left untouched.
    """
    if not text:
        return text
    folded = text.casefold()
    if not any(m in folded for m in _SECRET_FAST_MARKERS):
        return text
    return _SECRET_TEXT_PATTERN.sub(
        lambda m: REDACTED if len(m.group(0)) > _MIN_CREDENTIAL_LEN else m.group(0), text
    )


# Non-prefix credential SHAPES, kept as a separate compiled pattern from _SECRET_TEXT_PATTERN so the
# prefix pattern (and its parity/fast-marker contracts) stay untouched. Case-SENSITIVE as a whole:
# AKIA, ASIA and the upper-case env-var key names are fixed-case. A KEY name has three alternatives:
# upper-case unquoted (kv), any case unquoted (kvi, no brackets in the value, so source like
# ``token=secrets.token_urlsafe(32)`` stops short) and any case with a quoted value (q). The gates
# in _secret_length decide which values are credentials.
# CLIENT_SECRET, DB_PASSWORD and AWS_SECRET_ACCESS_KEY are covered through their trailing key word:
# the left boundary lets an underscore precede it. PWD is not a key name, because a shell uses it
# for the working directory.
# Vendor-prefixed tokens (GitHub/GitLab/Slack) are their own pattern, run first: inside the shape
# pattern a KEY=value match would swallow the token and leave it unredacted below the entropy gate.
# Every quantifier in the shape pattern is bounded and every negated class excludes the literal that
# follows it, so a failed match never backtracks one character at a time. The quoted value is
# possessive and stops at the next quote of its kind, so no character is in more than one value of
# that kind. The vendor body is unbounded but its left boundary stops a restart inside the same
# token run. All stay linear.
_HEX32 = r"(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])"
_B64URL = r"[A-Za-z0-9_\-]"
_PEM_HEADER = r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----"
_PEM_FOOTER = r"-----END [A-Z ]{0,30}PRIVATE KEY-----"
_KV_KEY_NAMES = (
    r"PASSWORD|PASSWD|SECRET_ACCESS_KEY|SECRET_KEY|SECRET|TOKEN|API_KEY|APIKEY|AUTH_TOKEN"
    r"|PRIVATE_KEY|ACCESS_KEY"
)
_VENDOR_TOKEN_PATTERN = re.compile(
    rf"{_LEFT_BOUNDARY}(?:ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|glpat-|xox[abpr]-){_B64URL}{{16,}}"
)
_SECRET_SHAPE_PATTERN = re.compile(
    "|".join(
        (
            rf"{_HEX32}\.[A-Za-z0-9]{{16,128}}",
            rf"eyJ{_B64URL}{{5,500}}\.{_B64URL}{{8,500}}\.{_B64URL}{{8,500}}",
            r"(?<![0-9A-Z])A[KS]IA[0-9A-Z]{16}(?![0-9A-Z])",
            rf"{_PEM_HEADER}(?:(?!-----END)[\s\S]){{0,4096}}(?:{_PEM_FOOTER})?",
            r"(?P<url_scheme>[A-Za-z][A-Za-z0-9+.\-]{0,20}://)"
            r"(?P<url_user>[^:@/\s]{1,128}):(?P<url_pass>[^@/\s]{1,256})@",
            rf"(?<![A-Za-z0-9])(?P<kv_key>{_KV_KEY_NAMES})"
            r"(?P<kv_sep>\s{0,8}[=:]\s{0,8})(?P<kv_val>[^\s\x22'`]{8,256})",
            rf"(?<![A-Za-z0-9])(?P<kvi_key>(?i:{_KV_KEY_NAMES}))"
            r"(?P<kvi_sep>\s{0,8}[=:]\s{0,8})(?P<kvi_val>[^\s\x22'`()\[\]{}<>]{8,256})",
            rf"(?<![A-Za-z0-9])(?P<q_key>(?i:{_KV_KEY_NAMES}|X-API-KEY))"
            r"(?P<q_sep>(?:\\?[\x22'`])?\s{0,8}[=:]\s{0,8})(?P<q_open>\\?(?P<q_mark>[\x22'`]))"
            r"(?P<q_val>(?:(?!\\?(?P=q_mark))\S){8,4096}+)(?=(?P=q_open))",
            r"(?<![A-Za-z0-9])(?P<hdr_key>(?i:X-API-KEY))"
            r"(?P<hdr_sep>\s{0,8}:\s{0,8})(?P<hdr_val>[^\s\x22'`]{16,256})",
            r"(?<![A-Za-z0-9])(?P<basic_prefix>(?i:Authorization)\s{0,8}[=:]\s{0,8}"
            r"(?i:Basic)\s{1,8})(?P<basic_val>[A-Za-z0-9+/_\-]{8,512}={0,2})",
            r"(?P<proxy_prefix>https?://[^/\s]{1,253}/)"
            r"(?P<proxy_token>[A-Za-z0-9_\-]{43})(?=[/?\s\x22'`]|$)",
        )
    )
)


_MIN_SHORT_LEN = 8
_MIN_GATED_LEN = 16
_WEAK_SYMBOLS = "_-./:,"
# A run of 20 or more letters and digits that ends the value, or ends before plain punctuation.
_ALNUM_RUN = re.compile(r"[A-Za-z0-9]{20,}+(?=\Z|[;,&\\]|\.(?![A-Za-z0-9]))")
# What follows an unquoted value that a bracket cut short: a call, a subscript or a generic type.
_CUT_AT_BRACKET = re.compile(r"[(\[{]|<(?!/)|[)\]}>][A-Za-z0-9]")
_PLACEHOLDER = re.compile(
    r"\$\{?(?:[A-Z_][A-Z0-9_]*|[a-z_][a-z0-9_]*)\}?"
    r"|%[A-Z_][A-Z0-9_]*%"
    r"|<(?:[A-Z0-9_\-]+|[a-z0-9_\-]+)>"
)
# A written escape such as \n, or a final backslash that escapes the quote behind the value.
_ESCAPE = re.compile(r"\\(?:[nrt]|\Z)")
# A redaction that punctuation follows. A later pass keeps it, so it keeps the text behind it too.
_REDACTED_HEAD = re.compile(re.escape(REDACTED) + r"(?:\Z|[.,;&\\])")


def _character_class_count(value: str) -> int:
    """How many of {upper, lower, digit, symbol} appear at least once in value."""
    count = sum(any(cls(ch) for ch in value) for cls in (str.isupper, str.islower, str.isdigit))
    return count + any(not ch.isalnum() for ch in value)


def _decodes_to_user_and_password(value: str) -> bool:
    """True when a Basic credential is base64 of printable ``user:password`` text."""
    core = value.rstrip("=").replace("-", "+").replace("_", "/")
    try:
        decoded = base64.b64decode(core + "=" * (-len(core) % 4), validate=True).decode()
    except ValueError:
        return False
    return ":" in decoded and decoded.isprintable()


def _has_upper_lower_digit(value: str) -> bool:
    return all(any(map(cls, value)) for cls in (str.isupper, str.islower, str.isdigit))


def _has_letter_and_digit(value: str) -> bool:
    return any(map(str.isalpha, value)) and any(map(str.isdigit, value))


def _looks_random(value: str) -> bool:
    """The gate of a short value: upper, lower and digit, or letter, digit and a strong symbol."""
    return _has_upper_lower_digit(value) or (
        _has_letter_and_digit(value)
        and any(not ch.isalnum() and ch not in _WEAK_SYMBOLS for ch in value)
    )


def _alnum_secret_length(value: str) -> int:
    """Length of the hex or base32 style secret at the start of value, or 0."""
    if not (m := _ALNUM_RUN.match(value)):
        return 0
    run = m.group()
    return len(run) if sum(map(str.isdigit, run)) >= 4 and not run.isdigit() else 0


def _unquoted_secret_length(m: re.Match[str], key_form: str) -> int:
    """The gate of a KEY=value match. key_form is ``kv`` (upper-case key) or ``kvi``."""
    value = m[f"{key_form}_val"]
    if _REDACTED_HEAD.match(value):
        return 0
    if len(value) >= _MIN_GATED_LEN and (
        _character_class_count(value) >= 3 if key_form == "kv" else _has_upper_lower_digit(value)
    ):
        return len(value)
    if _CUT_AT_BRACKET.match(m.string, m.end(f"{key_form}_val")):
        return 0
    if length := _alnum_secret_length(value):
        return length
    # A short value ends at an escape, so the escape and the text behind it stay.
    core = _ESCAPE.split(value, maxsplit=1)[0]
    short = "=" in m[f"{key_form}_sep"] and _MIN_SHORT_LEN <= len(core) < _MIN_GATED_LEN
    return len(core) if short and _looks_random(core) and not _PLACEHOLDER.fullmatch(core) else 0


def _is_quoted_secret(key: str, value: str) -> bool:
    """The gate of a quoted value. From 16 characters it is the gate of the unquoted twin."""
    if _PLACEHOLDER.fullmatch(value):
        return False
    if len(value) < _MIN_GATED_LEN:
        return _looks_random(value)
    if _alnum_secret_length(value) == len(value):
        return True
    if key.upper() == "X-API-KEY":
        return _has_letter_and_digit(value)
    return _character_class_count(value) >= 3 if key.isupper() else _has_upper_lower_digit(value)


_GATED_VALUE_GROUPS = ("kv_val", "kvi_val", "q_val", "hdr_val", "basic_val", "proxy_token")


def _secret_length(m: re.Match[str], group: str) -> int:
    """How many characters of a gated value to hide, from its start. 0 keeps the value.

    KEY=value secrets need 16 characters and three character classes (upper-case key) or an
    upper-case letter, a lower-case letter and a digit (any other case). A run of 20 or more letters
    and digits with 4 digits and a letter also passes. After ``=`` or inside quotes, 8 to 15
    characters pass when they look random. A header value needs a letter and a digit, a Basic value
    must decode to printable ``user:password`` text and a proxy token needs three character classes.
    """
    value = m[group]
    match group:
        case "kv_val" | "kvi_val":
            return _unquoted_secret_length(m, group.removesuffix("_val"))
        case "q_val":
            secret = _is_quoted_secret(m["q_key"], value)
        case "hdr_val":
            secret = _has_letter_and_digit(value)
        case "basic_val":
            secret = _decodes_to_user_and_password(value)
        case _:
            secret = _character_class_count(value) >= 3
    return len(value) if secret else 0


def _redact_shape_match(m: re.Match[str]) -> tuple[str, int]:
    """The replacement for a match and the position where the scan continues.

    URL userinfo and the gated forms keep the scheme, user, host, key name and quotes. A gated value
    that fails its gate is kept, and the scan continues at its start, so a whole-match shape (JWT,
    AWS key, dotted hex) that the match swallowed is still found.
    """
    for group in _GATED_VALUE_GROUPS:
        if m[group] is not None:
            start = m.start(group)
            kept = m.string[m.start() : start]
            length = _secret_length(m, group)
            return (kept + REDACTED, start + length) if length else (kept, start)
    if m["url_pass"] is not None:
        return f"{m['url_scheme']}{m['url_user']}:{REDACTED}@", m.end()
    return REDACTED, m.end()


def _scan_shapes(text: str) -> str:
    """Apply the shape pattern left to right. Each step moves forward. A declined value is read again
    once, and a quoted value ends at the next quote of its kind, so the work stays linear."""
    parts: list[str] = []
    pos = 0
    while m := _SECRET_SHAPE_PATTERN.search(text, pos):
        replacement, end = _redact_shape_match(m)
        parts += (text[pos : m.start()], replacement)
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def scrub_secret_shapes(text: str) -> str:
    """Mask non-prefix credential shapes: dotted-hex keys, JWTs, AWS AKIA and ASIA key ids, PEM
    private keys, URL userinfo passwords, KEY=value secrets (any key case, also quoted and JSON
    forms), ``X-API-Key`` values, ``Authorization: Basic`` credentials, proxy-token URL segments
    and vendor token prefixes.

    Linear-time and raises nothing on str input; a caller that stores the result must still drop
    the record when this raises (non-str input, MemoryError) rather than persist the raw text.

    These forms stay visible, by design of the patterns. Free-text credentials in them are stored
    as written.

    - A value under 8 characters, and a value of letters only.
    - An unquoted value of 8 to 15 characters after ``:``.
    - A value of 8 to 15 characters without upper, lower and digit, or letter, digit and a symbol
      other than ``_ - . / : ,``.
    - A longer value that fails its gate and is not a run of 20 letters and digits with 4 digits.
    - An unquoted value that a bracket cuts, unless its first part passes the gate of 16
      characters.
    - A placeholder such as ``$NAME``, ``${NAME}``, ``%NAME%`` or ``<name>``, when it is quoted or
      under 16 characters.
    - A quoted value with whitespace or a quote of its own kind, over 4096 characters, or inside
      quotes that are escaped twice.
    - A camelCase key name (``clientSecret=...``), a key name that the list does not hold
      (``PWD``, ``passphrase``), and the ``:=`` and ``=>`` separators.
    - Credentials passed as ``curl -u user:pass``.
    - The part of an unquoted value beyond 256 characters, and of a PEM private key body beyond
      4096 characters.
    """
    if not text:
        return text
    return _scan_shapes(_VENDOR_TOKEN_PATTERN.sub(REDACTED, text))


def scrub_for_storage(text: str) -> str:
    """Prefix pass then shape pass: the scrub for text stored verbatim (tool excerpts, queries).

    Callers must drop the record, never store the raw text, when this raises.
    """
    return scrub_secret_shapes(scrub_secrets_text(text))
