"""Credential-shaped substring scrubbing for free text — stdlib-only so memory/ owns it.

The constants mirror the gateway's audit-redaction and secret-scrub modules (the gateway's
tests assert they cannot drift): memory/ may not import the gateway, and the scrub must run
wherever memory text is written or logged.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable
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
            r"(?P<hdr_sep>\s{0,8}:\s{0,8})(?P<hdr_val>[^\s\x22'`]{8,256})",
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
# A name such as Base64Url, with one run of digits between words. Punctuation can follow it.
_NAME_WITH_NUMBER = re.compile(
    r"[A-Za-z][a-z]++(?:[A-Z][a-z]++)*+[0-9]++(?:[A-Z][a-z]++)++[;,.:)\]}|=]*+"
)
# A written escape such as \n, or a final backslash that escapes the quote behind the value.
_ESCAPE = re.compile(r"\\(?:[nrt]|\Z)")
# A file path is no secret. It starts at the home, at the working directory or at a common root, and
# it holds path characters only. Punctuation and a written escape can follow it. Base64 that starts
# with "/" starts with none of these roots.
_FILE_PATH = re.compile(
    r"(?:~|\.\.?|/(?:home|Users|etc|var|opt|root|run|usr|tmp|mnt|app))"
    r"/[\w.\-/~@+]*+[;,:&)\]}]*+(?:\\[nrt])*+\\?"
)
# The length at which an unquoted or header pattern ends, and the characters that such a value holds
# behind that length.
_MAX_UNQUOTED_LEN = 256
_TAILS = {
    "kv_val": re.compile(r"[^\s\x22'`]*+"),
    "kvi_val": re.compile(r"[^\s\x22'`()\[\]{}<>]*+"),
    "hdr_val": re.compile(r"[^\s\x22'`]*+"),
}
# The name of a further assignment, up to its separator. The second number is how far the
# separator can sit behind the end of a value.
_NEXT_KEY = re.compile(
    rf"(?<![A-Za-z0-9])(?i:{_KV_KEY_NAMES}|X-API-KEY)(?:\\?[\x22'`])?\s{{0,8}}[=:]"
)
_NEXT_KEY_REACH = 16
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


def _looks_random_after_colon(value: str) -> bool:
    """The gate of a short value after ``:``. YAML and prose put plain words and type names there,
    so the value also needs two digits, and a name such as ``Base64Url`` does not pass."""
    return (
        sum(map(str.isdigit, value)) >= 2
        and _looks_random(value)
        and not _NAME_WITH_NUMBER.fullmatch(value)
    )


def _alnum_secret_length(value: str) -> int:
    """Length of the hex or base32 style secret at the start of value, or 0."""
    if not (m := _ALNUM_RUN.match(value)):
        return 0
    run = m.group()
    return len(run) if sum(map(str.isdigit, run)) >= 4 and not run.isdigit() else 0


def is_only_redaction(text: str) -> bool:
    """True when *text* holds a redaction mark, and no letter or digit outside of the marks."""
    return REDACTED in text and not any(map(str.isalnum, text.replace(REDACTED, "")))


def _is_file_path(value: str) -> bool:
    return _FILE_PATH.fullmatch(value) is not None


def _short_value_length(value: str, gate: Callable[[str], bool]) -> int:
    """How many characters of a short unquoted value to hide. It ends at a written escape, so the
    escape and the text behind it stay. A placeholder and a file path stay."""
    core = _ESCAPE.split(value, maxsplit=1)[0]
    if len(core) < _MIN_SHORT_LEN or _PLACEHOLDER.fullmatch(core) or _is_file_path(core):
        return 0
    # A redaction mark of an earlier pass does not count for the gate.
    return len(core) if gate(core.replace(REDACTED, "")) else 0


def _header_secret_length(value: str) -> int:
    """The gate of an ``X-API-Key`` value. Under 16 characters it is the gate of a short value
    after ``:``, and a call or a subscript stays."""
    if len(value) >= _MIN_GATED_LEN:
        return len(value) if _has_letter_and_digit(value) and not _is_file_path(value) else 0
    if _CUT_AT_BRACKET.search(value):
        return 0
    return _short_value_length(value, _looks_random_after_colon)


def _unquoted_secret_length(m: re.Match[str], key_form: str) -> int:
    """The gate of a KEY=value match. key_form is ``kv`` (upper-case key) or ``kvi``."""
    value = m[f"{key_form}_val"]
    if _REDACTED_HEAD.match(value) or _is_file_path(value):
        return 0
    if len(value) >= _MIN_GATED_LEN and (
        _character_class_count(value) >= 3 if key_form == "kv" else _has_upper_lower_digit(value)
    ):
        return len(value)
    if _CUT_AT_BRACKET.match(m.string, m.end(f"{key_form}_val")):
        return 0
    if length := _alnum_secret_length(value):
        return length
    if "=" in m[f"{key_form}_sep"]:
        return _short_value_length(value, _looks_random)
    length = _short_value_length(value, _looks_random_after_colon)
    return length if length < _MIN_GATED_LEN else 0


def _is_quoted_secret(key: str, value: str) -> bool:
    """The gate of a quoted value. A value that looks random passes at every length from 8. From
    16 characters the gate of the unquoted twin passes it too."""
    if _PLACEHOLDER.fullmatch(value) or _is_file_path(value):
        return False
    if _looks_random(value):
        return True
    if len(value) < _MIN_GATED_LEN:
        return False
    if _alnum_secret_length(value) == len(value):
        return True
    if key.upper() == "X-API-KEY":
        return _has_letter_and_digit(value)
    return _character_class_count(value) >= 3 if key.isupper() else _has_upper_lower_digit(value)


_GATED_VALUE_GROUPS = ("kv_val", "kvi_val", "q_val", "hdr_val", "basic_val", "proxy_token")


def _secret_length(m: re.Match[str], group: str) -> int:
    """How many characters of a gated value to hide, from its start. 0 keeps the value.

    After ``=`` or inside quotes, a value of 8 or more characters passes when it looks random. It
    then holds an upper-case letter, a lower-case letter and a digit, or a letter, a digit and a
    strong symbol. A KEY=value secret of 16 characters also passes with three character classes
    (upper-case key) or with an upper-case letter, a lower-case letter and a digit (any other case).
    A run of 20 or more letters and digits with 4 digits and a letter also passes. A file path does
    not pass. After ``:`` without quotes, a value of 8 to 15 characters needs two digits too. A
    header value of 16 or more characters needs a letter and a digit, a Basic value must decode to
    printable ``user:password`` text and a proxy token needs three character classes.
    """
    value = m[group]
    match group:
        case "kv_val" | "kvi_val":
            return _unquoted_secret_length(m, group.removesuffix("_val"))
        case "q_val":
            secret = _is_quoted_secret(m["q_key"], value)
        case "hdr_val":
            return _header_secret_length(value)
        case "basic_val":
            secret = _decodes_to_user_and_password(value)
        case _:
            secret = _character_class_count(value) >= 3
    return len(value) if secret else 0


def _before_next_key(m: re.Match[str], start: int, length: int) -> int:
    """*length*, or less when the hidden part ends in the name of the next assignment. A value
    with no space before that name would take the name with it, and its value would stay."""
    end = start + length
    for found in _NEXT_KEY.finditer(m.string, start, end + _NEXT_KEY_REACH):
        if found.start() < end <= found.end():
            return found.start() - start
    return length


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
            if length and group in _TAILS:
                length = _before_next_key(m, start, length)
            if not length:
                return kept, start
            end = start + length
            # A value at the upper bound of its pattern can go on. Hide the rest of it too, so
            # that a later pass finds no tail behind the mark.
            tail = _TAILS.get(group) if length == _MAX_UNQUOTED_LEN else None
            if tail and (rest := tail.match(m.string, end)):
                end = rest.end()
            # A backslash at the end can escape the quote behind the value, as in encoded JSON.
            # It stays, so that the text stays valid.
            end = start + len(m.string[start:end].rstrip("\\"))
            return kept + REDACTED, end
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
    as written. ``docs/how-it-works.md`` holds the same list.

    - A value under 8 characters, and a value of letters only.
    - After ``=`` or in quotes, a value that does not look random: upper, lower and digit, or
      letter, digit and a symbol other than ``_ - . / : ,``. From 16 characters the longer gate of
      its key, or a run of 20 letters and digits with 4 digits, can still hide it.
    - After ``:`` without quotes, a value of 8 to 15 characters that does not look random, has
      fewer than 2 digits or is a name such as ``Base64Url``.
    - After ``:`` without quotes, a value of 16 or more characters that fails the longer gate of its
      key and is no run of 20 letters and digits with 4 digits.
    - An unquoted value that a bracket cuts, such as a call, unless its first part passes the gate
      of 16 characters.
    - A file path: a value that starts with ``~/``, ``./``, ``../`` or a common root directory
      such as ``/home/`` or ``/etc/``, and holds path characters only.
    - A placeholder such as ``$NAME``, ``${NAME}``, ``%NAME%`` or ``<name>``, when it is quoted or
      under 16 characters.
    - A quoted value with whitespace or a quote of its own kind, over 4096 characters, or inside
      quotes that are escaped twice.
    - A camelCase key name (``clientSecret=...``), a key name that the list does not hold
      (``PWD``, ``passphrase``), and the ``:=`` and ``=>`` separators.
    - Quotes written as XML entities, as a model reply can hold them
      (``&quot;password&quot;: &quot;...&quot;``).
    - A ``KEY=value`` that follows an AWS key id with no separator between them.
    - Credentials passed as ``curl -u user:pass``.
    - The part of a PEM private key body beyond 4096 characters.
    - A secret that the text states without a key name, when it has no known shape.

    The scrub can also hide normal text. For example, it hides the value in
    ``next_token=page2&limit=100``.
    """
    if not text:
        return text
    return _scan_shapes(_VENDOR_TOKEN_PATTERN.sub(REDACTED, text))


def scrub_for_storage(text: str) -> str:
    """Prefix pass then shape pass: the scrub for text that memory stores, verbatim or derived.

    Callers must drop the record, never store the raw text, when this raises.
    """
    return scrub_secret_shapes(scrub_secrets_text(text))


def scrub_derived_text(text: str) -> str:
    """``scrub_for_storage`` for a claim, a digest or a name that memory derives. It trims the text.
    It returns "" when only a redaction remains, so that the caller drops the record."""
    clean = scrub_for_storage(text).strip()
    return "" if is_only_redaction(clean) else clean
