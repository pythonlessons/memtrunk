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
# In encoded text a written sequence can stand directly before a secret: an escape such as \n,
# \x0a or \u00e9, a percent-encoded byte such as %0A, or the end of a terminal color code such as
# [0m. The position behind such a sequence is a token start too. The lookbehinds take no character,
# so the sequence stays. They read the last backslash only, so JSON inside JSON needs no further
# form. A lookahead for the first letter stands before each border, because that test is cheap.
_AFTER_ESCAPE = (
    r"(?<=\\[nrtbfva0])|(?<=\\x[0-9A-Fa-f]{2})|(?<=\\u[0-9A-Fa-f]{4})|(?<=\\U[0-9A-Fa-f]{8})"
    r"|(?<=%[0-9A-Fa-f]{2})"
    r"|(?<=[\[;][mK])|(?<=[\[;][0-9][mK])|(?<=[\[;][0-9]{2}[mK])|(?<=[\[;][0-9]{3}[mK])"
)
_TOKEN_START = rf"(?:(?<![A-Za-z0-9_\-])|{_AFTER_ESCAPE})"
# The gap after "bearer": real white space, %20, %09, %0A, %0D and a written \f, \n, \r, \t or
# \v with any number of backslashes. Other sequences, such as \u0020, are no gap.
_BEARER_GAP = r"(?:\s++|%20|%0[9AaDd]|\\++[fnrtv])++"
_SECRET_TEXT_PATTERN = re.compile(
    "|".join(
        f"(?={p[0]})"
        + _TOKEN_START
        + (re.escape(p.rstrip()) + _BEARER_GAP if p.endswith(" ") else re.escape(p))
        + _TOKEN_BODY
        for p in _SECRET_VALUE_PREFIXES
    ),
    re.IGNORECASE,
)
# Necessary substrings of any _SECRET_TEXT_PATTERN match, in casefolded text. casefold (not lower)
# because re.IGNORECASE equates U+017F with "s" and U+212A with "k". "cg_l" stops short of the
# "i" in cg_live_: IGNORECASE also equates U+0131 (dotless i) with "i", which casefold leaves alone.
_SECRET_FAST_MARKERS: Final[tuple[str, ...]] = ("cg_l", "sk-", "sk_", "bearer")


# The scheme of a URL. The URL patterns need it, so it stays in front of "://".
_SCHEME_END = re.compile(r"https?\Z")


def _is_long_enough(token: str) -> bool:
    """The length rule of the prefix pass. A backslash of a written escape does not count."""
    return len(token) - token.count("\\") > _MIN_CREDENTIAL_LEN


def _kept_end(text: str, start: int, end: int) -> re.Match[str] | None:
    """The end of text[start:end] that a later pattern needs. Only the last characters can hold it,
    so the search reads no more."""
    return _KEPT_END.search(text, max(start, end - _KEPT_END_LEN), end)


def _length_before_kept_end(value: str) -> int:
    """The length of *value* without an end that a later pattern needs."""
    kept = _kept_end(value, 0, len(value))
    return kept.start() if kept else len(value)


def _redact_token(m: re.Match[str]) -> str:
    """The mark for a prefix or vendor token. A match can end in text that a later pattern needs: a
    key name, a key block header, a Basic header or a URL scheme. That end stays."""
    if kept := _kept_end(m.string, m.start(), m.end()):
        return REDACTED + kept[0]
    if m.string.startswith("://", m.end()):
        if scheme := _SCHEME_END.search(m.string, m.start(), m.end()):
            return REDACTED + scheme[0]
    return REDACTED + m[0][_before_next_key(m, m.start(), len(m[0])) :]


def _next_bearer(text: str, end: int) -> re.Match[str] | None:
    """The ``Bearer`` match that starts at the last word before *end*. A hidden part can take that
    word, and the token behind the word would stay."""
    if text[end - 6 : end].casefold() != "bearer":
        return None
    behind = _SECRET_TEXT_PATTERN.match(text, end - 6)
    return behind if behind and _is_long_enough(behind[0]) else None


def _value_end(m: re.Match[str], start: int, floor: int, tail: re.Pattern[str]) -> int:
    """Where the unquoted value from *start* ends, at *floor* at the earliest. Punctuation at the end
    stays."""
    stop = _long_value_end(m, start, floor, tail)
    return floor + len(m.string[floor:stop].rstrip(",;:.&\\"))


def _token_mark(m: re.Match[str]) -> tuple[str, int]:
    """The replacement for a token match and where the hidden part ends. A match can hold a key
    name, as ``Bearer token=abc`` in ``Bearer token=abc!def``. The rest of that value is hidden too,
    because no later pattern can read it behind the mark."""
    if (key := _NEXT_KEY.search(m.string, m.start() + 1, m.end())) and key.end() < m.end():
        tail = _TAILS["kv_val" if key[0].isupper() else "kvi_val"]
        if (end := _value_end(m, key.end(), m.end(), tail)) > m.end():
            return REDACTED, end
    mark = _redact_token(m)
    # The match ends in a key name. The name stays, and its value is hidden.
    if name := mark.removeprefix(REDACTED):
        found = _NEXT_KEY.match(m.string, m.end() - len(name))
        if found and not found[0].casefold().startswith("authorization"):
            tail = _TAILS["kv_val" if found[0].isupper() else "kvi_val"]
            if (end := _value_end(m, found.end(), found.end(), tail)) > found.end():
                return REDACTED + found[0] + REDACTED, end
    # A vendor token holds no "=". Text behind one that follows directly is hidden with it.
    elif m.string.startswith("=", m.end()):
        if (end := _value_end(m, m.end() + 1, m.end() + 1, _TAILS["kv_val"])) > m.end() + 1:
            return mark, end
    return mark, m.end()


def _scan_tokens(text: str, pattern: re.Pattern[str]) -> str:
    """Apply a token pattern left to right. A match that is not hidden takes no text, so a second
    ``Bearer`` inside it is still read."""
    parts: list[str] = []
    done = pos = 0
    while m := pattern.search(text, pos):
        if not _is_long_enough(m[0]):
            pos = m.start() + 1
            continue
        parts.append(text[done : m.start()])
        mark, done = _token_mark(m)
        # The mark for the token behind a last word "bearer" covers the first mark too.
        while behind := _next_bearer(text, done):
            mark, done = _token_mark(behind)
        parts.append(mark)
        pos = done
    parts.append(text[done:])
    return "".join(parts)


def scrub_secrets_text(text: str) -> str:
    """Replace credential-shaped substrings in free text with REDACTED; keep the rest verbatim.

    Matches a cg_live_/sk-/sk_/Bearer-prefixed run over _MIN_CREDENTIAL_LEN chars —
    same shape the host's audit redaction treats as a live credential — but ONLY where the
    prefix starts a token (_TOKEN_START): an identifier that merely contains one
    (task_/risk-/disk_/torchbearer) is prose and survives verbatim. Conversation
    prose around a match is left untouched.
    """
    if not text:
        return text
    folded = text.casefold()
    if not any(m in folded for m in _SECRET_FAST_MARKERS):
        return text
    return _scan_tokens(text, _SECRET_TEXT_PATTERN)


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
# token run or behind one of its dots. A URL password is unbounded too, and it stops at the "/" of a
# next URL. All stay linear.
_HEX32 = rf"(?=[0-9a-fA-F])(?:(?<![0-9a-fA-F])|{_AFTER_ESCAPE})[0-9a-fA-F]{{32}}(?![0-9a-fA-F])"
_B64URL = r"[A-Za-z0-9_\-]"
_PEM_HEADER = r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----"
_PEM_FOOTER = r"-----END [A-Z ]{0,30}PRIVATE KEY-----"
# A PGP private key block is longer than a PEM key, so it has its own bound. A block with a footer
# is hidden up to the footer. Without a footer, a header counts only when a line break or the end of
# the text stands behind it, so a text that only names the header stays. Such a cut block ends before
# a double quote and its backslashes, so that a JSON string that holds it stays valid. Each body
# stops at the next block line, so many headers stay linear.
_PGP_HEADER = r"-----BEGIN PGP PRIVATE KEY BLOCK-----"
_PGP_FOOTER = r"-----END PGP PRIVATE KEY BLOCK-----"
_PGP_BLOCK = rf"{_PGP_HEADER}(?:(?!-----(?:BEGIN|END))[\s\S]){{0,16384}}+{_PGP_FOOTER}"
_PGP_CUT_BLOCK = (
    rf"{_PGP_HEADER}(?=[ \t]{{0,8}}+(?:[\r\n]|\\++(?:[nr]|u000[aAdD]|x0[aAdD])|\Z))"
    r"(?:[^\x22\\\-]|\\++(?!\x22)|-(?!----(?:BEGIN|END))){0,16384}+"
)
_KV_KEY_NAMES = (
    r"PASSWORD|PASSWD|SECRET_ACCESS_KEY|SECRET_KEY|SECRET|TOKEN|API_KEY|APIKEY|AUTH_TOKEN"
    r"|PRIVATE_KEY|ACCESS_KEY"
)
# The scan reads a URL password up to 256 characters. _URL_LEFT hides the rest afterwards, so that
# every other rule reads a longer one first. It reads three forms: a mask that took the scheme with
# it, a password that holds a mask or is over 256 characters, and such a long one whose "@" a value
# inside it took. A password over 256 characters stops at a double quote, so that it does not run
# through the fields of a JSON text. A list behind a port, as "host:8080,...", is no password.
_URL_USER_PART = r"://[^:@/\s]{1,128}:"
_URL_PASSWORD = r"[^@/\s]{1,256}+[^@/\s\x22]*+"
_URL_LEFT = re.compile(
    rf"({re.escape(REDACTED)}{_URL_USER_PART}){_URL_PASSWORD}@"
    rf"|({_URL_USER_PART})(?![0-9]{{1,5}}+[,;])"
    rf"(?:(?=[^@/\s]{{257}}|[^@/\s]{{0,256}}?{re.escape(REDACTED)}){_URL_PASSWORD}@"
    rf"|(?=[^@/\s]{{257}})[^@/\s\x22]*{re.escape(REDACTED)})"
)
# The left border of a key or header name. An underscore can precede a name.
_KEY_BOUNDARY = rf"(?:(?<![A-Za-z0-9])|{_AFTER_ESCAPE})"
# The end of a hidden part that a later pattern needs: the first word of a key block header, and a
# Basic header with no space behind its separator. The header counts where the Basic pattern reads it.
_KEPT_END = re.compile(rf"(?:-----BEGIN|{_KEY_BOUNDARY}(?i:Authorization)[=:](?i:Basic))\Z")
_KEPT_END_LEN = len("Authorization=Basic")


def _dot_parts(part: str, whole_shape: str = "") -> str:
    """The further parts of a token, each behind a dot and matched by *part*. A part that names a key
    or starts a URL belongs to the text behind the token, and so does a part that *whole_shape*
    declines."""
    key = rf"(?i:{_KV_KEY_NAMES}|X-API-KEY|Authorization)(?:\\?[\x22'`])?\s{{0,8}}[=:]"
    scheme = r"[A-Za-z][A-Za-z0-9\-]{0,14}+://"
    return rf"(?:\.(?!{key}|{scheme}){whole_shape}{part})*+"


# A token part that holds a digit.
_DIGIT_PART = rf"(?=[A-Za-z_\-]*+[0-9]){_B64URL}++"
# A whole JWT or dotted hex key that starts somewhere in a run of token characters. A token takes it
# all when it starts in the first run, and each further one that is joined to it. A part behind a dot
# in which it starts is left to the rule for that shape, which hides all of it, and the token would
# take its first part only. The match ends before the last part, so that a next shape in that part
# is found too.
_SHAPE_START = (
    rf"{_B64URL}*?(?:eyJ{_B64URL}{{5,500}}+\.{_B64URL}{{8,500}}+\.(?={_B64URL}{{8}})"
    r"|(?<![0-9a-fA-F])[0-9a-fA-F]{32}\.(?=[A-Za-z0-9]{16}))"
)
_NO_SHAPE = rf"(?!{_SHAPE_START})"
_TOKEN_RUN_OR_SHAPE = rf"(?:(?:{_SHAPE_START})++{_B64URL}*+|{_B64URL}{{16,}}+)"
# A ghs_ token can end in a JWT, so it takes every part. A routable glpat- token holds short parts
# with a digit in each. Behind another prefix a part counts only when it is as long as a token body.
# So a file extension or a host name mostly stays.
_VENDOR_TOKEN_PATTERN = re.compile(
    rf"(?=[gx]){_TOKEN_START}(?:ghs_{_B64URL}{{16,}}+{_dot_parts(_B64URL + '++')}"
    rf"|glpat-{_TOKEN_RUN_OR_SHAPE}{_dot_parts(_DIGIT_PART, _NO_SHAPE)}"
    rf"|(?:ghp_|gho_|ghu_|ghr_|github_pat_|xox[abpr]-){_TOKEN_RUN_OR_SHAPE}"
    rf"{_dot_parts(_B64URL + '{16,}+', _NO_SHAPE)})"
)
_SECRET_SHAPE_PATTERN = re.compile(
    "|".join(
        (
            rf"{_HEX32}\.[A-Za-z0-9]{{16,128}}",
            rf"eyJ{_B64URL}{{5,500}}\.{_B64URL}{{8,500}}\.{_B64URL}{{8,500}}",
            rf"(?=A)(?:(?<![0-9A-Z])|{_AFTER_ESCAPE})A[KS]IA[0-9A-Z]{{16}}(?![0-9A-Z])",
            rf"{_PEM_HEADER}(?:(?!-----END)[\s\S]){{0,4096}}(?:{_PEM_FOOTER})?",
            _PGP_BLOCK,
            _PGP_CUT_BLOCK,
            r"(?P<url_scheme>[A-Za-z][A-Za-z0-9+.\-]{0,20}://)"
            r"(?P<url_user>[^:@/\s]{1,128}):(?P<url_pass>[^@/\s]{1,256})@",
            rf"(?=[PSTA]){_KEY_BOUNDARY}(?P<kv_key>{_KV_KEY_NAMES})"
            r"(?P<kv_sep>\s{0,8}[=:]\s{0,8})(?P<kv_val>[^\s\x22'`]{8,256})",
            rf"(?=(?i:[psta])){_KEY_BOUNDARY}(?P<kvi_key>(?i:{_KV_KEY_NAMES}))"
            r"(?P<kvi_sep>\s{0,8}[=:]\s{0,8})(?P<kvi_val>[^\s\x22'`()\[\]{}<>]{8,256})",
            rf"(?=(?i:[pstax])){_KEY_BOUNDARY}(?P<q_key>(?i:{_KV_KEY_NAMES}|X-API-KEY))"
            r"(?P<q_sep>(?:\\?[\x22'`])?\s{0,8}[=:]\s{0,8})(?P<q_open>\\?(?P<q_mark>[\x22'`]))"
            r"(?P<q_val>(?:(?!\\?(?P=q_mark))\S){8,4096}+)(?=(?P=q_open))",
            rf"(?=[Xx]){_KEY_BOUNDARY}(?P<hdr_key>(?i:X-API-KEY))"
            r"(?P<hdr_sep>\s{0,8}:\s{0,8})(?P<hdr_val>[^\s\x22'`]{8,256})",
            rf"(?=[Aa]){_KEY_BOUNDARY}(?P<basic_prefix>(?i:Authorization)\s{{0,8}}[=:]\s{{0,8}}"
            r"(?i:Basic)\s{1,8})(?P<basic_val>[A-Za-z0-9+/_\-]{8,512}={0,2})",
            r"(?P<proxy_prefix>https?://[^/\s]{1,253}/)"
            r"(?P<proxy_token>[A-Za-z0-9_\-]{43})(?=[/?\\\s\x22'`]|$)",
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
# A written control character or line break: a line break, a tab, a no-break space or another one.
# An escape of a printable character, such as \u0026, is a part of the value. The match starts at
# the last backslash.
_BREAK_NAME = r"(?:[nrtbf]|(?:x|u00|U000000)(?:[01][0-9a-fA-F]|85|[aA]0)|u202[89])"
_WRITTEN_BREAK = re.compile(rf"\\{_BREAK_NAME}")
# The written breaks at the start of a value, as in ``password:\n`` before the next line.
_LEADING_BREAKS = re.compile(rf"(?:\\++{_BREAK_NAME})*+")
# The name and the separator of an assignment that starts a line, as ``PORT=`` or ``name:``.
_LINE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]{0,63}+[=:]")
# What can stand in a variable name before the key name, as ``DB_`` in ``DB_PASSWORD``.
_NAME_PREFIX = re.compile(r"[A-Za-z0-9_.\-]*+")
# How far into a line the separator of its assignment can stand.
_LINE_NAME_REACH = 64
# A run of letters and digits as long as a key id or a token. A variable name rarely holds one.
_TOKEN_RUN = re.compile(r"[A-Za-z0-9]{16,}+")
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
    rf"(?=(?i:[pstax])){_KEY_BOUNDARY}(?i:{_KV_KEY_NAMES}|X-API-KEY|Authorization)(?:\\?[\x22'`])?\s{{0,8}}[=:]"
)
_NEXT_KEY_REACH = 16
# The key forms that a pattern reads inside an unquoted value. Such a value holds no white space and
# no quote, so only a name with its separator counts. _NEXT_KEY is wider: it also holds forms that no
# pattern reads there, such as an Authorization header without Basic.
_READ_KEY = re.compile(
    rf"(?=(?i:[pstax])){_KEY_BOUNDARY}(?:(?i:{_KV_KEY_NAMES})[=:]|(?i:X-API-KEY):)"
)
# A redaction that punctuation follows. The gate keeps such a value, so that the scan reads a next
# key name in it. _drop_behind_masks then hides the rest of the value.
_REDACTED_HEAD = re.compile(rf"(?:{re.escape(REDACTED)})++(?:\Z|[.,;&\\])")
# How far behind the bound of a value the scrub looks for a written break. A longer tail is hidden
# whole, so that the work stays linear.
_TAIL_REACH = 1024
# The separator of a key or header name, an opening quote and the marks that start a value.
_VALUE_SEP = r"(?:\\?[\x22'`])?\s{0,8}[=:]\s{0,8}"
_OPEN_QUOTE = r"\\?[\x22'`]"
_MARKS = rf"(?:{re.escape(REDACTED)})++"
_MASKED_VALUE = re.compile(
    rf"(?=(?i:[pstax])){_KEY_BOUNDARY}(?P<name>(?i:{_KV_KEY_NAMES}|X-API-KEY|Authorization))"
    rf"{_VALUE_SEP}(?P<open>{_OPEN_QUOTE})?{_LEADING_BREAKS.pattern}(?P<mark>{_MARKS})"
)
# A next name ends the text behind a mark. Each match of _MASKED_VALUE is such a name too, so no
# character is read for two marks.
_NEXT_NAME = (
    rf"(?=(?i:[pstax])){_KEY_BOUNDARY}(?:(?i:{_KV_KEY_NAMES})(?:{_OPEN_QUOTE})?\s{{0,8}}[=:]"
    rf"|(?i:X-API-KEY)(?:{_OPEN_QUOTE})?\s{{0,8}}:"
    r"|(?i:Authorization)\s{0,8}[=:]\s{0,8}(?i:Basic)"
    rf"|(?i:X-API-KEY|Authorization){_VALUE_SEP}(?:{_OPEN_QUOTE})?{_LEADING_BREAKS.pattern}{_MARKS})"
)
_NEXT_NAME_AT = re.compile(_NEXT_NAME)
# The text behind a mark in a quoted or upper-case value, and in another unquoted value, which a
# bracket ends.
_WIDE_REST = re.compile(rf"(?:(?!{_NEXT_NAME})[^\s\x22'`])*+")
_NARROW_REST = re.compile(rf"(?:(?!{_NEXT_NAME})[^\s\x22'`()\[\]{{}}<>])*+")
# The start of a further name behind a separator, such as "client_" in "&client_secret=". It stays,
# so that the mark does not touch the name and a second pass reads the same text.
_NAME_START = re.compile(r"(?<=[^A-Za-z0-9_\-*])[A-Za-z_\-]{0,32}+\Z")
# Further assignments, as a URL query has them, each with a value too short to be a secret.
_SHORT_ASSIGNMENTS = re.compile(
    rf"(?:[&;,][A-Za-z_\-]{{1,32}}+=[^&=;,.\\]{{0,{_MIN_SHORT_LEN - 1}}}+)++"
)
# A URL user in front of a password. The "@host" behind a masked password is no part of it.
_URL_USER = re.compile(r"://[^:@/\s]{1,128}:\Z")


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


def _unquoted_secret_length(m: re.Match[str], key_form: str, value: str, offset: int) -> int:
    """The gate of a KEY=value match. key_form is ``kv`` (upper-case key) or ``kvi``. value is the
    matched value, or the part of it that starts at offset."""
    if _REDACTED_HEAD.match(value) or _is_file_path(value):
        return 0
    if len(value) >= _MIN_GATED_LEN and (
        _character_class_count(value) >= 3 if key_form == "kv" else _has_upper_lower_digit(value)
    ):
        return len(value)
    if _CUT_AT_BRACKET.match(m.string, m.start(f"{key_form}_val") + offset + len(value)):
        return 0
    if length := _alnum_secret_length(value):
        return length
    if "=" in m[f"{key_form}_sep"]:
        return _short_value_length(value, _looks_random)
    length = _short_value_length(value, _looks_random_after_colon)
    return length if length < _MIN_GATED_LEN else 0


def _is_secret_like(text: str) -> bool:
    """True for 8 or more characters that look random, or that hold a long run with 4 digits. A
    file path is not."""
    text = text.rstrip("\\").replace(REDACTED, "")
    if len(text) < _MIN_SHORT_LEN or _is_file_path(text):
        return False
    return _looks_random(text) or any(
        sum(map(str.isdigit, run)) >= 4 for run in _TOKEN_RUN.findall(text)
    )


def _can_go_on(line: str) -> bool:
    """True when the text of a line behind a written break can be a part of the secret before it.

    It can when the line, the name of its assignment or its value looks like a secret. A line with
    a key that a pattern reads cannot, because the scan reads it."""
    if key := _READ_KEY.search(line, 0, _LINE_NAME_REACH):
        before = line[: key.start()]
        if _NAME_PREFIX.fullmatch(before) and not _is_secret_like(before):
            return False
    if name := _LINE_NAME.match(line):
        return _is_secret_like(name[0][:-1]) or _is_secret_like(line[name.end() :])
    return _is_secret_like(line)


def _run_end(run: re.Pattern[str], text: str, start: int, stop: int) -> int:
    """Where the run that *run* matches at *start* ends, at *stop* at the latest."""
    found = run.match(text, start, stop)
    return found.end() if found else start


def _line_end(value: str) -> int:
    """Where a written control character ends an unquoted value, or 0 when the value stays whole.

    A real line break ends such a value, so a written one does too. Breaks at the start of the
    value do not end it. The value stays whole when a line behind the break can be a part of the
    secret."""
    if not (found := _WRITTEN_BREAK.search(value, _run_end(_LEADING_BREAKS, value, 0, len(value)))):
        return 0
    if any(map(_can_go_on, _WRITTEN_BREAK.split(value[found.end() :]))):
        return 0
    return len(value[: found.start()].rstrip("\\"))


def _unquoted_or_header_length(m: re.Match[str], group: str, value: str, offset: int) -> int:
    if group == "hdr_val":
        return _header_secret_length(value)
    return _unquoted_secret_length(m, group.removesuffix("_val"), value, offset)


def _line_secret_length(m: re.Match[str], group: str) -> int:
    """How far an unquoted or header value is hidden. The gate reads the whole value. The hidden part
    stops before an end that a later pattern needs, such as the start of a key block header."""
    return min(_gated_line_length(m, group), _length_before_kept_end(m[group]))


def _gated_line_length(m: re.Match[str], group: str) -> int:
    """The gate of an unquoted or header value. A written control character ends the value, and the
    breaks at its start are no part of it. The first line is hidden when the whole value or that
    line passes the gate. A file path on the first line stays, and so does a value of breaks."""
    value = m[group]
    lead = _run_end(_LEADING_BREAKS, value, 0, len(value))
    if lead and not value[lead:].replace(REDACTED, "").strip("\\"):
        return 0
    whole = _unquoted_or_header_length(m, group, value, 0)
    if whole <= lead:
        whole = 0
    if end := _line_end(value):
        line = value[lead:end]
        if _is_file_path(line):
            return 0
        if whole:
            return min(whole, end)
        length = _unquoted_or_header_length(m, group, line, lead)
        return lead + length if length else 0
    if whole or not lead:
        return whole
    length = _unquoted_or_header_length(m, group, value[lead:], lead)
    return lead + length if length else 0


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
        case "kv_val" | "kvi_val" | "hdr_val":
            return _line_secret_length(m, group)
        case "q_val":
            secret = _is_quoted_secret(m["q_key"], value)
        case "basic_val":
            secret = _decodes_to_user_and_password(value)
        case _:
            secret = _character_class_count(value) >= 3
    return len(value) if secret else 0


def _before_next_key(m: re.Match[str], start: int, length: int) -> int:
    """*length*, or less when the hidden part ends in the name of the next assignment. A value
    with no space before that name would take the name with it, and its value would stay. A
    backslash at the end escapes the quote behind the name, as in encoded JSON."""
    end = start + len(m.string[start : start + length].rstrip("\\"))
    for found in _NEXT_KEY.finditer(m.string, start, end + _NEXT_KEY_REACH):
        if found.start() < end <= found.end():
            return found.start() - start
    return length


def _long_value_end(m: re.Match[str], start: int, end: int, tail: re.Pattern[str]) -> int:
    """Where the hidden part ends for a value that goes on behind the bound of its pattern."""
    reach = end + _TAIL_REACH
    if (stop := _run_end(tail, m.string, end, reach)) == reach:
        stop = _run_end(tail, m.string, stop, len(m.string))
        length = _length_before_kept_end(m.string[start:stop])
    else:
        whole = m.string[start:stop]
        length = _line_end(whole) or _length_before_kept_end(whole)
    return start + _before_next_key(m, start, length)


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
                # A value at the upper bound of its pattern can go on. The name of a next
                # assignment counts at the real end of the value, not at the bound.
                if length == _MAX_UNQUOTED_LEN:
                    length = _long_value_end(m, start, start + length, _TAILS[group]) - start
                else:
                    length = _before_next_key(m, start, length)
                # Written breaks alone are no secret, so they are never replaced.
                stop = start + length
                if _run_end(_LEADING_BREAKS, m.string, start, stop) == stop:
                    length = 0
            if not length:
                return kept, start
            end = start + length
            # Written breaks at the start of an unquoted value stay, as real line breaks do.
            if group in _TAILS and (lead := _run_end(_LEADING_BREAKS, m.string, start, end)) < end:
                kept, start = kept + m.string[start:lead], lead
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


def _length_behind_mask(m: re.Match[str]) -> int:
    """How much of the text behind a mark in a value belongs to that value. Punctuation at its end
    stays, and so does text behind white space, a written line break or a next name."""
    text, end = m.string, m.end()
    mark, name = m.start("mark"), m["name"]
    if text.startswith("@", end) and _URL_USER.search(text, max(0, mark - 132), mark):
        return 0
    wide = m["open"] or name.isupper() or name.upper() == "X-API-KEY"
    rest = (_WIDE_REST if wide else _NARROW_REST).match(text, end)
    part = rest[0] if rest else ""
    if _NEXT_NAME_AT.match(text, end + len(part)):
        part = _NAME_START.sub("", part)
    if cut := _line_end(REDACTED + part):
        part = part[: cut - len(REDACTED)]
    part = part.rstrip(",;:.&\\")
    if _SHORT_ASSIGNMENTS.fullmatch(part) or not any(map(str.isalnum, part.replace(REDACTED, ""))):
        return 0
    return len(part)


def _drop_behind_masks(text: str) -> str:
    """Remove the text that a value holds behind a mark. The value is one secret, so a mark over its
    first part must not keep the rest."""
    parts: list[str] = []
    done = 0
    while m := _MASKED_VALUE.search(text, done):
        parts.append(text[done : m.end()])
        done = m.end() + _length_behind_mask(m)
    parts.append(text[done:])
    return "".join(parts)


def _hide_url_password(m: re.Match[str]) -> str:
    return f"{m[1] or m[2]}{REDACTED}{'@' if m[0].endswith('@') else ''}"


def scrub_secret_shapes(text: str) -> str:
    """Mask non-prefix credential shapes: dotted-hex keys, JWTs, AWS AKIA and ASIA key ids, PEM
    and PGP private key blocks, URL userinfo passwords, KEY=value secrets (any key case, also quoted and JSON
    forms), ``X-API-Key`` values, ``Authorization: Basic`` credentials, proxy-token URL segments
    and vendor token prefixes.

    Behind a mark that starts the value of a key or header name, the rest of that value is hidden
    too.

    A written escape such as ``\\n``, a percent-encoded byte and a terminal color code are a
    border. A secret behind it is found. An unquoted value ends at a written control character.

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
    - The part of a PEM private key body beyond 4096 characters, and of a PGP block beyond 16384.
    - A PGP header with no footer and no line break behind it. A block with no footer also ends at
      a double quote.
    - A token behind ``Bearer\\u00a0``, ``Bearer\\x0b`` or ``Bearer\\u0020``.
    - A secret that the text states without a key name, when it has no known shape.
    - Text behind ``, ; &`` or a backslash that follows a token or a key block without a key name.
    - Behind a dot of a token without a key name, a part under 16 characters and all parts behind
      it. A ``ghs_`` token takes every part, and a ``glpat-`` token stops at a part without a digit.
    - Text before a token in a value, when only the token holds the digit that the value needs.
    - A URL password over 256 characters that starts as a port does, with ``,`` or ``;`` behind it,
      one with a double quote behind its first 256 characters, and the start of one that holds a
      key name with its value.
    - The text behind a written line break or tab in an unquoted value, when it does not look like
      a secret.
    - A secret behind an octal escape such as ``\\012``, behind a byte that is percent-encoded two
      times, or behind a terminal code that ends in another letter than ``m`` or ``K``.

    The scrub can also hide normal text. For example, it hides the value in
    ``next_token=page2&limit=100``, and ``,status=accepted`` joined to a masked value.
    """
    if not text:
        return text
    masked = _scan_shapes(_scan_tokens(text, _VENDOR_TOKEN_PATTERN))
    if "://" in masked:
        masked = _URL_LEFT.sub(_hide_url_password, masked)
    return _drop_behind_masks(masked) if REDACTED in masked else masked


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
