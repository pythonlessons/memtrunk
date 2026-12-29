"""Quoted password assignments, and the value gates that decide what a secret is. Stdlib-only.

A closing quote ends a password value only when the rest of its line is complete fields.
Punctuation alone never ends a value. This module imports nothing from text_scrub, which imports it.
"""

from __future__ import annotations

import functools
import re

REDACTED = "***redacted***"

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
# The left border of a key or header name. An underscore can precede a name.
_KEY_BOUNDARY = rf"(?:(?<![A-Za-z0-9])|{_AFTER_ESCAPE})"
# The separator of a key or header name, with the quote that can close the name.
_VALUE_SEP = r"(?:\\?[\x22'`])?\s{0,8}[=:]\s{0,8}"

_MIN_SHORT_LEN = 8
_MIN_GATED_LEN = 16
_WEAK_SYMBOLS = "_-./:,"
# A run of 20 or more letters and digits that ends the value, or ends before plain punctuation.
_ALNUM_RUN = re.compile(r"[A-Za-z0-9]{20,}+(?=\Z|[;,&\\]|\.(?![A-Za-z0-9]))")
_PLACEHOLDER = re.compile(
    r"\$\{?(?:[A-Z_][A-Z0-9_]*|[a-z_][a-z0-9_]*)\}?"
    r"|%[A-Z_][A-Z0-9_]*%"
    r"|<(?:[A-Z0-9_\-]+|[a-z0-9_\-]+)>"
)
# A file path is no secret. It starts at the home, at the working directory or at a common root, and
# it holds path characters only. Punctuation and a written escape can follow it. Base64 that starts
# with "/" starts with none of these roots.
_FILE_PATH = re.compile(
    r"(?:~|\.\.?|/(?:home|Users|etc|var|opt|root|run|usr|tmp|mnt|app))"
    r"/[\w.\-/~@+]*+[;,:&)\]}]*+(?:\\[nrt])*+\\?"
)

_MAX_VALUE_LEN = 4096
# How far behind a log cap the pass reads: one value and its escaped triple closing quote.
LOOKAHEAD = _MAX_VALUE_LEN + 6
# The pass tries this many closing quotes. When none of them ends the value, the value is hidden.
_MAX_CLOSERS = 16
_ASSIGNMENT = re.compile(
    rf"(?=[Pp]){_KEY_BOUNDARY}(?P<key>(?i:password)){_VALUE_SEP}"
    r"(?P<open>(?P<quote>(?P<encoded>\\)?[\x22'])(?:(?P<triple>(?P=quote){2})|(?= )))"
)
# A URL with "user:" at the start of a value, by the triple flag. Only a triple value has lines.
_URL_VALUE = tuple(
    re.compile(rf"{pad}*+[A-Za-z][A-Za-z0-9+.\-]{{0,20}}://[^:@/\s]*+:")
    for pad in (r"[^\S\r\n]", r"\s")
)
_SAFE_URL = re.compile(
    r"(?P<prefix>\s*+[A-Za-z][A-Za-z0-9+.\-]{0,20}://(?:[^:@/\s]{1,128})?:)"
    r"[^@/\s]{1,256}+[^@/\s\x22]*+"
    r"(?P<tail>@[A-Za-z0-9.-]+(?::[0-9]{1,5})?(?:/[A-Za-z0-9._~+%/-]*)?)"
)
_LINE_BREAK = re.compile(r"[\r\n]")
# An escaped character, or a quote.
_QUOTE_OR_ESCAPE = re.compile(r"\\[^\r\n]|([\x22'`])")
# The closing quote of a wrapper, behind brackets and spaces.
_WRAPPER_END = {quote: re.compile(rf"[ \t\]}})]*+{quote}") for quote in "\x22'`"}
# How far before a key name the line is read for a wrapper quote.
_LOOK_BACK = 1024
# A quoted string as a field holds it, with one or three quotes, plain or escaped.
_STRING = "|".join(
    rf"{quote}(?:{escape}[^\r\n]|(?!{quote})[^\r\n])*+{quote}"
    for quote, escape in (
        (re.escape(q), r"\\{3}" if q[0] == "\\" else r"\\")
        for q in ('"""', "'''", '"', "'", "`", r"\"\"\"", r"\'\'\'", r"\"", r"\'")
    )
)
# Separators and brackets, then an optional key and an optional value. A bare value holds no quote.
# The pattern for a URL value, at index True, takes no "@" in it either, so "word@host" is no field.
_FIELD = tuple(
    re.compile(
        rf"(?:\\[nrt]|[^\w\x22'`@\\\r\n])++(?:(?:{_STRING}|[\w.\-]++)[ \t]*+[=:][ \t]*+)?+"
        rf"(?:{_STRING}|[^\s\x22'`{at},;&|()\[\]{{}}]++)?+"
    )
    for at in ("", "@")
)


def _character_class_count(value: str) -> int:
    """How many of {upper, lower, digit, symbol} appear at least once in value."""
    count = sum(any(cls(ch) for ch in value) for cls in (str.isupper, str.islower, str.isdigit))
    return count + any(not ch.isalnum() for ch in value)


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


def _is_file_path(value: str) -> bool:
    return _FILE_PATH.fullmatch(value) is not None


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


def _wrapper(text: str, key: int, value: int) -> str:
    """The quote that the line of the key at *key* opened before the key and did not close before
    *value*, or an empty string. A line that starts over _LOOK_BACK characters back has none."""
    low = max(0, key - _LOOK_BACK)
    start = max(text.rfind("\n", low, key), text.rfind("\r", low, key)) + 1
    if low and not start:
        return ""
    opened, at = "", 0
    for found in _QUOTE_OR_ESCAPE.finditer(text, start, value):
        if not (quote := found[1]):
            continue
        if quote == opened:
            opened = ""
        # A quote behind a letter or a digit, as in it's or 5", opens nothing.
        elif not opened and not text[found.start() - 1 : found.start()].isalnum():
            opened, at = quote, found.start()
    return opened if at < key else ""


def _proves(
    text: str,
    pos: int,
    cut: bool,
    known: dict[tuple[int, bool, str], bool],
    url: bool,
    wrapper: str,
) -> bool:
    """True when the rest of the line from *pos* is complete fields, with at most one closing quote
    of *wrapper*. *known* holds each earlier answer, so all calls together read the text a bounded
    number of times. A *cut* text does not show where its last line ends."""
    seen = []
    while (proven := known.get(state := (pos, url, wrapper))) is None:
        seen.append(state)
        if wrapper and (closed := _WRAPPER_END[wrapper].match(text, pos)):
            pos, wrapper = closed.end(), ""
        elif field := _FIELD[url].match(text, pos):
            pos = field.end()
        else:
            proven = text[pos : pos + 1] in ("\r", "\n") or (pos == len(text) and not cut)
            break
    known.update(dict.fromkeys(seen, proven))
    return proven


@functools.cache
def _closer(open_quote: str, triple: bool) -> re.Pattern[str]:
    """The text up to and with the next quote that can close *open_quote*."""
    quote, escape = re.escape(open_quote), r"\\{3}" if open_quote[0] == "\\" else r"\\"
    body = r"[\s\S]" if triple else r"[^\r\n]"
    return re.compile(rf"(?:{escape}[^\r\n]|(?!{quote}){body})*+{quote}")


def _mask(m: re.Match[str], value: str, url: bool, ambiguous: bool) -> str | None:
    """The text in place of a closed *value*, or None to keep it. *ambiguous* means that an earlier
    quote could also close the value."""
    if ambiguous or REDACTED in value or (url and "@" in value):
        safe = None if m["open"] in value else _SAFE_URL.fullmatch(value)
        return f"{safe['prefix']}{REDACTED}{safe['tail']}" if safe else REDACTED
    hidden = _MIN_SHORT_LEN <= len(value) <= _MAX_VALUE_LEN and _is_quoted_secret(m["key"], value)
    return REDACTED if hidden else None


def _judge(
    m: re.Match[str], text: str, cut: bool, known: dict[tuple[int, bool, str], bool], limit: int
) -> tuple[int, int, str | None]:
    """Where the value of the assignment *m* ends, where the search goes on and the mask."""
    start, triple = m.end(), bool(m["triple"])
    url = _URL_VALUE[triple].match(text, start) is not None
    closer, pos = _closer(m["open"], triple), start
    # The quote that closes the value cannot be the quote of a wrapper around it.
    wrapper = _wrapper(text, m.start(), m.start("open"))
    wrapper = "" if wrapper == m["quote"] else wrapper
    for attempt in range(_MAX_CLOSERS):
        if not (found := closer.match(text, pos)):
            break
        pos = found.end()
        end = pos - len(m["open"])
        # A value over the bound that only one quote can close stays.
        if not (attempt or url) and end - start > _MAX_VALUE_LEN:
            return start, start, None
        if not _proves(text, pos, cut, known, text.find("://", start, end) >= 0, wrapper):
            continue
        # A quote behind the log cap cannot show a safe form of the value.
        if pos > limit and (url or _MIN_SHORT_LEN <= end - start <= _MAX_VALUE_LEN):
            return end, pos, REDACTED
        return end, pos, _mask(m, text[start:end], url, attempt > 0)
    if pos == start and not url:
        return start, start, None
    line_break = None if triple else _LINE_BREAK.search(text, start)
    end = line_break.start() if line_break else len(text)
    return end, end, REDACTED


def scrub_quoted_passwords(text: str, cap: int | None = None) -> str:
    """Mask the values of password assignments in triple quotes, or in quotes with a space behind the
    opening one. With *cap*, return text[:cap] with its masks. A bounded part behind the cap is read
    only as proof."""
    window = text if cap is None else text[: cap + LOOKAHEAD]
    limit = len(window) if cap is None else cap
    cut = len(window) < len(text)
    known: dict[tuple[int, bool, str], bool] = {}
    parts: list[str] = []
    done = pos = 0
    while (m := _ASSIGNMENT.search(window, pos)) and m.end() < limit:
        end, pos, mask = _judge(m, window, cut, known, limit)
        if mask is not None:
            parts += (window[done : m.end()], mask)
            done = end
    parts.append(window[done:limit])
    return "".join(parts)
