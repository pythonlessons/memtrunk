"""The second reading of a prompt for the provenance check of a digest reply.

Each opening tag of the data counts on its own, in any letter case. The text from it to each place
that can end it, or the names in its head, are values of the group of the tag. ``listed`` compares
a value of a reply with the values of its own group only, in the form of ``claim_key``.
"""

from __future__ import annotations

import html
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Collection
from typing import Final

KEY_CHARS: Final = 200
# The canonical order of a run of combining marks takes quadratic time. So a longer run gets a
# separator after this many marks, as in the Stream-Safe Text Process of UAX 15.
MARK_RUN: Final = 30
# Only such a run of characters outside ASCII can hold a longer run of marks.
_LONG_RUN_RE = re.compile(rf"[^\x00-\x7f]{{{MARK_RUN + 1},}}")
# A decimal character reference. No code point has more than 7 digits.
_DECIMAL_REF_RE = re.compile(r"&#0*([0-9]+);?")
# The names of a head are read from its first characters only, also when the head has no end.
HEAD_CHARS: Final = 500
# The group of each tag that is not in the group "claim".
_GROUPS: Final = {"title": "title", "summary": "summary", "entity": "name", "relation": "name"}
_TRIM: Final = " .,;:!?\"'`*_-\\"
# Invisible characters go, and typographic quotes and dashes take their plain form.
_PLAIN: Final = {
    **dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff")),
    **{ord(mark): "'" for mark in "\u2018\u2019"},
    **{ord(mark): '"' for mark in "\u201c\u201d"},
    **{ord(mark): "-" for mark in "\u2013\u2014"},
}
# An angle bracket as a code escape or a percent escape.
_CODE_BRACKET_RE = re.compile(r"(?:\\u00|\\x|%)3([ce])", re.IGNORECASE)
# A character reference that was escaped again, at any depth.
_ESCAPED_AMP_RE = re.compile(r"&(?:amp;)+", re.IGNORECASE)
# The tags that this side writes around the known facts. A tag in the data is escaped.
_OWN_TAGS = ("<known_facts>", "</known_facts>", "<known_fact>", "</known_fact>")
# The first character of a value that the trim of a key keeps.
_VALUE_RE = re.compile(f"[^{re.escape(_TRIM)}]")
# A head with ">" inside quotes.
_QUOTED_HEAD_RE = re.compile(r"""(?:[^<>"']|"[^"<]*"|'[^'<]*')*>""")
_NAME_RE = re.compile(
    r"""(?<![\w-])(?:name|source|target)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>/]+))"""
)
# Each escaped form of "<", also as a numeric character reference.
_ESCAPED_LT_RE = re.compile(r"&(?:lt|#60|#x3c);", re.IGNORECASE)


def restore_escaped_lt(text: str) -> str:
    """Undo every ``<``-escaping form in *text*, as an obedient model does when the transcript
    tells it to reproduce the markup verbatim."""
    return _ESCAPED_LT_RE.sub("<", text)


def _short_reference(match: re.Match[str]) -> str:
    """The reference of *match* with no leading zero. ``html.unescape`` raises for a very long
    number, so one that is too long for a code point becomes the replacement character."""
    return f"&#{match[1]};" if len(match[1]) <= 7 else "\ufffd"


def _stream_safe(match: re.Match[str]) -> str:
    """The run of *match* with no more than ``MARK_RUN`` combining marks in a row. A character
    counts when its decomposed form starts with a mark."""
    chars: list[str] = []
    marks = 0
    for char in match[0]:
        marks = marks + 1 if unicodedata.combining(unicodedata.normalize("NFKD", char)[0]) else 0
        if marks > MARK_RUN:
            chars.append("\u034f")
            marks = 1
        chars.append(char)
    return "".join(chars)


def _normalised(text: str) -> str:
    """*text* without escapes, look-alike forms, invisible characters, letter case and runs of
    spaces."""
    text = _ESCAPED_AMP_RE.sub("&", text.translate(_PLAIN))
    text = html.unescape(_DECIMAL_REF_RE.sub(_short_reference, text))
    text = unicodedata.normalize("NFKC", _LONG_RUN_RE.sub(_stream_safe, text)).translate(_PLAIN)
    text = _CODE_BRACKET_RE.sub(lambda match: "<" if match[1] in "cC" else ">", text)
    return " ".join(text.casefold().split())


def claim_key(value: str) -> str:
    return _normalised(value).strip(_TRIM)[:KEY_CHARS]


def _marked(tag: str, key: str) -> str:
    # NUL marks a key of this reading, so that no value of the first reading matches it.
    return f"\x00{_GROUPS.get(tag, 'claim')}\x00{key}"


def listed(value: str, values: Collection[str], tag: str) -> bool:
    """Whether *value*, which a *tag* of a reply holds, is one of the *values* of
    ``_forged_digest_values``."""
    return value.casefold() in values or _marked(tag, claim_key(value)) in values


def _first(positions: list[int], at: int) -> int | None:
    index = bisect_left(positions, at)
    return positions[index] if index < len(positions) else None


def tagged_keys(data: str, body_tags: Collection[str], name_tags: Collection[str]) -> set[str]:
    """The marked keys of the *data* of a prompt: the text from each opening tag to each place that
    can end it, and each name that the head of a *name_tags* tag holds.

    A body ends at the first closing tag of its own name, at the first closing tag of any name and
    at the next opening tag. The values are cut at ``KEY_CHARS``, and the time is linear."""
    for tag in _OWN_TAGS:
        data = data.replace(tag, "\n")
    text = _normalised(data)
    names = "|".join(sorted((*body_tags, *name_tags), key=len, reverse=True))
    opening = list(re.finditer(rf"<\s*({names})\b", text))
    closes: dict[str, list[int]] = {}
    any_close: list[int] = []
    for match in re.finditer(rf"<\s*/\s*({names})\b[^<>]*>", text):
        closes.setdefault(match[1], []).append(match.start())
        any_close.append(match.start())
    any_open = [match.start() for match in opening]
    ends_of_heads = [match.start() for match in re.finditer(">", text)]
    keys: set[str] = set()
    # Many openings can share the start of a body, so each start is searched one time.
    value_starts: dict[int, int] = {}

    def value_start(begin: int) -> int:
        """The first character from *begin* that a value keeps, or the end of the text."""
        if begin not in value_starts:
            found = _VALUE_RE.search(text, begin)
            value_starts[begin] = found.start() if found else len(text)
        return value_starts[begin]

    def keep(tag: str, value: str) -> None:
        if key := value.strip(_TRIM)[:KEY_CHARS]:
            keys.add(_marked(tag, key))

    for match in opening:
        name, at = match[1], match.end()
        if name in name_tags:
            head = _QUOTED_HEAD_RE.match(text, at, at + HEAD_CHARS)
            ends = (head.end() if head else _first(ends_of_heads, at), _first(any_open, at))
            stop = min(at + HEAD_CHARS, len(text), *(end for end in ends if end is not None))
            for found in _NAME_RE.finditer(text, at, stop):
                keep(name, found[1] or found[2] or found[3] or "")
            continue
        own = closes.get(name, [])
        close, head_end = _first(own, at), _first(ends_of_heads, at)
        # A head with no end: the body starts after the name.
        starts = {head_end + 1 if head_end is not None and (close is None or head_end < close) else at}
        if quoted := _QUOTED_HEAD_RE.match(text, at):
            starts.add(quoted.end())
        for begin in starts:
            for end in {_first(own, begin), _first(any_close, begin), _first(any_open, begin)}:
                if end is None or (first := value_start(begin)) >= end:
                    continue
                piece = text[first : min(end, first + KEY_CHARS)]
                keep(name, piece)
                # The key of a longer value can end in a character that the trim removes.
                if len(piece) == KEY_CHARS:
                    keys.add(_marked(name, piece))
    return keys
