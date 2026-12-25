"""The home folder at the start of a path, which holds the name of an account."""

from __future__ import annotations

import re

# One word of a folder name. A dot or an apostrophe counts only inside the name.
_WORD = r"""(?:[^\s/\\:*?"<>|,;()\[\]{}`'=&#.]|[.'](?=\w))++"""
# A path starts here. A slash after a host name or after another folder starts no path.
_START = r"(?:(?<![\w.~#/-])|(?<=file://))"
# A Windows name can hold spaces. It counts as one name before the next separator, or before the
# quote that closes a path in quotes.
_HOME = re.compile(
    rf"""
    (?:(?<=(?P<quote>["'`])))?
    (?:
        (?: (?:(?<=file://)/)?(?<![A-Za-z0-9_])[A-Za-z]:(?:\\++|/++)(?i:users)
          | {_START}(?:/mnt/[A-Za-z]/(?i:users)|/[A-Za-z]/Users)
        )
        (?P<sep>\\++|/++)
        (?P<windows>{_WORD}(?:[ ]{_WORD}){{1,3}}(?=(?P=sep)|(?(quote)(?P=quote)|(?!)))|{_WORD})
      | {_START}/(?:home|Users)/++(?P<unix>{_WORD})
    )
    """,
    re.VERBOSE,
)
# Folders below these roots that belong to no person.
_NO_PERSON = frozenset({"shared", "public", "default", "all users"})
_HINT = re.compile("home|users", re.IGNORECASE)


def _home(match: re.Match[str]) -> str:
    name = match["windows"] or match["unix"]
    return match[0] if name.lower() in _NO_PERSON else "~"


def shorten_home(text: str) -> str:
    """*text* with ``~`` in place of each home folder at the start of a path."""
    return _HOME.sub(_home, text) if _HINT.search(text) else text
