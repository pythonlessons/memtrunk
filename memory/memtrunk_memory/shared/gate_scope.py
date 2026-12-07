"""Which directories the local engine may consolidate.

A gate on a path covers every project below it, and a digest sends the turns of a session to the
summarizer host. So the local engine opens the Deep gate only for a project directory. It never
opens it for the file system root, for the home directory, or for a parent of the home directory,
because one such gate would cover every project below it. A folder that holds many projects is
too broad as well: a directory directly under the root, a shared temporary folder and a mount
root. A project inside such a folder is allowed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

REFUSED_HOME: Final = "consolidation needs a project directory below the home directory"
REFUSED_OUTSIDE: Final = "the project lies outside the working directory of the server"
REFUSED_BROAD: Final = (
    "a gate on a directory covers every project below it, so start the client in the directory "
    "of one project"
)
REFUSED_NAME: Final = "the project name is not a valid path"
_SHARED_FOLDERS: Final = frozenset({("private", "tmp"), ("var", "tmp"), ("private", "var", "tmp")})
_MOUNT_PARENTS: Final = frozenset({"volumes", "mnt", "media"})


def _too_broad(path: Path) -> bool:
    """True for a directory directly under the root, a shared temporary folder or a mount root."""
    below_root = tuple(part.casefold() for part in path.parts[1:])
    return (
        len(below_root) <= 1
        or below_root in _SHARED_FOLDERS
        or (len(below_root) == 2 and below_root[0] in _MOUNT_PARENTS)
    )


def _same(path: Path, other: Path) -> bool:
    """True when both paths name one place. It compares the file identity when both exist, so a
    symlink or the case of a name on a case-insensitive file system does not hide a match."""
    if path == other or path.parts == other.parts:
        return True
    try:
        return os.path.samefile(path, other)
    except OSError:
        return tuple(p.casefold() for p in path.parts) == tuple(p.casefold() for p in other.parts)


def gate_refusal(project: str, *, under: Path | None = None) -> str | None:
    """The reason why the local engine must not open the gate for *project*, or None when it may.
    The path is resolved first, so a trailing slash, ``..`` and a symlink change nothing. With
    *under*, the project must equal that directory or lie below it."""
    if not project.strip():
        return REFUSED_HOME
    try:
        path = Path(project).expanduser().resolve()
        home = Path.home().resolve()
    except (OSError, ValueError):
        return REFUSED_NAME
    if any(_same(path, broad) for broad in (home, *home.parents)):
        return REFUSED_HOME
    if _too_broad(path):
        return REFUSED_BROAD
    if under is not None:
        root = under.resolve()
        if not any(_same(candidate, root) for candidate in (path, *path.parents)):
            return REFUSED_OUTSIDE
    return None
