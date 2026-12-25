"""The switches of the linked keys, resolved once for a scope that answers about many projects.

A project without a nearer setting has the state of its linked directory. So a linked key that gets
its state under ``linked_deep.state_with_links`` in the ON or OFF set makes the usual search for the
nearest parent folder give the answer of the rule for each project. The scope stays two sets.

The work grows with the size of the links plus the size of the settings, not with their product.
Each request resolves the recall switches, so no step here may scan all links or all settings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Set as AbstractSet
from typing import Any, TypeVar

from .project_scope import _NO_PROJECT, ProjectInjectScope, path_segments

_Keys = TypeVar("_Keys", bound=AbstractSet[str])
# One level for each folder. The key None of a level holds the setting of that folder.
_Folders = dict[str | None, Any]


def _folder_settings(enabled: AbstractSet[str], disabled: AbstractSet[str]) -> _Folders:
    """The path settings by their folders. OFF is written last, so it wins when two settings name
    one folder. A git key is no folder."""
    folders: _Folders = {}
    for keys, state in ((enabled, True), (disabled, False)):
        for key in keys:
            if not key.startswith("git:"):
                level = folders
                for part in path_segments(key):
                    level = level.setdefault(part, {})
                level[None] = state
    return folders


def switch_reader(
    enabled: AbstractSet[str], disabled: AbstractSet[str]
) -> Callable[[str, bool], tuple[bool, bool]]:
    """A reader for many keys against one scope. A call costs the depth of its key, whatever the
    number of settings. It gives the state of the key by the settings alone, as
    ``project_scope.tri_state_for_project`` does, and whether a setting names the key itself. The
    second argument of a call is the state of a key that no setting covers."""
    folders = _folder_settings(enabled, disabled)

    def read(key: str, default: bool) -> tuple[bool, bool]:
        if key.startswith("git:"):
            if key in disabled or key in enabled:
                return key not in disabled, True
            return default, False
        level, state = folders, folders.get(None, default)
        for part in path_segments(key):
            if (below := level.get(part)) is None:
                return state, False
            level, state = below, below.get(None, state)
        return state, None in level

    return read


def excluded_projects(scope: ProjectInjectScope, names: Iterable[str | None]) -> list[str]:
    """The *names* for which ``scope.is_excluded`` is true. The settings are read one time,
    whatever the number of names."""
    read = switch_reader(scope.explicit_on, scope.explicit_off)
    return [
        name
        for name in names
        if name is not None and name != _NO_PROJECT and not read(name, True)[0]
    ]


def resolve_linked_sets(
    links: Mapping[str, str], enabled: _Keys, disabled: _Keys, *, root_default: bool
) -> tuple[_Keys | set[str], _Keys | set[str]]:
    """The explicit ON and OFF keys of one user, plus each linked key without a setting of its own
    in the set of its state. *root_default* is the state of a key that no setting names."""
    if not disabled or not links:
        return enabled, disabled
    read = switch_reader(enabled, disabled)
    # A group is a link target with each key that links to it. Its target closes the group when one
    # of these keys is off.
    closed = {
        target
        for key, target in links.items()
        if not (read(key, True)[0] and read(target, True)[0])
    }
    linked: dict[str | tuple[str, ...], str] = {}
    for key in (*links, *(target for target in links.values() if target.startswith("git:"))):
        # Of two link keys for one folder, the rule takes the first as the linked directory.
        linked.setdefault(key if key.startswith("git:") else tuple(path_segments(key)), key)
    on, off = set(enabled), set(disabled)
    for key in linked.values():
        state, own = read(key, root_default)
        if not own:
            (on if state and (links.get(key) or key) not in closed else off).add(key)
    return on, off
