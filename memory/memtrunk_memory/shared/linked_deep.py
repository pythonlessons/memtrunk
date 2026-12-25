"""A memory switch of a project that has linked keys: Deep memory and recall.

The links of a user map a path key to a git key, so one repository has several project keys. A
subfolder of a linked directory belongs to the same repository. A switch that a person turned off
under one key holds for the other keys and their subfolders. Each gate of Deep memory that decides
about a stored row of a project asks this rule, after the admin forbid. Recall and the overview ask it
through ``linked_sets.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Set as AbstractSet

from .project_scope import (
    expand_project_scope,
    is_ancestor_or_self,
    path_segments,
    tri_state_for_project,
)


def _depth(key: str) -> int:
    return len(path_segments(key))


def _anchor(project: str, links: Mapping[str, str]) -> str | None:
    """The key through which *project* is linked: a git key itself, else *project* or its nearest
    parent folder that *links* holds. None when nothing links it."""
    if project.startswith("git:"):
        return project
    return max(
        (path for path in links if is_ancestor_or_self(path, project)), key=_depth, default=None
    )


def _has_own_setting(project: str, anchor: str, settings: AbstractSet[str]) -> bool:
    """Whether a setting is at least as near to *project* as *anchor*: of the key itself, or of a
    parent folder at or below *anchor*. A git key has no parent."""
    if project.startswith("git:"):
        return project in settings
    return any(
        _depth(key) >= _depth(anchor) and is_ancestor_or_self(key, project)
        for key in settings
        if not key.startswith("git:")
    )


def state_with_links(
    project: str,
    enabled: AbstractSet[str],
    disabled: AbstractSet[str],
    *,
    links: Mapping[str, str],
    root_default: bool,
) -> bool:
    """Whether a switch is on for *project*. The linked directory of a path key is the key or its
    nearest parent folder that *links* holds. The rule, in this order:

    1. A setting that is at least as near as the linked directory wins, on or off: of *project*
       itself, or of a parent folder at or below the linked directory.
    2. A key that is linked through that directory, and that is off by its own setting or by its
       nearest parent folder, turns *project* off. A setting of a subfolder of such a key does not
       count, because it is not a setting of the repository.
    3. Else the nearest parent folder of *project* decides, then *root_default*.

    A linked key that is on turns nothing on.
    """
    anchor = _anchor(project, links)
    if anchor is not None and not _has_own_setting(project, anchor, enabled | disabled):
        # With a root default of True, only an explicit off gives False.
        if isinstance(keys := expand_project_scope(links, anchor), list) and not all(
            tri_state_for_project(key, enabled, disabled, root_default=True)
            for key in keys
            if key != anchor
        ):
            return False
    return tri_state_for_project(project, enabled, disabled, root_default=root_default)


def deep_state_with_links(
    project: str,
    enabled: AbstractSet[str],
    disabled: AbstractSet[str],
    *,
    links: Mapping[str, str],
    root_default: bool = False,
) -> bool:
    """Whether Deep memory is on for *project* under ``state_with_links``. The default is the
    admin default, and off without one, because a digest costs money."""
    return state_with_links(project, enabled, disabled, links=links, root_default=root_default)
