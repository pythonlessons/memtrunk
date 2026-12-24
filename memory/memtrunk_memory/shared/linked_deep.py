"""The Deep memory switch of a project that has linked keys.

The links of a user map a path key to a git key, so one repository has several project keys. A
switch that a person turned off under one key holds for the other keys. Each gate that decides
about a stored row of a project asks this rule, after the admin forbid.
"""

from __future__ import annotations

from collections.abc import Mapping, Set as AbstractSet

from .project_scope import deep_state_for_project, expand_project_scope, tri_state_for_project


def deep_state_with_links(
    project: str,
    enabled: AbstractSet[str],
    disabled: AbstractSet[str],
    *,
    links: Mapping[str, str],
    root_default: bool = False,
) -> bool:
    """Whether Deep memory is on for *project*. The rule, in this order:

    1. A setting of the key *project* itself wins, on or off.
    2. A linked key that is off by its own setting, or by its nearest parent folder, turns
       *project* off.
    3. Else the nearest parent folder of *project* decides, then the default of the admin.

    A linked key that is on turns nothing on, because a digest costs money.
    """
    if project not in enabled and project not in disabled:
        # With a root default of True, only an explicit off gives False.
        if isinstance(keys := expand_project_scope(links, project), list) and not all(
            tri_state_for_project(key, enabled, disabled, root_default=True)
            for key in keys
            if key != project
        ):
            return False
    return deep_state_for_project(project, enabled, disabled, root_default=root_default)
