"""The recall switch of the linked keys, resolved once when a scope loads.

A project without a nearer setting has the state of its linked directory. So a linked key that gets
its state under ``linked_deep.state_with_links`` in the ON or OFF set makes the usual search for the
nearest parent folder give the answer of the rule for each project. The scope stays two sets.
"""

from __future__ import annotations

from collections.abc import Mapping, Set as AbstractSet

from .linked_deep import state_with_links


def resolve_linked_inject(
    links: Mapping[str, str], enabled: AbstractSet[str], disabled: AbstractSet[str]
) -> tuple[AbstractSet[str], AbstractSet[str]]:
    """The explicit ON and OFF keys of one user, plus each linked key without a setting of its own
    in the set of its state. The default of recall is on."""
    if not disabled or not links:
        return enabled, disabled
    on, off = set(enabled), set(disabled)
    for key in {*links, *links.values()} - enabled - disabled:
        runs = state_with_links(key, enabled, disabled, links=links, root_default=True)
        (on if runs else off).add(key)
    return on, off
