"""The gateway's write surface for memory's identity mirror.

The gateway pushes raw consent and scope inputs; memory derives its own verdicts from them.
Every writer takes the CALLER's session, so a push commits or rolls back with the gateway
write it mirrors. Memory reads the mirror itself and exports no read here.
"""

from __future__ import annotations

from ..repositories.principals import (
    delete_org as delete_principal_org,
    delete_principal,
    prune_orphans as prune_principals,
    upsert_org as upsert_principal_org,
    upsert_principal,
)
from ..shared.principal import OrgSnapshot, PrincipalSnapshot, ProjectStateSnapshot

__all__: list[str] = [
    "OrgSnapshot",
    "PrincipalSnapshot",
    "ProjectStateSnapshot",
    "delete_principal",
    "delete_principal_org",
    "prune_principals",
    "upsert_principal",
    "upsert_principal_org",
]
