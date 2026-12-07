"""The invariants an operation enforces itself, whatever the gateway already checked."""

from __future__ import annotations

from enum import StrEnum

from .envelope import MemoryActor, MemoryAdminError


class Policy(StrEnum):
    ANY = "any"
    READ_ALL = "read_all"
    ADMIN = "admin"
    MASTER_ADMIN = "master_admin"


def enforce(policy: Policy, actor: MemoryActor) -> None:
    """Raise 403 unless *actor* satisfies *policy*; the admin policies also refuse any read-only or
    impersonating actor, so a forgotten gateway guard cannot turn into a write."""
    if policy is Policy.READ_ALL and not actor.can_read_all:
        raise MemoryAdminError(403, "Admin or auditor role required")
    if policy is Policy.ADMIN and not (
        actor.role in ("master_admin", "org_admin")
        and not actor.read_only
        and not actor.impersonating
    ):
        raise MemoryAdminError(403, "Admin role required")
    if policy is Policy.MASTER_ADMIN and not (
        actor.is_master_admin and not actor.read_only and not actor.impersonating
    ):
        raise MemoryAdminError(403, "Master admin role required")
