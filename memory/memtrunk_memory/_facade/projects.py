"""Project sharing and linked sources."""

from __future__ import annotations

from ..repositories.memory_project_share import (
    is_member as project_share_is_member,
    is_org_compatible as project_share_is_org_compatible,
    join as project_share_join,
    leave as project_share_leave,
    list_members as project_share_list_members,
    list_shared_projects_for_user as project_share_list_for_user,
)
from ..repositories.project_memory_sources import (
    add_manual_source as project_source_add_manual,
    get_for_pair as project_source_get_for_pair,
    known_source_keys_by_project,
    list_for_user as project_sources_list_for_user,
    set_recall_enabled as project_source_set_recall_enabled,
    upsert_declaration as upsert_project_source_declaration,
)

__all__: list[str] = [
    "known_source_keys_by_project",
    "project_share_is_member",
    "project_share_is_org_compatible",
    "project_share_join",
    "project_share_leave",
    "project_share_list_for_user",
    "project_share_list_members",
    "project_source_add_manual",
    "project_source_get_for_pair",
    "project_source_set_recall_enabled",
    "project_sources_list_for_user",
    "upsert_project_source_declaration",
]
