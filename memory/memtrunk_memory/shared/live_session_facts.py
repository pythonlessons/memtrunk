"""The facts the gateway hands memory so a ``<live_sessions>`` block can be rendered without
memory reading the gateway's tool-event or workspace tables.

The gateway cannot see memory's per-project scope, so it ships a bounded SUPERSET (the newest
sessions, each with a few project groups and focus candidates) and memory applies its own
scope, the unattributed-capture rule and the sibling cap to those facts. Order carries
meaning: sessions arrive newest-first, groups newest-first, focus candidates most-frequent-first,
and memory takes the first one its scope allows (the first-wins-by-count rule).

The superset is an APPROXIMATION of "scope applied before the caps". Memory can only filter what
it is sent: at most ``MAX_FACT_SESSIONS`` sessions, ``MAX_FACT_GROUPS`` groups per session and
``MAX_FACT_FOCUS`` focus candidates per session. When every candidate in a bucket falls in a
project memory excludes, whatever lies beyond the cap is invisible to it, so a session whose four
newest groups are all excluded projects is dropped even if an older group is in scope, a focus
line can come out empty or be omitted where an uncapped scope-first query would have found a
later in-scope candidate, and a user with more than 24 newer sessions in excluded projects sees
no block. The failure direction is always an omitted block or line, never a leak: scope only
ever narrows what was sent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_FACT_SESSIONS = 24
MAX_FACT_GROUPS = 4
MAX_FACT_FOCUS = 4


@dataclass(frozen=True, slots=True)
class ActivityGroup:
    """One project a session was active in, and when it was last active there."""

    project: str | None
    last_ts: str


@dataclass(frozen=True, slots=True)
class FocusCandidate:
    """One ``(tool, category, subagent_type)`` combination a session used in a project."""

    project: str | None
    tool: str
    category: str | None
    subagent_type: str | None


@dataclass(frozen=True, slots=True)
class WorkspaceFacts:
    """A session's cached workspace, plus the project spellings its scope check reads."""

    workspace_path_raw: str | None
    git_branch: str | None
    repo_identity: str | None
    fallback_project: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class SiblingFacts:
    """Everything memory needs to decide whether, and how, to list one other session of a user.

    ``workspace`` is None when the gateway has no cached workspace row for the session, which is
    a session listed with an unknown workspace, not one suppressed.
    """

    session_id: str
    groups: tuple[ActivityGroup, ...]
    focus: tuple[FocusCandidate, ...] = ()
    workspace: WorkspaceFacts | None = None

    def to_wire(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "groups": [{"project": g.project, "last_ts": g.last_ts} for g in self.groups],
            "focus": [
                {
                    "project": c.project,
                    "tool": c.tool,
                    "category": c.category,
                    "subagent_type": c.subagent_type,
                }
                for c in self.focus
            ],
            "workspace": None
            if self.workspace is None
            else {
                "workspace_path_raw": self.workspace.workspace_path_raw,
                "git_branch": self.workspace.git_branch,
                "repo_identity": self.workspace.repo_identity,
                "fallback_project": self.workspace.fallback_project,
            },
        }

    @classmethod
    def from_wire(cls, data: dict[str, Any]) -> SiblingFacts:
        workspace = data.get("workspace")
        return cls(
            session_id=data["session_id"],
            groups=tuple(ActivityGroup(g["project"], g["last_ts"]) for g in data["groups"]),
            focus=tuple(
                FocusCandidate(c["project"], c["tool"], c["category"], c["subagent_type"])
                for c in data["focus"]
            ),
            workspace=None if workspace is None else WorkspaceFacts(**workspace),
        )
