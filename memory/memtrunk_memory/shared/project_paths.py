"""The repository root of a hook's project value.

A Claude Code worktree lives under ``<repository>/.claude/worktrees/<name>``. A hook that sends
that path would split the memory of one repository into one project per worktree. The fold
below cuts a worktree path back to the repository root.

This is a copy of the hosted gateway rule. The two must give equal results, so keep them in step.
"""

from __future__ import annotations

import re

_WORKTREE_DIR = "/.claude/worktrees/"
_WORKTREE_SIBLING_RE = re.compile(r"-wt-[^/]+$")
_WORKFLOW_RUN_RE = re.compile(r"^wf_(?=[0-9a-z-]*\d)[0-9a-z-]{6,}$", re.IGNORECASE)
_TEMP_ROOT_RE = re.compile(r"^(?:/private)?/tmp(?:/|$)|^(?:/private)?/var/folders(?:/|$)")
_IMPLAUSIBLE_CHARS_RE = re.compile(r"""[\s"'`$(){}<>|*\\]""")
_CLAUDE_INTERNAL_RE = re.compile(r"(?:^|/)\.claude/projects(?:/|$)")
_SHALLOW_ROOT_RE = re.compile(r"^~/?$|^/$|^/(?:Users|home)(?:/[^/]+)?/?$|^/root/?$")
_GIT_ID_RE = re.compile(r"^git:[a-z0-9._/-]+$")


def is_plausible_workspace_path(path: str) -> bool:
    """True when *path* looks like a workspace: a ``git:`` id, or an absolute or home path."""
    if path.startswith("git:"):
        return bool(_GIT_ID_RE.match(path)) and "/" in path[4:]
    if not (path.startswith("/") or path.startswith("~")):
        return False
    if _SHALLOW_ROOT_RE.match(path):
        return False
    if _IMPLAUSIBLE_CHARS_RE.search(path):
        return False
    return not _CLAUDE_INTERNAL_RE.search(path)


def canonical_project(path: str | None) -> str | None:
    """The repository root of *path*, or None when *path* is not a plausible workspace."""
    if not path:
        return None
    p = path
    if (wt_idx := p.find(_WORKTREE_DIR)) > 0:
        p = p[:wt_idx]
    segments = p.split("/")
    wf_idx = next((i for i, seg in enumerate(segments) if _WORKFLOW_RUN_RE.match(seg)), -1)
    if wf_idx != -1:
        root = "/".join(segments[:wf_idx])
        if not root or _TEMP_ROOT_RE.search(root):
            return None
        p = root
    if _TEMP_ROOT_RE.search(p):
        return None
    p = _WORKTREE_SIBLING_RE.sub("", p)
    return p if is_plausible_workspace_path(p) else None
