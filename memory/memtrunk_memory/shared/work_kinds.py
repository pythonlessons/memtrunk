"""Tool-name -> work kind, the leaf subset the agent-report selector needs.

A bare tool name is never enough evidence of a file kind: a word-rule guess that lands on
``file_create``/``file_write``/``file_edit``/``file_delete`` degrades to ``"other"``, both for
an unwrapped name and for an ``mcp__server__tool`` name's inner segment (resolved through word
rules only, never the exact table). Only an exact-table hit can name a file kind.

Whole-word matching only (frozenset membership): a rule keyed on ``edit`` must not fire inside
``credit``. Pure and fail-open: no I/O, and a non-string name is simply ``"other"``. The
Codex/Gemini/generic entries below are best-effort and unverified against live transcripts.
"""

from __future__ import annotations

import re
from typing import Final

# Kinds strong enough on their own to count as evidence of work done, as opposed to a
# passive read/search/fetch or an unclassified tool.
STRONG_WORK_KINDS: Final = frozenset(
    {"file_create", "file_write", "file_edit", "file_delete", "test"}
)

FILE_KINDS: Final = frozenset({"file_create", "file_write", "file_edit", "file_delete"})

_EXACT_TOOL_KINDS: Final[dict[str, str]] = {
    "Write": "file_write",
    "Edit": "file_edit",
    "MultiEdit": "file_edit",
    "NotebookEdit": "file_edit",
    "Bash": "shell",
    "Grep": "search",
    "Glob": "search",
    "LS": "search",
    "WebSearch": "search",
    "ToolSearch": "search",
    "WebFetch": "fetch",
    "Task": "subagent_spawn",
    "Agent": "subagent_spawn",
    "Read": "other",
    "NotebookRead": "other",
    "TodoWrite": "other",
    "BashOutput": "other",
    "KillShell": "other",
    "KillBash": "other",
    "Skill": "other",
    "SlashCommand": "other",
    "apply_patch": "file_edit",
    "shell": "shell",
    "local_shell": "shell",
    "exec_command": "shell",
    "container.exec": "shell",
    "web_search": "search",
    "write_stdin": "other",
    "update_plan": "other",
    "view_image": "other",
    "spawn_agent": "subagent_spawn",
    "write_file": "file_write",
    "replace": "file_edit",
    "run_shell_command": "shell",
    "glob": "search",
    "search_file_content": "search",
    "google_web_search": "search",
    "web_fetch": "fetch",
    "read_file": "other",
    "read_many_files": "other",
    "list_directory": "other",
    "save_memory": "other",
    "create_file": "file_create",
    "delete_file": "file_delete",
    "write_to_file": "file_write",
    "replace_in_file": "file_edit",
    "execute_command": "shell",
    "search_files": "search",
    "list_files": "other",
    "bash": "shell",
}

# Text-editor tools whose kind is keyed by an input action value, which a bare name cannot see.
_ACTION_KEYED_TOOLS: Final = frozenset({"str_replace_based_edit_tool", "str_replace_editor"})

# Checked in order, first match wins.
_WORD_RULES: Final[tuple[tuple[frozenset[str], str], ...]] = (
    (frozenset({"delete", "remove", "rm", "unlink", "trash"}), "file_delete"),
    (frozenset({"write", "create", "save", "put", "upload", "append"}), "file_write"),
    (
        frozenset({"edit", "update", "patch", "replace", "modify", "rename", "move", "insert"}),
        "file_edit",
    ),
    (frozenset({"exec", "execute", "shell", "bash", "terminal", "command"}), "shell"),
    (frozenset({"search", "find", "grep", "query", "lookup", "glob"}), "search"),
    (frozenset({"fetch", "download", "scrape", "browse", "crawl"}), "fetch"),
)

_CAMEL_BOUNDARY_RE: Final = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_SEP_RE: Final = re.compile(r"[\s_.\-]+")
_MCP_PREFIX: Final = "mcp__"


def _words(name: str) -> frozenset[str]:
    return frozenset(
        word.lower() for word in _WORD_SEP_RE.split(_CAMEL_BOUNDARY_RE.sub(" ", name)) if word
    )


def _classification_segment(name: str) -> str:
    """The word-rule input: an ``mcp__<server>__<tool>``'s inner tool segment, else the name."""
    if not name.startswith(_MCP_PREFIX):
        return name
    parts = name[len(_MCP_PREFIX) :].split("__")
    return parts[-1] if len(parts) >= 2 and parts[-1] else ""


def tool_kind(name: object) -> str:
    """Tool-name-only kind: an exact-table hit, else a word-rule guess that is never trusted
    as a file kind, else ``"other"``."""
    if not isinstance(name, str) or not name:
        return "other"
    if (exact := _EXACT_TOOL_KINDS.get(name)) is not None:
        return exact
    if name in _ACTION_KEYED_TOOLS or not (segment := _classification_segment(name)):
        return "other"
    words = _words(segment)
    kind = next((kind for rule_words, kind in _WORD_RULES if words & rule_words), "other")
    return "other" if kind in FILE_KINDS else kind
