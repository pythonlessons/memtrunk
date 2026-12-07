"""Leaf primitives the agent-report selector rests on: tool kinds, importance globs, agent type."""

from __future__ import annotations

import pytest

from memtrunk_memory.shared.agent_memory import path_matches_importance, sanitize_agent_type
from memtrunk_memory.shared.work_kinds import STRONG_WORK_KINDS, tool_kind


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Edit", "file_edit"),
        ("Write", "file_write"),
        ("create_file", "file_create"),
        ("delete_file", "file_delete"),
        ("Bash", "shell"),
        ("Grep", "search"),
        ("WebFetch", "fetch"),
        ("Task", "subagent_spawn"),
        ("Read", "other"),
        ("str_replace_editor", "other"),
        ("str_replace_based_edit_tool", "other"),
    ],
)
def test_exact_tool_names_resolve_through_the_table(name, kind) -> None:
    assert tool_kind(name) == kind


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("runCommand", "shell"),
        ("code-search", "search"),
        ("page_download", "fetch"),
        ("mcp__srv__web_fetch", "fetch"),
        ("mcp__srv__run_command", "shell"),
    ],
)
def test_unknown_names_fall_back_to_whole_word_rules(name, kind) -> None:
    assert tool_kind(name) == kind


@pytest.mark.parametrize(
    "name",
    [
        "writeFile",
        "delete_everything",
        "updateRecord",
        "mcp__srv__edit_file",
        "credit",
        "mcp__",
        "mcp__srv",
        "",
    ],
)
def test_a_name_alone_is_never_evidence_of_a_file_kind(name) -> None:
    assert tool_kind(name) == "other"


@pytest.mark.parametrize("name", [None, 7, ["Edit"], b"Edit"])
def test_non_string_names_are_other(name) -> None:
    assert tool_kind(name) == "other"


def test_strong_work_kinds_are_file_mutations_and_tests_only() -> None:
    assert STRONG_WORK_KINDS == {"file_create", "file_write", "file_edit", "file_delete", "test"}


@pytest.mark.parametrize(
    ("path", "glob", "matches"),
    [
        ("src/a.py", "src/**", True),
        ("src/a/b/c.py", "src/**", True),
        ("src", "src/**", False),
        ("src/a.py", "**/*.py", True),
        ("a.py", "**/*.py", True),
        ("src/a.py", "*.py", False),
        ("src/a.py", "src/*.py", True),
        ("src/a/b.py", "src/*.py", False),
        ("SRC/a.py", "src/**", False),
        ("docs/x.md", "src/**", False),
        ("src/api/v1/x.py", "src/**/v1/*.py", True),
    ],
)
def test_importance_globs_match_whole_path_segments_case_sensitively(path, glob, matches) -> None:
    assert path_matches_importance(path, [glob]) is matches


def test_importance_matches_any_glob_and_none_matches_nothing() -> None:
    assert path_matches_importance("docs/x.md", ["src/**", "docs/**"]) is True
    assert path_matches_importance("docs/x.md", []) is False


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("reviewer", "reviewer"),
        (" a.b:c-d_e ", "a.b:c-d_e"),
        ("x" * 40, "x" * 40),
        ("x" * 41, None),
        ("", None),
        ("two words", None),
        ("<b>", None),
        ("line\nbreak", None),
        (None, None),
        (7, None),
    ],
)
def test_agent_type_is_a_short_identifier_or_dropped(raw, clean) -> None:
    assert sanitize_agent_type(raw) == clean
