"""Pure unit tests for the shared ancestor-scope helper (memory/shared/project_scope.py):
the Deep-memory cascade and the inject cascade.

No DB, no fixtures — just the segment-prefix / nearest-ancestor / git-exact / fail-safe rules,
plus the ONE value the two dimensions differ on: the root default (Deep OFF, inject ON).
The DB-backed gate wiring is covered in the host application's tier tests.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet

import pytest

from memtrunk_memory.shared import project_scope
from memtrunk_memory.shared.project_scope import (
    ProjectInjectScope,
    deep_state_for_project,
    inject_state_for_project,
)


@pytest.mark.parametrize(
    ("project", "enabled", "disabled", "expected"),
    [
        # exact self-state (the original behavior, preserved as a subset of ancestor matching)
        ("/a/b", {"/a/b"}, set(), True),
        ("/a/b", set(), {"/a/b"}, False),
        ("/a/b", set(), set(), False),  # opt-in default
        # ancestor cascade
        ("/repo/src", {"/repo"}, set(), True),
        ("/repo/src/app", {"/repo"}, set(), True),
        ("/repo", {"/repo/src"}, set(), False),  # a descendant enable does NOT cascade UP
        # segment boundary: string-prefix siblings must NOT match
        ("/a/bc", {"/a/b"}, set(), False),
        ("/a/b", {"/a/bc"}, set(), False),
        ("/repo/MemTrunk-2", {"/repo/MemTrunk"}, set(), False),
        # nearest-ancestor-wins
        ("/root/secret/x", {"/root"}, {"/root/secret"}, False),  # nearer OFF overrides inherited ON
        ("/root/app", {"/root"}, {"/root/secret"}, True),  # unaffected sibling stays ON
        ("/root/secret/ok/y", {"/root", "/root/secret/ok"}, {"/root/secret"}, True),  # deepest wins
        ("/a/b/c/d", {"/a", "/a/b/c"}, {"/a/b"}, True),  # on(3) beats off(2) beats on(1)
        ("/a/b/c", {"/a"}, {"/a/b"}, False),  # off(2) beats on(1)
        # both sets contain the same key ⇒ fail-closed OFF (unreachable via the setter)
        ("/a/b", {"/a/b"}, {"/a/b"}, False),
        # git identity keys: exact only, no prefix logic, no cross-match with paths
        ("git:github.com/o/r", {"git:github.com/o/r"}, set(), True),
        ("git:github.com/o/r/sub", {"git:github.com/o/r"}, set(), False),
        ("git:github.com/o/r", set(), {"git:github.com/o/r"}, False),
        ("git:github.com/o/r", {"/git:github.com"}, set(), False),
        ("/a/b", {"git:github.com/o/r"}, set(), False),  # a git enable never covers a path
    ],
)
def test_deep_state_for_project(
    project: str, enabled: set[str], disabled: set[str], expected: bool
) -> None:
    assert deep_state_for_project(project, enabled, disabled) is expected


def test_trailing_slashes_and_empty_segments_are_ignored() -> None:
    """Segment splitting drops empty parts, so a trailing slash never changes the match."""
    assert deep_state_for_project("/repo/src/", {"/repo"}, set()) is True
    assert deep_state_for_project("/repo/src", {"/repo/"}, set()) is True


# ─── The inject cascade (same rules, root default ON) ─────────────────


def test_inject_root_explicit_off_cascades_to_a_rowless_descendant() -> None:
    """THE BUG BEING FIXED: turning the root off used to write a row for the root key only,
    leaving every rowless descendant injecting. A descendant with no explicit state of its own
    (INHERIT) now follows its nearest explicit ancestor — OFF."""
    assert inject_state_for_project("/repo/varutis", set(), {"/repo/varutis"}) is False
    assert inject_state_for_project("/repo/varutis/agents/auth", set(), {"/repo/varutis"}) is False
    assert inject_state_for_project("/repo/varutis/agents/mri", set(), {"/repo/varutis"}) is False


def test_inject_descendant_explicit_on_beats_root_explicit_off() -> None:
    """Nearest-ancestor-wins in the other direction: an explicit ON deeper than the root's
    explicit OFF re-enables that subtree, and only that subtree."""
    on, off = {"/repo/varutis/agents/auth"}, {"/repo/varutis"}
    assert inject_state_for_project("/repo/varutis/agents/auth", on, off) is True
    assert inject_state_for_project("/repo/varutis/agents/auth/sub", on, off) is True
    assert inject_state_for_project("/repo/varutis/agents/mri", on, off) is False  # sibling stays


def test_inject_with_no_explicit_ancestor_resolves_on() -> None:
    """THE REGRESSION GUARD for the deploy: inject is opt-OUT, so a project with no explicit
    state anywhere up its path must keep injecting. If this flips, every rowless project in
    production goes dark the moment the cascade lands."""
    assert inject_state_for_project("/repo/untouched", set(), set()) is True
    assert inject_state_for_project("/repo/untouched/deep/nested", set(), set()) is True
    assert inject_state_for_project("git:github.com/o/r", set(), set()) is True
    # An explicit setting on an UNRELATED subtree is not an ancestor and changes nothing.
    assert inject_state_for_project("/repo/untouched", {"/other"}, {"/elsewhere"}) is True


def test_inject_git_key_does_not_inherit_from_a_path_shaped_git_ancestor() -> None:
    """A git identity is its own project (same rule as Deep memory): exact membership only, no
    prefix logic, even when the key LOOKS like a path. So git:host/org/repo/sub does not inherit
    the explicit OFF on git:host/org/repo — it falls back to the ON root default."""
    off = {"git:gitlab.com/org/agents"}
    assert inject_state_for_project("git:gitlab.com/org/agents", set(), off) is False
    assert inject_state_for_project("git:gitlab.com/org/agents/mri", set(), off) is True
    # ...and a git key never cross-matches a filesystem path in either direction.
    assert inject_state_for_project("/repo/agents/mri", set(), off) is True
    assert inject_state_for_project("git:gitlab.com/org/agents/mri", set(), {"/repo"}) is True


def test_inject_segment_boundary_does_not_cover_a_sibling() -> None:
    """Whole-`/`-segment matching: an explicit OFF on /a/b covers /a/b/c but never /a/bc."""
    assert inject_state_for_project("/a/b/c", set(), {"/a/b"}) is False
    assert inject_state_for_project("/a/bc", set(), {"/a/b"}) is True
    assert inject_state_for_project("/repo/MemTrunk-2", set(), {"/repo/MemTrunk"}) is True


def test_inject_both_markers_set_resolves_off() -> None:
    """Fail-safe on a corrupt pair (unreachable via the mutually-exclusive repo setter):
    disabled wins, so a bad row suppresses injection rather than leaking a disabled project."""
    assert inject_state_for_project("/a/b", {"/a/b"}, {"/a/b"}) is False
    assert inject_state_for_project("git:h/o/r", {"git:h/o/r"}, {"git:h/o/r"}) is False


def test_deep_state_with_no_explicit_ancestor_still_resolves_off() -> None:
    """The two wrappers genuinely diverge on the ONE value they differ in — generalizing the
    cascade must not have leaked inject's opt-OUT root default into Deep memory's opt-IN one,
    which would start paid LLM extraction on every project nobody opted in."""
    assert deep_state_for_project("/repo/untouched", set(), set()) is False
    assert deep_state_for_project("git:github.com/o/r", set(), set()) is False
    assert inject_state_for_project("/repo/untouched", set(), set()) is True


# ─── ProjectInjectScope — the per-request row-filter predicate ─────────────────


def test_project_inject_scope_never_excludes_the_null_project() -> None:
    """CRITICAL: a NULL-project row is global and is never disable-able, and the
    "(none)" display sentinel for that same bucket is not a real path either — neither may be
    dragged OFF by an unrelated explicit-OFF key."""
    scope = ProjectInjectScope(frozenset(), frozenset({"/repo/off"}))
    assert scope.is_excluded(None) is False
    assert scope.is_excluded("(none)") is False


def test_project_inject_scope_excludes_a_rowless_descendant_of_an_off_root() -> None:
    """The cascade reaching the recall row filter: a descendant with no row of its own is
    excluded because its nearest explicit ancestor is OFF, while an explicit-ON subtree and an
    unrelated project are not. Repeated keys hit the per-instance memo, same answer."""
    scope = ProjectInjectScope(frozenset({"/repo/off/keep"}), frozenset({"/repo/off"}))
    assert scope.is_excluded("/repo/off/agents/mri") is True
    assert scope.is_excluded("/repo/off/agents/mri") is True  # repeated ask, same answer
    assert scope.is_excluded("/repo/off/keep/deeper") is False
    assert scope.is_excluded("/repo/unrelated") is False


def test_project_inject_scope_memoizes_a_repeated_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The memo is observed, not asserted by comment: RECORD every resolver entry (delegating to
    the real one, so the answers stay honest) and require the second ask for the same key never to
    re-enter it. Deleting the _memo read/write makes the recorded list two entries long, which is
    the only thing that distinguishes a working memo from a comment claiming one."""
    seen: list[str] = []
    real = project_scope.inject_state_for_project

    def recording(project: str, enabled: AbstractSet[str], disabled: AbstractSet[str]) -> bool:
        seen.append(project)
        return real(project, enabled, disabled)

    monkeypatch.setattr(project_scope, "inject_state_for_project", recording)
    scope = ProjectInjectScope(frozenset(), frozenset({"/repo/off"}))
    assert scope.is_excluded("/repo/off/agents/mri") is True
    assert scope.is_excluded("/repo/off/agents/mri") is True
    assert scope.is_excluded("/repo/unrelated") is False
    assert scope.is_excluded("/repo/unrelated") is False
    assert seen == ["/repo/off/agents/mri", "/repo/unrelated"]  # each key resolved exactly once
