"""Pure agent-report run assembly: no database, no clock."""

from __future__ import annotations

from dataclasses import replace

import pytest

from memtrunk_memory.ingestion.agent_report_selection import (
    AGENT_ROW_MAX_CHARS,
    FINAL_REPORT_MAX_CHARS,
    FINAL_REPORT_MIN_CHARS,
    SIGNAL_TURN_MAX_CHARS,
    SIGNAL_TURNS_MAX_TOTAL_CHARS,
    UNSPECIFIED_AGENT_TYPE,
    WORK_LOG_MAX_ENTRIES,
    AgentDigest,
    RunTurn,
    WorkLogEntry,
    assemble_run,
    drop_client_utility_pairs,
    render_agent_report_content,
)
from memtrunk_memory.shared.content_filters import CLIENT_UTILITY_PROMPTS

STATUS_PROMPT, COMPACTION_PROMPT = (prefix for _client, prefix in CLIENT_UTILITY_PROMPTS)


def turn(
    ident: int,
    role: str,
    content: str,
    *,
    ts: str | None = None,
    correlation_id: str | None = None,
    tools: tuple[str, ...] = (),
) -> RunTurn:
    return RunTurn(
        ident, ts or f"2026-01-01T00:00:{ident:02}Z", role, content, correlation_id, tools
    )


def report(label: str = "report", *, size: int = FINAL_REPORT_MIN_CHARS) -> str:
    return f"{label}: ".ljust(size, "x")


def assemble(turns, signals=(), *, globs=(), agent_type=None):
    return assemble_run(turns, signals, globs=globs, agent_type=agent_type)


def write_signal(path: str | None, *, kind="file_write", size=1, error=False, ext="py"):
    return {"kind": kind, "path": path, "ext": ext, "changeBytes": size, "isError": error}


def test_utility_pairs_drop_the_prompt_and_every_turn_sharing_its_correlation_id() -> None:
    turns = [
        turn(1, "user", STATUS_PROMPT, correlation_id="status"),
        turn(2, "assistant", "reply", correlation_id="status"),
        turn(3, "user", COMPACTION_PROMPT, correlation_id="compact"),
        turn(4, "assistant", "x" * 60_000, correlation_id="compact"),
        turn(5, "assistant", STATUS_PROMPT),
        turn(6, "assistant", "unrelated", correlation_id="other"),
    ]
    assert [item.id for item in drop_client_utility_pairs(turns)] == [5, 6]


def test_a_utility_prompt_with_no_correlation_id_drops_only_itself() -> None:
    turns = [turn(1, "user", f"  {STATUS_PROMPT}"), turn(2, "assistant", "reply")]
    assert [item.id for item in drop_client_utility_pairs(turns)] == [2]


def test_a_run_without_utility_prompts_is_untouched() -> None:
    turns = [turn(1, "user", "Describe actual work"), turn(2, "assistant", "actual reply")]
    assert drop_client_utility_pairs(turns) == turns


def test_a_compaction_reply_never_becomes_the_final_report() -> None:
    inp = assemble(
        [
            turn(1, "assistant", report("real")),
            turn(2, "user", COMPACTION_PROMPT, correlation_id="compact"),
            turn(3, "assistant", "x" * 60_000, correlation_id="compact"),
        ]
    )
    assert inp and inp.final_report == report("real")


@pytest.mark.parametrize(
    ("size", "qualifies"),
    [(FINAL_REPORT_MIN_CHARS - 1, False), (FINAL_REPORT_MIN_CHARS, True)],
)
def test_the_final_report_threshold_is_exactly_300_characters(size, qualifies) -> None:
    inp = assemble([turn(1, "assistant", "x" * size)])
    assert (inp is not None and inp.final_report is not None) is qualifies


def test_the_threshold_counts_stripped_characters() -> None:
    padded = "x" * (FINAL_REPORT_MIN_CHARS - 1) + " " * 50
    assert assemble([turn(1, "assistant", padded)]) is None


def test_the_final_report_is_the_last_qualifying_assistant_turn() -> None:
    inp = assemble(
        [
            turn(1, "assistant", report("first")),
            turn(2, "assistant", report("last")),
            turn(3, "assistant", "short"),
            turn(4, "user", report("user-voice")),
        ]
    )
    assert inp and inp.final_report == report("last")


@pytest.mark.parametrize(
    ("size", "truncated"),
    [(FINAL_REPORT_MAX_CHARS, False), (FINAL_REPORT_MAX_CHARS + 1, True)],
)
def test_the_final_report_is_bounded_at_16000_characters(size, truncated) -> None:
    inp = assemble([turn(1, "assistant", "x" * size)])
    assert inp and inp.final_report
    assert len(inp.final_report) == FINAL_REPORT_MAX_CHARS
    assert inp.final_report.endswith("\n[... report truncated]") is truncated


def test_signal_turns_keep_work_and_verdicts_and_drop_narration() -> None:
    inp = assemble(
        [
            turn(1, "assistant", "Reading the config file now"),
            turn(2, "assistant", "edit", tools=("Edit",)),
            turn(3, "assistant", "Verdict: APPROVED - 12 passed"),
            turn(4, "assistant", "z" * 3_000, tools=("Edit",)),
            turn(5, "assistant", "unapproved"),
            turn(6, "assistant", report("final")),
            turn(7, "user", "I think this is approved", tools=("Edit",)),
        ]
    )
    assert inp and inp.signal_turns == (
        "edit",
        "Verdict: APPROVED - 12 passed",
        "z" * SIGNAL_TURN_MAX_CHARS,
    )


def test_a_narration_only_run_is_skipped() -> None:
    assert assemble([turn(1, "assistant", "Reading the config file now")]) is None


def test_a_run_of_nothing_but_utility_pairs_is_skipped_and_an_empty_run_too() -> None:
    utility = [
        turn(1, "user", STATUS_PROMPT, correlation_id="status"),
        turn(2, "assistant", report("status reply"), correlation_id="status"),
    ]
    assert assemble(utility) is None
    assert assemble([]) is None


def test_the_signal_total_is_capped_at_6000_keeping_the_newest_in_chronological_order() -> None:
    turns = [turn(index, "assistant", str(index) * 2_000, tools=("Edit",)) for index in range(1, 5)]
    inp = assemble([*turns, turn(9, "assistant", report("final"))])
    assert inp and [item[0] for item in inp.signal_turns] == ["2", "3", "4"]
    assert sum(map(len, inp.signal_turns)) == SIGNAL_TURNS_MAX_TOTAL_CHARS


def test_an_oversized_older_signal_is_skipped_but_a_smaller_oldest_one_still_fits() -> None:
    sizes = [400, 1_000, 1_500, 2_000, 2_000]
    turns = [
        turn(index, "assistant", str(index) * size, tools=("Edit",))
        for index, size in enumerate(sizes, 1)
    ]
    inp = assemble([*turns, turn(9, "assistant", report("final"))])
    assert inp and [(item[0], len(item)) for item in inp.signal_turns] == [
        ("1", 400),
        ("3", 1_500),
        ("4", 2_000),
        ("5", 2_000),
    ]


def test_every_signal_turn_is_cut_to_2000_characters() -> None:
    inp = assemble(
        [
            turn(1, "assistant", "y" * (SIGNAL_TURN_MAX_CHARS + 1), tools=("Write",)),
            turn(2, "assistant", report("final")),
        ]
    )
    assert inp and inp.signal_turns == ("y" * SIGNAL_TURN_MAX_CHARS,)


def test_source_ids_and_newest_ts_cover_every_turn_including_dropped_utility_ones() -> None:
    inp = assemble(
        [
            turn(1, "user", STATUS_PROMPT, ts="2026-01-01T00:00:09Z", correlation_id="status"),
            turn(2, "assistant", "reply", ts="2026-01-01T00:00:10Z", correlation_id="status"),
            turn(3, "assistant", report(), ts="2026-01-01T00:00:05Z"),
        ]
    )
    assert inp and inp.source_ids == (1, 2, 3)
    assert inp.newest_ts == "2026-01-01T00:00:10Z"


def test_turns_are_ordered_by_timestamp_not_input_order() -> None:
    inp = assemble(
        [
            turn(1, "assistant", report("later"), ts="2026-01-01T00:00:30Z"),
            turn(2, "assistant", report("earlier"), ts="2026-01-01T00:00:10Z"),
        ]
    )
    assert inp and inp.final_report == report("later")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("reviewer", "reviewer"),
        ("  code-reviewer:v2  ", "code-reviewer:v2"),
        (None, UNSPECIFIED_AGENT_TYPE),
        ("has spaces", UNSPECIFIED_AGENT_TYPE),
        ("x" * 41, UNSPECIFIED_AGENT_TYPE),
        ("<script>", UNSPECIFIED_AGENT_TYPE),
    ],
)
def test_the_client_asserted_agent_type_is_sanitised_and_defaults_to_unspecified(
    raw, expected
) -> None:
    inp = assemble([turn(1, "assistant", report())], agent_type=raw)
    assert inp and inp.agent_type == expected


def test_the_work_log_groups_by_path_sorts_important_first_and_counts_activity() -> None:
    signals = [
        write_signal("src/a.py", size=3),
        write_signal("src/a.py", kind="file_edit", size=4, error=True),
        write_signal("docs/b.md", kind="file_delete", size=100, ext="md"),
        write_signal(None, size=2),
        {"kind": "test", "isError": True},
        {"kind": "shell", "isError": False},
        {"kind": "search"},
        {"kind": "fetch"},
        {"kind": "subagent_spawn"},
        {"kind": "other"},
    ]
    inp = assemble([turn(1, "assistant", "edit", tools=("Edit",))], signals, globs=["src/**"])
    assert inp and [
        (e.path, e.kinds, e.change_bytes, e.errors, e.important) for e in inp.work_log
    ] == [
        ("src/a.py", ("file_edit", "file_write"), 7, 1, True),
        ("docs/b.md", ("file_delete",), 100, 0, False),
        (None, ("file_write",), 2, 0, False),
    ]
    assert inp.activity == {
        "shell": 1,
        "test": 1,
        "test_failed": 1,
        "search": 1,
        "fetch": 1,
        "subagent_spawn": 1,
        "files_changed": 3,
    }


def test_the_work_log_is_bounded() -> None:
    signals = [
        write_signal(f"f{index}.py", size=index) for index in range(WORK_LOG_MAX_ENTRIES + 10)
    ]
    inp = assemble([turn(1, "assistant", "edit", tools=("Edit",))], signals)
    assert inp and len(inp.work_log) == WORK_LOG_MAX_ENTRIES
    assert inp.work_log[0].change_bytes == WORK_LOG_MAX_ENTRIES + 9


def test_a_run_with_only_a_work_log_is_not_skipped() -> None:
    inp = assemble([turn(1, "assistant", "narration")], [write_signal("src/a.py")])
    assert inp and inp.final_report is None and inp.signal_turns == ()


def test_activity_falls_back_to_counting_tool_names_without_signals() -> None:
    inp = assemble([turn(1, "assistant", "Verdict: confirmed", tools=("Bash", "Grep", "Agent"))])
    assert inp and inp.activity == {
        "shell": 1,
        "test": 0,
        "test_failed": 0,
        "search": 1,
        "fetch": 0,
        "subagent_spawn": 1,
        "files_changed": 0,
    }


@pytest.mark.parametrize(
    ("globs", "signals", "verdict", "expected"),
    [
        ((), [], False, 0.5),
        (("src/**",), [write_signal("src/a.py")], False, 0.7),
        ((), [write_signal("src/a.py")], False, 0.5),
        ((), [], True, 0.6),
        ((), [{"kind": "test"}], False, 0.6),
        (("src/**",), [write_signal("src/a.py"), {"kind": "test"}], True, 0.8),
    ],
)
def test_importance_is_half_plus_path_and_verification_bonuses(
    globs, signals, verdict, expected
) -> None:
    content = "Verdict: confirmed" if verdict else "edit"
    inp = assemble([turn(1, "assistant", content, tools=("Edit",))], signals, globs=globs)
    assert inp and inp.importance == pytest.approx(expected)
    assert inp.importance <= 1.0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('[{"name": "Edit", "input": {}}]', ("Edit",)),
        ('["Edit", "Bash"]', ("Edit", "Bash")),
        ('[{"name": 7}, {"input": {}}, 3, null, "Grep"]', ("Grep",)),
        ([{"name": "Write"}], ("Write",)),
        (None, ()),
        ("{bad", ()),
        ('{"name": "Edit"}', ()),
    ],
)
def test_run_turn_from_row_parses_tool_uses_defensively(raw, expected) -> None:
    row = {"id": 4, "ts": "t", "role": "assistant", "content": "x", "toolUses": raw}
    parsed = RunTurn.from_row(row)
    assert parsed.tool_names == expected
    assert (parsed.id, parsed.ts, parsed.role, parsed.content) == (4, "t", "assistant", "x")


def digest_input(**overrides):
    inp = assemble(
        [turn(1, "assistant", "Title line\n" + "x" * 2_000)],
        [write_signal("src/a.py"), {"kind": "test", "isError": True}],
    )
    assert inp
    return replace(inp, **overrides)


def test_rendered_content_uses_the_digest_or_an_extractive_fallback() -> None:
    inp = digest_input()
    rendered = render_agent_report_content(inp, AgentDigest("Title", "Summary", ("Decision",)))
    assert rendered.startswith("Title\nSummary\nDecisions: Decision")
    assert "\nFiles: src/a.py (file_write)" in rendered
    assert rendered.endswith("\nTests: 1 run, 1 failed")
    fallback = render_agent_report_content(inp, None)
    assert fallback.startswith("Title line\nTitle line\n")
    assert len(fallback.split("\nFiles:")[0]) == len("Title line\n") + 1_200


def test_rendered_content_is_bounded_at_4000_characters() -> None:
    huge = AgentDigest("T", "S" * 10_000, ("D",))
    assert len(render_agent_report_content(digest_input(), huge)) == AGENT_ROW_MAX_CHARS


def test_rendered_content_lists_at_most_twelve_files_and_names_extension_only_entries() -> None:
    entries = tuple(WorkLogEntry(f"f{i}.py", "py", ("file_edit",), 1, 0, False) for i in range(15))
    entries += (WorkLogEntry(None, "md", ("file_write",), 1, 0, False),)
    rendered = render_agent_report_content(digest_input(work_log=entries), None)
    files = rendered.split("\nFiles: ")[1].split("\nTests:")[0]
    assert files.count("(file_edit)") == 12 and "*.md" not in files
    only_ext = render_agent_report_content(digest_input(work_log=entries[-1:]), None)
    assert "Files: *.md (file_write)" in only_ext


def test_an_empty_final_report_falls_back_to_signal_turns() -> None:
    inp = assemble([turn(1, "assistant", "edit", tools=("Edit",))])
    assert inp
    assert render_agent_report_content(inp, None).startswith("Subagent run\nedit")
