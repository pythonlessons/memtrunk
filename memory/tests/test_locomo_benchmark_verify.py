"""``verify_results.py``: it passes on honest tables and fails when a number changes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
stats = support.load_script("bench_stats")
verify = support.load_script("verify_results")

ACCURACY = """\
# A table

<!-- results:begin accuracy run=run-a -->
| Scope | Questions | Correct | Accuracy % | Wilson low % | Wilson high % |
|---|---|---|---|---|---|
{rows}
<!-- results:end -->
"""
PAIRED = """\
<!-- results:begin paired a=run-a b=run-b -->
| Scope | Questions | A % | B % | Difference | Interval low | Interval high | Gained | Lost | p |
|---|---|---|---|---|---|---|---|---|---|
{rows}
<!-- results:end -->
"""


@pytest.fixture
def results(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    support.write_result_dir(root / "run-a", support.pair_rows("d2"))
    support.write_result_dir(root / "run-b", support.pair_rows("d2v3"))
    return root


def accuracy_rows(results: Path, run: str = "run-a") -> list[str]:
    rows = stats.load_questions(results / run)
    out = []
    for scope, (total, right) in stats.accuracy_rows(rows.values()).items():
        low, high = stats.wilson(right, total)
        out.append(
            f"| {scope} | {total} | {right} | {right / total * 100:.2f} | {low:.1f} | {high:.1f} |"
        )
    return out


def paired_rows(results: Path) -> list[str]:
    a, b = (stats.load_questions(results / name) for name in ("run-a", "run-b"))
    out = []
    for scope, row in stats.paired_scopes(a, b).items():
        p = "< 0.0001" if row.p_value < 0.0001 else f"{row.p_value:.4f}"
        out.append(
            f"| {scope} | {row.questions} | {row.accuracy_a:.2f} | {row.accuracy_b:.2f} "
            f"| {row.difference:+.2f} | {row.low:+.2f} | {row.high:+.2f} | {row.gained} | {row.lost} | {p} |"
        )
    return out


def write_markdown(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "README.md"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.timeout(600)
def test_the_committed_folder_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert verify.main([]) == 0
    assert "ok" in capsys.readouterr().out


def test_an_empty_results_directory_passes(tmp_path: Path) -> None:
    problems, directories, blocks = verify.verify(tmp_path / "missing", [])
    assert (problems, directories, blocks) == ([], 0, 0)


def test_honest_tables_pass(results: Path, tmp_path: Path) -> None:
    text = ACCURACY.format(rows="\n".join(accuracy_rows(results))) + PAIRED.format(
        rows="\n".join(paired_rows(results))
    )
    problems, directories, blocks = verify.verify(results, [write_markdown(tmp_path, text)])
    assert problems == []
    assert (directories, blocks) == (2, 2)


@pytest.mark.parametrize("column", [1, 2, 3, 4, 5])
def test_a_changed_accuracy_cell_fails(results: Path, tmp_path: Path, column: int) -> None:
    rows = accuracy_rows(results)
    cells = rows[0].split(" | ")
    cells[column] = cells[column].replace(
        cells[column][-1], "9" if cells[column][-1] != "9" else "8", 1
    )
    rows[0] = " | ".join(cells)
    text = ACCURACY.format(rows="\n".join(rows))
    problems, _, _ = verify.verify(results, [write_markdown(tmp_path, text)])
    assert problems and "overall" in problems[0]


def test_a_changed_paired_cell_fails(results: Path, tmp_path: Path) -> None:
    rows = paired_rows(results)
    cells = rows[0].split(" | ")
    cells[7] = str(int(cells[7]) + 1)
    rows[0] = " | ".join(cells)
    problems, _, _ = verify.verify(
        results, [write_markdown(tmp_path, PAIRED.format(rows="\n".join(rows)))]
    )
    assert any("gained" in problem for problem in problems)


def test_a_wrong_questions_count_fails(results: Path, tmp_path: Path) -> None:
    rows = accuracy_rows(results)
    cells = rows[1].split(" | ")
    cells[1] = str(int(cells[1]) + 1)
    rows[1] = " | ".join(cells)
    text = ACCURACY.format(rows="\n".join(rows))
    problems, _, _ = verify.verify(results, [write_markdown(tmp_path, text)])
    assert any("questions is" in problem for problem in problems)


def test_a_missing_run_fails(results: Path, tmp_path: Path) -> None:
    text = ACCURACY.format(rows="\n".join(accuracy_rows(results))).replace("run-a", "run-zzz")
    problems, _, _ = verify.verify(results, [write_markdown(tmp_path, text)])
    assert any("run-zzz" in problem for problem in problems)


def test_an_unknown_block_and_an_open_block_fail(results: Path, tmp_path: Path) -> None:
    unknown = "<!-- results:begin chart run=x -->\n| a |\n|---|\n| 1 |\n<!-- results:end -->\n"
    problems, _, _ = verify.verify(results, [write_markdown(tmp_path, unknown)])
    assert any("unknown block kind" in problem for problem in problems)
    opened = "<!-- results:begin accuracy run=run-a -->\n| a |\n|---|\n"
    problems, _, _ = verify.verify(results, [write_markdown(tmp_path, opened)])
    assert any("no results:end" in problem for problem in problems)


def test_a_wrong_header_fails(results: Path, tmp_path: Path) -> None:
    text = ACCURACY.format(rows="\n".join(accuracy_rows(results))).replace("Correct", "Right")
    problems, _, _ = verify.verify(results, [write_markdown(tmp_path, text)])
    assert any("needs the columns" in problem for problem in problems)


def test_a_changed_question_file_fails_its_hash(results: Path) -> None:
    path = results / "run-a" / "questions.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("true", "false", 1), encoding="utf-8")
    problems, _, _ = verify.verify(results, [])
    assert any("does not match its hash" in problem for problem in problems)


def test_a_summary_that_disagrees_with_the_rows_fails(results: Path) -> None:
    summary = results / "run-a" / "summary.json"
    summary.write_text(
        summary.read_text(encoding="utf-8").replace('"correct": ', '"correct": 1', 1),
        encoding="utf-8",
    )
    sums = results / "run-a" / "SHA256SUMS"
    digest = hashlib.sha256(summary.read_bytes()).hexdigest()
    lines = [
        f"{digest}  summary.json" if line.endswith("  summary.json") else line
        for line in sums.read_text(encoding="utf-8").splitlines()
    ]
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    problems, _, _ = verify.verify(results, [])
    assert any(
        "summary.json" in problem and "questions.jsonl has" in problem for problem in problems
    )


def test_a_file_outside_the_sums_fails(results: Path) -> None:
    (results / "run-a" / "extra.txt").write_text("x", encoding="utf-8")
    problems, _, _ = verify.verify(results, [])
    assert any("not in SHA256SUMS" in problem for problem in problems)


def test_a_directory_over_the_budget_fails(results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats, "RESULT_MAX_BYTES", 100)
    problems, _, _ = verify.verify(results, [])
    assert any("above the budget" in problem for problem in problems)


def test_the_cell_check_rounds_to_the_cells_own_decimals() -> None:
    assert verify.number_matches("83.90", 83.8961)
    assert verify.number_matches("83.9", 83.8961)
    assert not verify.number_matches("83.91", 83.8961)
    assert verify.number_matches("1,292", 1292)
    assert verify.number_matches("+4.25", 4.2504)
    assert verify.number_matches("-0.52", -0.5204)
    assert verify.number_matches("< 0.0001", 0.00002)
    assert not verify.number_matches("n/a", 1.0)


def test_a_marked_block_inside_a_code_fence_is_an_example(tmp_path: Path) -> None:
    text = "```text\n<!-- results:begin accuracy run=nowhere -->\n| a |\n|---|\n<!-- results:end -->\n```\n"
    problems, directories, blocks = verify.verify(tmp_path, [write_markdown(tmp_path, text)])
    assert (problems, directories, blocks) == ([], 0, 0)
