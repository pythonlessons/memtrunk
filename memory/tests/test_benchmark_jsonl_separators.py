"""JSON Lines files with text that holds U+2028, U+2029 or U+0085.

JSON allows these characters inside a string, and ``json.dumps`` writes them as they are. A reader
that splits a file with ``str.splitlines`` cuts such a row in the middle. The run directory of a
benchmark holds memory text, so its files can hold them. The readers split on a newline only.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import longmemeval_bench  # noqa: E402

from tests import locomo_benchmark_support as support  # noqa: E402
from tests.settings_support import reset_settings_caches  # noqa: E402

support.require_folder()
stats = support.load_script("bench_stats")
build = support.load_script("metrics_build")
export = support.load_script("export_run")
verify = support.load_script("verify_results")
profiles = support.load_script("bench_profile")

TEXT = "a\u2028b\u2029c\u0085d\x0be\x0cf\x1cg\x1dh\x1ei\rj end"
RAW_SEPARATORS = ("\u2028", "\u2029", "\u0085")


def dumped(row: dict[str, Any]) -> str:
    """A row the way the runner writes it: no ASCII escape for text."""
    return json.dumps(row, ensure_ascii=False)


def test_json_dumps_writes_three_separators_raw_and_splitlines_cuts_the_row() -> None:
    line = dumped({"id": "x", "text": TEXT})
    assert all(separator in line for separator in RAW_SEPARATORS)
    assert len(line.splitlines()) > 1
    assert stats.jsonl_lines(line + "\n") == [line]


def test_only_a_newline_ends_a_line_and_an_empty_line_is_dropped() -> None:
    first, second = dumped({"id": "a", "text": TEXT}), dumped({"id": "b", "text": TEXT})
    assert stats.jsonl_lines(f"{first}\n\n{second}\n") == [first, second]
    assert stats.jsonl_lines("") == []
    assert [json.loads(line)["text"] for line in stats.jsonl_lines(f"{first}\n{second}")] == [
        TEXT
    ] * 2


def test_the_loaders_of_a_result_read_rows_with_these_characters(tmp_path: Path) -> None:
    rows = [
        {"id": f"q{n}", "category": "x", "split": "all", "correct": True, "text": TEXT}
        for n in range(3)
    ]
    (tmp_path / stats.QUESTIONS_NAME).write_text(
        "".join(dumped(row) + "\n" for row in rows), encoding="utf-8"
    )
    (tmp_path / stats.ABSTENTION_NAME).write_text(
        "".join(dumped({"id": f"a{n}", "text": TEXT}) + "\n" for n in range(2)), encoding="utf-8"
    )
    assert list(stats.load_questions(tmp_path)) == ["q0", "q1", "q2"]
    assert [row["id"] for row in stats.load_abstention(tmp_path)] == ["a0", "a1"]


ISOLATION_KEYS = (
    "MEMTRUNK_CONFIG_DIR",
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_RERANKER_PROVIDER",
)


@pytest.fixture(scope="module")
def retrieval_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("separators") / "run"
    with pytest.MonkeyPatch.context() as patch:
        for key in ISOLATION_KEYS:
            patch.setenv(key, "")
            patch.delenv(key)
        reset_settings_caches()
        try:
            assert longmemeval_bench.main(["--smoke", "--out", str(out)]) == 0
        finally:
            reset_settings_caches()
    return out


def with_text(run: Path, tmp_path: Path, files: tuple[str, ...]) -> Path:
    """A copy of the run in which every row of *files* also holds memory text."""
    copy = tmp_path / "run"
    shutil.copytree(run, copy)
    for name in files:
        path = copy / name
        lines = stats.jsonl_lines(path.read_text(encoding="utf-8"))
        rewritten = [dumped({**json.loads(line), "memory": TEXT}) for line in lines]
        path.write_text("".join(line + "\n" for line in rewritten), encoding="utf-8")
        assert any(separator in path.read_text(encoding="utf-8") for separator in RAW_SEPARATORS)
    return copy


def result_of(run: Path, root: Path) -> Path:
    return export.export(
        run, root, "20261201-abc1234-retrieval-gate-on", dataset=None, smoke=True, env={},
        preset="retrieval-gate-on", prices={}, hosts=[], profile=profiles.LONGMEMEVAL,
    )  # fmt: skip


def seal_check(directory: Path) -> list[str]:
    found: list[str] = []
    verify.verify_run(directory, found)
    return found


FILES = ("recall.jsonl", "ingest.jsonl", "retrieval.jsonl")


def test_a_run_with_these_characters_in_its_rows_exports_and_verifies(
    tmp_path: Path, retrieval_run: Path
) -> None:
    plain = result_of(retrieval_run, tmp_path / "plain")
    text_run = with_text(retrieval_run, tmp_path, FILES)
    result = result_of(text_run, tmp_path / "text")
    assert seal_check(result) == []
    assert (result / "questions.jsonl").read_bytes() == (plain / "questions.jsonl").read_bytes()
    kept = json.loads((result / "metrics.json").read_text(encoding="utf-8"))
    base = json.loads((plain / "metrics.json").read_text(encoding="utf-8"))
    for section in ("scores", "retrieval", "size", "store"):
        assert kept[section] == base[section], section
    assert (
        kept["latencyMs"]["recallEndToEnd"]["count"] == base["latencyMs"]["recallEndToEnd"]["count"]
    )
    everything = "".join(p.read_text(encoding="utf-8") for p in result.glob("*.json*"))
    assert not any(separator in everything for separator in RAW_SEPARATORS)


@pytest.mark.parametrize("name", FILES)
def test_each_run_file_with_these_characters_is_read_whole(
    name: str, tmp_path: Path, retrieval_run: Path
) -> None:
    text_run = with_text(retrieval_run, tmp_path, (name,))
    result = result_of(text_run, tmp_path / "out")
    assert seal_check(result) == []


def test_the_line_count_check_of_verify_counts_rows_not_separators(
    tmp_path: Path, retrieval_run: Path
) -> None:
    result = result_of(retrieval_run, tmp_path / "out")
    path = result / stats.QUESTIONS_NAME
    first = json.loads(path.read_text(encoding="utf-8").split("\n")[0])
    lines = stats.jsonl_lines(path.read_text(encoding="utf-8"))
    path.write_text("\n".join([*lines, json.dumps(first)]) + "\n", encoding="utf-8")
    sums = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(result).as_posix()}"
        for p in sorted(result.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (result / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    assert any("repeated question id" in p for p in seal_check(result))


def test_a_separator_in_a_row_is_not_reported_as_a_repeated_question_id(
    tmp_path: Path, retrieval_run: Path
) -> None:
    result = result_of(retrieval_run, tmp_path / "out")
    path = result / stats.QUESTIONS_NAME
    lines = stats.jsonl_lines(path.read_text(encoding="utf-8"))
    lines[0] = dumped({**json.loads(lines[0]), "category": TEXT})
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    found = seal_check(result)
    assert not any("repeated question id" in p for p in found), found
    assert any("category must be" in p for p in found), found
