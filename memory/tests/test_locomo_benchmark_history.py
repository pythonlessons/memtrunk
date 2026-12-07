"""Historical runs, the generated history tables and the gold answer notes of the LoCoMo folder."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()
export = support.load_script("export_run")
history = support.load_script("history_tables")
render = support.load_script("render_results")
verify = support.load_script("verify_results")
schema = support.load_script("metrics_schema")
tables = support.load_script("tables")
stats = support.load_script("bench_stats")
profile = support.load_script("bench_profile")
longmemeval = profile.LONGMEMEVAL

RESULTS = support.LOCOMO / "results"
SPEC = """
[[table]]
id = "pairs"
columns = ["Cell", "Accuracy and 95% interval", "Compared with", "Paired difference", "Gained / lost", "p"]
types = ["text:cell", "acc:run", "text:vs_text", "diff:run:vs", "gl:run:vs", "p:run:vs"]
row = [
  { cell = "A", run = "a" },
  { cell = "B", run = "b", vs = "a", vs_text = "A" },
  { cell = "B", run = "b", run_text = "as above", vs = "c", vs_text = "C" },
]

[[table]]
id = "joined"
columns = ["What", "Accuracy"]
types = ["text:what", "accs:run"]
row = [{ what = "A and C", run = "a+c" }]

[[table]]
id = "scopes"
kind = "scopes"
cells = ["a", "b"]
names = ["A", "B"]
scopes = [["all", "All"], ["dev", "Dev"], ["multi-hop", "Multi-hop"]]

[[table]]
id = "pairscopes"
kind = "pairscopes"
a = "a"
b = "b"
a_name = "A"
b_name = "B"
scopes = [["all", "All"], ["dev", "Dev"], ["all without notes", "All, without the notes"]]

[[table]]
id = "recall"
kind = "agreement"
row = [{ text = "A and B", a = "a", b = "b" }]

[[run]]
name = "a"
cell = "Cell A"
section = "Test"

[[run]]
name = "b"
cell = "Cell B"
section = "Test"
"""


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return support.mini_dataset(tmp_path / "locomo10.json")


def retune(run_dir: Path, wrong: set[str]) -> None:
    """Make the questions in ``wrong`` wrong, and write the summary again to match."""
    path = run_dir / "judge.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    for row in rows:
        row["correct"] = row["id"] not in wrong
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    by_category: dict[str, list[int]] = {}
    for row in rows:
        number = int(row["id"].split("#")[1])
        entry = by_category.setdefault(support.CATEGORY_NAMES[number + 1], [0, 0])
        entry[0] += 1
        entry[1] += row["correct"]
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    summary["overall"] = {
        "questions": len(rows),
        "correct": sum(e[1] for e in by_category.values()),
    }
    summary["by_category"] = {
        c: {"questions": n, "correct": k} for c, (n, k) in by_category.items()
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def add_run(
    tmp_path: Path, results: Path, dataset: Path, name: str, wrong: set[str], **options: Any
) -> Path:
    source = support.instrument_run(support.synthetic_run(tmp_path / f"src-{name}", dataset))
    retune(source, wrong)
    return export.export(
        source, results, f"historical-{name}", dataset=dataset, smoke=False, env={},
        preset=f"historical-{name}", prices={}, hosts=[], historical=True, **options,
    )  # fmt: skip


IDS = [f"locomo-conv-{c}#{n}" for c in (26, 30) for n in range(4)]


@pytest.fixture
def results(tmp_path: Path, dataset: Path) -> Path:
    results = tmp_path / "results"
    add_run(tmp_path, results, dataset, "a", {"locomo-conv-26#0", "locomo-conv-30#1"})
    add_run(tmp_path, results, dataset, "b", {"locomo-conv-26#1"}, keep_delivered_ids=True)
    add_run(tmp_path, results, dataset, "c", set(IDS[:3]))
    (results / "history.toml").write_text(SPEC, encoding="utf-8")
    return results


def test_a_historical_export_is_marked_and_compact(tmp_path: Path, dataset: Path) -> None:
    final = add_run(tmp_path, tmp_path / "out", dataset, "x", set())
    run = json.loads((final / "run.json").read_text("utf-8"))
    metrics = json.loads((final / "metrics.json").read_text("utf-8"))
    assert run["historical"] is True and metrics["run"]["historical"] is True
    assert "Historical run: yes" in (final / "RESULTS.md").read_text("utf-8")
    first = json.loads((final / "questions.jsonl").read_text("utf-8").splitlines()[0])
    assert not {"delivered_ids", "reader_tokens", "judge_tokens"} & first.keys()
    assert None not in first.values()
    assert {"id", "category", "split", "correct"} <= first.keys()
    problems: list[str] = []
    verify.verify_run(final, problems)
    assert problems == []


def test_the_delivered_ids_stay_only_when_asked(results: Path) -> None:
    assert "delivered_ids" not in (results / "historical-a" / "questions.jsonl").read_text("utf-8")
    kept = (results / "historical-b" / "questions.jsonl").read_text("utf-8")
    assert json.loads(kept.splitlines()[0])["delivered_ids"] == [0, 5]


def test_a_normal_export_keeps_the_full_rows(tmp_path: Path, dataset: Path) -> None:
    source = support.instrument_run(support.synthetic_run(tmp_path / "src", dataset))
    final = export.export(
        source, tmp_path / "out", "20261123-abc1234-d2v3-llm", dataset=dataset, smoke=False,
        env={}, preset="d2v3-llm", prices={}, hosts=[],
    )  # fmt: skip
    first = json.loads((final / "questions.jsonl").read_text("utf-8").splitlines()[0])
    assert {"reader_tokens", "judge_tokens", "delivered_ids"} <= first.keys()
    assert json.loads((final / "metrics.json").read_text("utf-8"))["run"]["historical"] is False


def test_compact_row_drops_nulls_and_the_big_fields() -> None:
    row = {"id": "x", "pool": None, "kept": 3, "delivered_ids": [1], "reader_tokens": [1, 2]}
    assert export.compact_row(row) == {"id": "x", "kept": 3}
    assert export.compact_row(row, keep_delivered_ids=True) == {
        "id": "x",
        "kept": 3,
        "delivered_ids": [1],
    }


def test_the_schema_types_the_historical_flag_and_lets_it_be_absent(results: Path) -> None:
    metrics = tables.load_metrics(results / "historical-a")
    assert schema.metrics_problems(metrics) == []
    metrics["run"]["historical"] = "yes"
    assert any("historical" in p for p in schema.metrics_problems(metrics))
    del metrics["run"]["historical"]
    assert schema.metrics_problems(metrics) == []


def test_a_historical_run_never_fills_the_side_by_side_table(tmp_path: Path, dataset: Path) -> None:
    results = tmp_path / "results"
    source = support.instrument_run(support.synthetic_run(tmp_path / "src", dataset), mode="raw")
    export.export(
        source, results, "historical-raw", dataset=dataset, smoke=False, env={}, preset="d2v3-raw",
        prices={}, hosts=[], historical=True,
    )  # fmt: skip
    assert tables.select_runs(results, ("d2v3-raw", "d2v3-llm")) == {
        "d2v3-raw": None,
        "d2v3-llm": None,
    }
    assert "no run yet" in tables.modes_table(results, ("d2v3-raw", "d2v3-llm"))


def test_the_row_table_gives_accuracy_pairs_and_overrides(results: Path) -> None:
    lines = history.history_table("locomo", "pairs", results).splitlines()
    a, b = lines[2], lines[3]
    assert "| A | 75.00% (6)" in a and "|  |  |  |  |" in a
    assert "| B | 87.50% (7)" in b and "| A | +12.50" in b and "| 2 / 1 |" in b
    assert lines[4].split("|")[2].strip() == "as above" and "| C |" in lines[4]


def test_the_pair_numbers_agree_with_the_shared_statistics(results: Path) -> None:
    a = stats.load_questions(results / "historical-a")
    b = stats.load_questions(results / "historical-b")
    found = stats.pair([(bool(a[q]["correct"]), bool(b[q]["correct"])) for q in a])
    assert found is not None
    ctx = history.Context(results, profile.LOCOMO)
    assert ctx.pair("a", "b", "all") == found
    assert (found.gained, found.lost) == (2, 1)


def test_a_join_merges_two_runs_without_a_common_question(tmp_path: Path, dataset: Path) -> None:
    results = tmp_path / "results"
    first = add_run(tmp_path, results, dataset, "a", set())
    second = add_run(tmp_path, results, dataset, "c", set())
    for directory, keep in ((first, IDS[:4]), (second, IDS[4:])):
        path = directory / "questions.jsonl"
        rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        path.write_text(
            "".join(json.dumps(r) + "\n" for r in rows if r["id"] in keep), encoding="utf-8"
        )
    ctx = history.Context(results, profile.LOCOMO)
    assert len(ctx.rows("a+c")) == 8 and len(ctx.rows("a")) == 4


def test_the_scope_tables_count_questions_in_each_scope(results: Path) -> None:
    scopes = history.history_table("locomo", "scopes", results).splitlines()
    assert scopes[2].startswith("| All (8) |") and scopes[3].startswith("| Dev (4) |")
    assert scopes[4].startswith("| Multi-hop (2) |")
    pairs = history.history_table("locomo", "pairscopes", results).splitlines()
    assert pairs[2].startswith("| All (8) | 75.00 | 87.50 |")


def test_without_notes_leaves_out_the_listed_ids(results: Path) -> None:
    with (results / history.NOTES_NAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(
            [history.NOTES_COLUMNS, ["locomo-conv-26#0", "conv-26", "multi-hop", "wrong_gold"]]
        )
    table = history.history_table("locomo", "pairscopes", results).splitlines()
    assert table[-1].startswith("| All, without the notes (7) |")


def test_the_agreement_table_counts_recalled_rows_and_flips(results: Path) -> None:
    for name, ids in (("a", [0, 5]), ("b", [0, 5])):
        path = results / f"historical-{name}" / "questions.jsonl"
        rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        for index, row in enumerate(rows):
            row["delivered_ids"] = ids if index > 1 or name == "a" else [9]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    line = history.history_table("locomo", "recall", results).splitlines()[2]
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[:4] == ["A and B", "8", "6", "2"]


def test_a_missing_notes_file_gives_a_zero_table_and_no_problem(results: Path) -> None:
    assert history.notes_problems(results, profile.LOCOMO) == []
    table = history.gold_notes_table(results, profile.LOCOMO).splitlines()
    assert table[-1].startswith("| total | 0 |")


def write_notes(results: Path, rows: list[list[str]], header: Any = None) -> None:
    with (results / history.NOTES_NAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header or history.NOTES_COLUMNS)
        writer.writerows(rows)


def test_the_notes_file_is_checked(results: Path) -> None:
    good = ["locomo-conv-26#0", "conv-26", "multi-hop", "wrong_gold"]
    write_notes(results, [good])
    assert history.notes_problems(results, profile.LOCOMO) == []
    write_notes(results, [good, good])
    assert any("twice" in p for p in history.notes_problems(results, profile.LOCOMO))
    write_notes(results, [[*good[:3], "odd"]])
    assert any("unknown kind" in p for p in history.notes_problems(results, profile.LOCOMO))
    write_notes(results, [["locomo-conv-99#0", "conv-99", "multi-hop", "wrong_gold"]])
    assert any(
        "is in no historical run" in p for p in history.notes_problems(results, profile.LOCOMO)
    )
    write_notes(results, [good], header=["id", "conversation", "category", "kind", "text"])
    assert any("columns" in p for p in history.notes_problems(results, profile.LOCOMO))


def block_text(kind: str, results: Path, **attributes: str) -> str:
    if kind == "history":
        return history.history_block("locomo", attributes["table"], results)
    return history.gold_notes_block("locomo", results)


def page_with(tmp_path: Path, *blocks: str) -> Path:
    page = tmp_path / "page.md"
    page.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return page


def test_a_rendered_history_block_verifies_and_a_changed_cell_fails(
    results: Path, tmp_path: Path
) -> None:
    write_notes(results, [["locomo-conv-26#0", "conv-26", "multi-hop", "wrong_gold"]])
    page = page_with(
        tmp_path, block_text("history", results, table="pairs"), block_text("gold-notes", results)
    )
    problems, _, blocks = verify.verify(results, [page])
    assert problems == [] and blocks == 2
    text = page.read_text("utf-8")
    page.write_text(text.replace("75.00%", "75.01%", 1), encoding="utf-8")
    problems, _, _ = verify.verify(results, [page])
    assert any("does not match the committed runs" in p for p in problems)


def test_a_changed_gold_notes_count_fails(results: Path, tmp_path: Path) -> None:
    write_notes(results, [["locomo-conv-26#0", "conv-26", "multi-hop", "wrong_gold"]])
    page = page_with(tmp_path, block_text("gold-notes", results))
    page.write_text(
        page.read_text("utf-8").replace("| total | 1 |", "| total | 2 |"), encoding="utf-8"
    )
    problems, _, _ = verify.verify(results, [page])
    assert any("gold notes table does not match" in p for p in problems)


def test_an_unknown_table_id_fails(results: Path, tmp_path: Path) -> None:
    page = page_with(
        tmp_path,
        "<!-- results:begin history benchmark=locomo table=nope -->\n| a |\n|---|\n<!-- results:end -->",
    )
    problems, _, _ = verify.verify(results, [page])
    assert any("not in history.toml" in p for p in problems)


def test_render_writes_the_blocks_and_the_history_page_and_the_check_finds_stale(
    results: Path, tmp_path: Path
) -> None:
    page = tmp_path / "README.md"
    page.write_text(
        "text\n\n<!-- results:begin history benchmark=locomo table=pairs -->\nold\n<!-- results:end -->\n\nend\n",
        encoding="utf-8",
    )
    readme = tmp_path / "locomo.md"
    readme.write_text(
        tables.modes_block("locomo", ("d2v3-raw", "d2v3-llm"), results) + "\n", encoding="utf-8"
    )
    assert render.refresh(results, readme, check=True, documents=[page])
    render.refresh(results, readme, documents=[page])
    assert render.refresh(results, readme, check=True, documents=[page]) == []
    assert "| Cell A | `historical-a` |" in (results / "HISTORY.md").read_text("utf-8")
    assert page.read_text("utf-8").startswith("text\n") and page.read_text("utf-8").endswith(
        "end\n"
    )
    (results / "historical-a" / "run.json").touch()
    problems, _, _ = verify.verify(results, [page])
    assert problems == []
    (results / "HISTORY.md").write_text("changed\n", encoding="utf-8")
    problems, _, _ = verify.verify(results, [])
    assert any("HISTORY.md is out of date" in p for p in problems)


def test_the_committed_blocks_and_pages_are_current() -> None:
    folder = support.LOCOMO
    stale = render.refresh(
        folder / "results",
        folder / "README.md",
        check=True,
        documents=[support.BENCHMARK_DOC],
    )
    assert stale == []


def test_the_committed_historical_runs_are_complete_and_small() -> None:
    directories = sorted(RESULTS.glob("historical-*"))
    assert len(directories) == 43
    for directory in directories:
        run = json.loads((directory / "run.json").read_text("utf-8"))
        assert run["historical"] is True and run["run_id"] == directory.name
        assert sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()) < 2 * 1024 * 1024
    names = {d.name for d in directories}
    for needed in ("d2v3", "nz", "d2", "a10", "o3", "v2", "adv-v3", "grid-raw-on-knone"):
        assert f"historical-{needed}" in names


def test_the_rows_of_a_committed_run_hold_ids_flags_and_numbers_only() -> None:
    allowed = {
        "id", "category", "split", "correct", "delivered", "pool", "kept", "formatted_chars",
        "reader_chars", "scorer_ms", "gold_total", "gold_kept", "delivered_ids",
    }  # fmt: skip
    for directory in sorted(RESULTS.glob("historical-*")):
        for line in (directory / "questions.jsonl").read_text("utf-8").splitlines():
            row = json.loads(line)
            assert set(row) <= allowed, (directory.name, set(row) - allowed)
            assert all(isinstance(v, (bool, int, float, str, list)) for v in row.values())
    kept = [
        d.name
        for d in RESULTS.glob("historical-*")
        if "delivered_ids" in (d / "questions.jsonl").read_text("utf-8")
    ]
    assert sorted(kept) == ["historical-d2v3", "historical-nz", "historical-v1", "historical-v2"]


def test_the_committed_notes_match_the_study_counts() -> None:
    notes = history.load_notes(RESULTS)
    kinds = [n["kind"] for n in notes]
    assert (len(notes), kinds.count("wrong_gold"), kinds.count("unknowable_gold")) == (79, 52, 27)
    assert history.notes_problems(RESULTS, profile.LOCOMO) == []
    text = (RESULTS / history.NOTES_NAME).read_text("utf-8")
    assert text.splitlines()[0] == ",".join(history.NOTES_COLUMNS)
    assert all(len(row) == 4 for row in csv.reader(text.splitlines()))
    ctx = history.Context(RESULTS, profile.LOCOMO)
    pair = ctx.pair("d2v3", "nz", "all without notes")
    assert pair is not None and pair.questions == 1540 - 79 and (pair.gained, pair.lost) == (35, 35)


def test_the_readme_headline_numbers_come_from_the_committed_rows() -> None:
    ctx = history.Context(RESULTS, profile.LOCOMO)
    rows = ctx.rows("d2v3")
    assert (sum(bool(r["correct"]) for r in rows.values()), len(rows)) == (1292, 1540)
    nz = ctx.rows("nz")
    assert sum(bool(r["correct"]) for r in nz.values()) == 1301
    assert sum(bool(r["correct"]) for r in ctx.rows("d2").values()) == 1245
    assert sum(bool(r["correct"]) for r in ctx.rows("a9+adv-v2").values()) == 1597
    assert sum(bool(r["correct"]) for r in ctx.rows("o3").values()) == 1355


def test_the_readmes_say_where_a_number_cannot_be_reproduced() -> None:
    flat = " ".join(support.BENCHMARK_DOC.read_text("utf-8").split())
    assert flat.count("not reproducible from this folder") >= 6
    for fragment in (
        "22.5 percent",
        "17,660",
        "1.647 USD",
        "1.980 USD",
        "3.341 USD",
        "11.2 million",
    ):
        assert fragment not in flat
    locomo = " ".join((support.LOCOMO / "README.md").read_text("utf-8").split())
    assert "not reproducible from this folder" in locomo and "0.68 and 0.74" not in locomo


def reseal(directory: Path) -> None:
    """Write SHA256SUMS again after a test changed a file on purpose."""
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(directory).as_posix()}"
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def normal_export(tmp_path: Path, dataset: Path, name: str = "src") -> Path:
    source = support.instrument_run(support.synthetic_run(tmp_path / name, dataset))
    return export.export(
        source, tmp_path / f"out-{name}", f"20261123-abc1234-d2v3-{name}", dataset=dataset,
        smoke=False, env={}, preset="d2v3-llm", prices={}, hosts=[],
    )  # fmt: skip


def test_a_normal_export_keeps_the_manifest_bytes_and_a_historical_one_shortens_hashes(
    tmp_path: Path, dataset: Path
) -> None:
    source = support.instrument_run(support.synthetic_run(tmp_path / "src", dataset))
    normal = normal_export(tmp_path, dataset)
    assert (normal / "manifest.json").read_bytes() == (source / "manifest.json").read_bytes()
    assert len(json.loads((normal / "manifest.json").read_text("utf-8"))["dataset"]["sha256"]) == 64
    old = add_run(tmp_path, tmp_path / "old", dataset, "x", set())
    manifest = (old / "manifest.json").read_text("utf-8")
    assert (
        len(json.loads(manifest)["dataset"]["sha256"]) == 16
        and export.HEX64.search(manifest) is None
    )
    committed = "".join(p.read_text("utf-8") for p in RESULTS.glob("historical-*/manifest.json"))
    assert export.HEX64.search(committed) is None


def test_a_twin_run_hash_equals_the_hash_of_the_committed_source_manifest(
    tmp_path: Path, dataset: Path
) -> None:
    source = normal_export(tmp_path, dataset, "source")
    twin_run = support.instrument_run(support.synthetic_run(tmp_path / "twin", dataset))

    def link(manifest: dict[str, Any]) -> None:
        manifest["from_run"] = {
            "runId": source.name,
            "manifestSha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
        }

    manifest_path = twin_run / "manifest.json"
    data = json.loads(manifest_path.read_text("utf-8"))
    link(data)
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    twin = export.export(
        twin_run, tmp_path / "out-twin", "20261123-abc1234-d2v3-twin", dataset=dataset,
        smoke=False, env={}, preset="d2v3-llm", prices={}, hosts=[],
    )  # fmt: skip
    metrics = json.loads((twin / "metrics.json").read_text("utf-8"))
    full = hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
    recorded = metrics["reproducibility"]["sourceManifestSha256"]["value"]
    assert recorded == full[:16], "metrics.json holds the first 16 characters of the hash"
    kept = json.loads((twin / "manifest.json").read_text("utf-8"))["from_run"]["manifestSha256"]
    assert kept == full, "manifest.json keeps the full hash of the committed source manifest"
    assert (twin / "manifest.json").read_text("utf-8") == manifest_path.read_text("utf-8")


def edit_rows(directory: Path, change: Any) -> None:
    path = directory / "questions.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    reseal(directory)


def problems_of(directory: Path) -> list[str]:
    problems: list[str] = []
    verify.verify_run(directory, problems)
    return problems


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        (
            lambda rows: rows[0].update(answer="some free text of an answer"),
            "'answer' is not allowed",
        ),
        (
            lambda rows: rows[0].update(
                category="What did Maya say about the greyhound named Pepper in March?"
            ),
            "category must be a short name",
        ),
        (lambda rows: rows[0].update(correct="yes"), "correct must be true or false"),
        (lambda rows: rows[0].update(pool="many"), "pool must be a number"),
        (
            lambda rows: rows[0].update(delivered_ids=["a memory text with spaces"]),
            "delivered_ids must be a list of numbers or ids",
        ),
        (lambda rows: rows[0].update(split=7), "split must be a short name"),
    ],
)
def test_a_row_with_free_text_or_a_wrong_type_fails_even_when_resealed(
    results: Path, change: Any, fragment: str
) -> None:
    assert problems_of(results / "historical-a") == []
    edit_rows(results / "historical-a", change)
    assert any(fragment in p for p in problems_of(results / "historical-a")), problems_of(
        results / "historical-a"
    )


def test_the_row_check_accepts_the_rows_of_every_kind_that_the_exporter_writes(
    tmp_path: Path, dataset: Path
) -> None:
    final = normal_export(tmp_path, dataset)
    assert problems_of(final) == []
    row = {
        "id": "locomo-conv-26#3",
        "category": "multi-hop",
        "split": "dev",
        "correct": True,
        "all5": False,
        "rr": 0.5,
        "ranked": ["ssu-1", "answer_4be1b6b4_2"],
        "reader_tokens": [1, None],
    }
    assert stats.row_problems(row) == []
    assert stats.row_problems({**row, "question_type": "single-session-user"}) != [], (
        "no LoCoMo row names a question type: the exporter writes the field for LongMemEval only"
    )
    lme = {**row, "category": "single-session-user", "split": "all"}
    assert stats.row_problems({**lme, "question_type": "single-session-user"}, longmemeval) == []
    nulls = dict.fromkeys(("delivered_ids", "delivered", "pool", "reader_tokens", "judge_tokens"))
    assert stats.row_problems({**row, **nulls}) == []


def test_run_json_and_metrics_json_must_agree(results: Path) -> None:
    path = results / "historical-a" / "run.json"
    data = json.loads(path.read_text("utf-8"))
    assert data["historical"] is True
    data["historical"] = False
    path.write_text(json.dumps(data), encoding="utf-8")
    reseal(results / "historical-a")
    assert any(
        "run.json historical differs from metrics.json run.historical" in p
        for p in problems_of(results / "historical-a")
    )
    data["historical"], data["preset"] = True, "other"
    path.write_text(json.dumps(data), encoding="utf-8")
    reseal(results / "historical-a")
    assert any("run.json preset differs" in p for p in problems_of(results / "historical-a"))
    path.unlink()
    reseal(results / "historical-a")
    assert any("run.json is missing" in p for p in problems_of(results / "historical-a"))


def test_a_deleted_result_is_named_without_a_path(
    results: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = page_with(
        tmp_path,
        block_text("history", results, table="pairs"),
        "<!-- results:begin metrics run=historical-b section=size -->\n| Metric | Value |\n|---|---|\n<!-- results:end -->",
    )
    shutil.rmtree(results / "historical-b")
    problems, _, _ = verify.verify(results, [page])
    assert any("the result historical-b is missing" in p for p in problems)
    assert not any(str(tmp_path) in p or "/private/" in p for p in problems)
    assert verify.main(["--results", str(results), "--markdown", str(page)]) == 1
    assert str(tmp_path) not in capsys.readouterr().err


def test_a_missing_result_in_the_index_is_named(results: Path) -> None:
    index = results / "INDEX.md"
    index.write_text(
        "<!-- results:begin index -->\n"
        + "| "
        + " | ".join(tables.INDEX_COLUMNS)
        + " |\n|"
        + "---|" * len(tables.INDEX_COLUMNS)
        + "\n| [historical-gone](historical-gone/RESULTS.md) | "
        + " | ".join(["x"] * 17)
        + " |\n<!-- results:end -->\n",
        encoding="utf-8",
    )
    problems, _, _ = verify.verify(results, [index])
    assert any("the result historical-gone is missing" in p for p in problems)


def test_the_row_and_pair_caches_follow_the_files(results: Path) -> None:
    first = history.load_rows(results / "historical-a", "a")
    assert history.load_rows(results / "historical-a", "a") is first
    edit_rows(results / "historical-a", lambda rows: rows[0].update(correct=not rows[0]["correct"]))
    changed = history.load_rows(results / "historical-a", "a")
    assert changed is not first and changed[IDS[0]]["correct"] != first[IDS[0]]["correct"]
    outcomes = [(True, False), (False, True), (True, True)]
    assert history.cached_pair(outcomes) is history.cached_pair(list(outcomes))
    with pytest.raises(history.MissingRun, match="historical-nope is missing"):
        history.load_rows(results / "historical-nope", "nope")


def test_the_metric_column_reads_metrics_json(results: Path) -> None:
    spec = {
        "id": "m",
        "columns": ["Run", "Mean"],
        "types": ["text:cell", "metric:run:size.deliveredRows.mean"],
        "row": [{"cell": "A", "run": "a"}],
    }
    ctx = history.Context(results, profile.LOCOMO)
    table = history.rows_table(spec, ctx).splitlines()
    metrics = tables.load_metrics(results / "historical-a")
    assert table[2] == f"| A | {metrics['size']['deliveredRows']['mean']:.2f} |"


def test_a_historical_manifest_names_no_gateway_header(tmp_path: Path, dataset: Path) -> None:
    source = support.instrument_run(support.synthetic_run(tmp_path / "src", dataset))
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["reader"]["extra_header_names"] = ["x-private-gateway-header", "x-meter-role"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    final = export.export(
        source, tmp_path / "out", "historical-x", dataset=dataset, smoke=False, env={},
        preset="historical-x", prices={}, hosts=[], historical=True,
    )  # fmt: skip
    text = (final / "manifest.json").read_text("utf-8")
    assert "x-private-gateway-header" not in text and "x-meter-role" not in text
    assert json.loads(text)["reader"]["extra_header_names"] == ["<redacted>", "<redacted>"]
    kept = export.export(
        source, tmp_path / "out2", "20261123-abc1234-d2v3-llm", dataset=dataset, smoke=False,
        env={}, preset="d2v3-llm", prices={}, hosts=[],
    )  # fmt: skip
    assert "x-private-gateway-header" in (kept / "manifest.json").read_text("utf-8")
    committed = "".join(p.read_text("utf-8") for p in RESULTS.glob("historical-*/manifest.json"))
    assert "x-code" + "gate" not in committed and "x-meter-role" not in committed


CANON_LLM = "20261124-78be133-d2v3-llm"
CANON_RAW = "20261124-a986e17-d2v3-raw"


def test_a_run_name_that_starts_with_a_digit_is_a_canonical_run_id() -> None:
    root = Path("results")
    assert history.run_directory(root, "d2v3") == root / "historical-d2v3"
    assert history.run_directory(root, CANON_LLM) == root / CANON_LLM
    assert history.MissingRun(CANON_LLM).run_id == CANON_LLM
    assert history.MissingRun("nz").run_id == "historical-nz"


def test_a_metrics_file_without_the_historical_key_is_valid_and_not_historical(
    results: Path,
) -> None:
    metrics = tables.load_metrics(results / "historical-a")
    assert metrics is not None
    del metrics["run"]["historical"]
    assert schema.metrics_problems(metrics) == []
    run = results / "historical-a"
    (run / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    data = json.loads((run / "run.json").read_text("utf-8"))
    data["historical"] = False
    del data["historical"]
    (run / "run.json").write_text(json.dumps(data), encoding="utf-8")
    reseal(run)
    assert problems_of(run) == []
    selected = tables.select_runs(results, ("historical-a",))["historical-a"]
    assert selected is not None, "a run with no historical key counts as a normal run"
    data["historical"] = True
    (run / "run.json").write_text(json.dumps(data), encoding="utf-8")
    reseal(run)
    assert any("historical differs" in p for p in problems_of(run))


def test_the_two_canonical_runs_are_committed_with_the_documented_numbers() -> None:
    assert {CANON_LLM, CANON_RAW} <= {p.name for p in RESULTS.iterdir() if p.name[:1].isdigit()}
    ctx = history.Context(RESULTS, profile.LOCOMO)
    assert sum(bool(r["correct"]) for r in ctx.rows(CANON_LLM).values()) == 1301
    assert sum(bool(r["correct"]) for r in ctx.rows(CANON_RAW).values()) == 1244
    for name, preset, calls in ((CANON_LLM, "d2v3-llm", 411), (CANON_RAW, "d2v3-raw", 0)):
        run = json.loads((RESULTS / name / "run.json").read_text("utf-8"))
        metrics = json.loads((RESULTS / name / "metrics.json").read_text("utf-8"))
        assert run["preset"] == preset and run["smoke"] is False and not run.get("historical")
        assert metrics["calls"]["writePathLlmCalls"]["value"] == calls
        assert metrics["cost"]["pricePerMillion"]["reader"] == [0.1, 0.5]
        problems: list[str] = []
        verify.verify_run(RESULTS / name, problems)
        assert problems == []
        assert (
            sum(p.stat().st_size for p in (RESULTS / name).rglob("*") if p.is_file())
            < 2 * 1024 * 1024
        )
    selected = tables.select_runs(RESULTS, ("d2v3-raw", "d2v3-llm"))
    assert {k: v[0] for k, v in selected.items() if v} == {
        "d2v3-raw": CANON_RAW,
        "d2v3-llm": CANON_LLM,
    }


def test_the_canonical_pair_table_matches_the_shared_statistics() -> None:
    ctx = history.Context(RESULTS, profile.LOCOMO)
    found = ctx.pair(CANON_RAW, CANON_LLM, "all")
    assert found is not None and (found.gained, found.lost) == (112, 55)
    older = ctx.pair("d2v3", CANON_LLM, "all")
    assert older is not None and older.questions == 1540
    repeat = ctx.pair("nz", CANON_LLM, "all")
    assert repeat is not None and (repeat.gained, repeat.lost) == (44, 44)


def test_the_readme_states_the_trees_the_host_and_the_invalid_run() -> None:
    flat = " ".join((support.LOCOMO / "README.md").read_text("utf-8").split())
    assert "## Canonical results" in flat
    for fragment in (
        "`78be133`",
        "`a986e17`",
        "0.10 USD for each million prompt tokens",
        "The two corpora differ",
    ):
        assert fragment in flat
    assert "A first raw run on tree `78be133` was invalid, because its store was empty" in flat
    assert "Read its latency numbers as indicative" in flat
    assert "make no claim about the reason" in flat
    metrics = json.loads((RESULTS / CANON_LLM / "metrics.json").read_text("utf-8"))
    assert metrics["resources"]["quietHost"]["value"] is False
    raw = json.loads((RESULTS / CANON_RAW / "metrics.json").read_text("utf-8"))
    assert raw["resources"]["quietHost"]["value"] is True
