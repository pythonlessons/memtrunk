"""``export_run.py``: the committed form holds no dataset text, no host and stays small."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
stats = support.load_script("bench_stats")
export = support.load_script("export_run")
verify = support.load_script("verify_results")
tables = support.load_script("tables")

PRIVATE_HOST = "gateway.private-host.test"


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return support.mini_dataset(tmp_path / "locomo10.json")


def do_export(run: Path, out: Path, dataset: Path, **overrides: object) -> Path:
    options = {
        "dataset": dataset,
        "smoke": False,
        "env": {"git": {"commit": "abc1234", "dirty": False}},
        "preset": "d2v3",
        "prices": {"reader": (1.0, 5.0), "judge": (1.0, 5.0)},
        "hosts": [],
    } | overrides
    return export.export(run, out, "20261123-abc1234-d2v3", **options)  # type: ignore[arg-type]


def output_files(directory: Path) -> dict[str, str]:
    files = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        raw = path.read_bytes()
        files[path.relative_to(directory).as_posix().removesuffix(".gz")] = (
            gzip.decompress(raw) if path.suffix == ".gz" else raw
        ).decode("utf-8")
    return files


def dataset_strings(dataset: Path) -> list[str]:
    return sorted(set(export.strings_of(json.loads(dataset.read_text(encoding="utf-8")))))


def test_the_output_holds_no_dataset_text(tmp_path: Path, dataset: Path) -> None:
    run = support.synthetic_run(tmp_path / "run", dataset)
    final = do_export(run, tmp_path / "out", dataset)
    files = output_files(final)
    assert {
        "questions.jsonl",
        "summary.json",
        "manifest.json",
        "RESULTS.md",
        "SHA256SUMS",
    } <= files.keys()
    for name, text in files.items():
        for string in dataset_strings(dataset):
            for start in range(max(0, len(string) - 39)):
                assert string[start : start + 40] not in text, name
    for banned in ("Pepper", "greyhound", "verdict", "answer"):
        assert not any(banned in text for name, text in files.items() if name == "questions.jsonl")


def test_the_rows_hold_the_documented_fields(tmp_path: Path, dataset: Path) -> None:
    final = do_export(support.synthetic_run(tmp_path / "run", dataset), tmp_path / "out", dataset)
    rows = [
        json.loads(line) for line in (final / "questions.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(rows) == 8
    first = rows[0]
    assert first["id"] == "locomo-conv-26#0"
    assert (first["category"], first["split"], first["correct"]) == ("multi-hop", "dev", False)
    assert first["delivered_ids"] == [0, 5]
    assert first["reader_tokens"] == [900, 20]
    assert {row["split"] for row in rows} == {"dev", "held-out"}
    assert set(first) == {
        "id", "category", "split", "correct", "delivered_ids", "delivered", "pool", "kept",
        "formatted_chars", "reader_chars", "scorer_ms", "gold_total", "gold_kept",
        "reader_tokens", "judge_tokens",
    }  # fmt: skip


def test_the_export_passes_its_own_verification(tmp_path: Path, dataset: Path) -> None:
    final = do_export(support.synthetic_run(tmp_path / "run", dataset), tmp_path / "out", dataset)
    problems: list[str] = []
    verify.verify_run(final, problems)
    assert problems == []
    assert verify.main(["--run", str(final)]) == 0
    assert sum(p.stat().st_size for p in final.rglob("*") if p.is_file()) < 2 * 1024 * 1024


def test_a_log_with_dataset_text_is_refused(tmp_path: Path, dataset: Path) -> None:
    log = f"== stage read\nwarning: {support.TURNS[2]}\n"
    run = support.synthetic_run(tmp_path / "run", dataset, log=log)
    with pytest.raises(export.ExportError, match="holds dataset text"):
        do_export(run, tmp_path / "out", dataset)
    assert not (tmp_path / "out" / "20261123-abc1234-d2v3").exists()
    assert list((tmp_path / "out").iterdir()) == []


def test_a_leak_with_changed_spacing_is_refused(tmp_path: Path, dataset: Path) -> None:
    spaced = support.TURNS[0].replace(" ", "  ")
    run = support.synthetic_run(tmp_path / "run", dataset, log=f"{spaced}\n")
    with pytest.raises(export.ExportError, match="holds dataset text"):
        do_export(run, tmp_path / "out", dataset)


def test_a_piece_of_39_characters_passes_the_scan(dataset: Path) -> None:
    text = support.TURNS[0][:39] + "\n"
    assert export.leaked_piece(text, dataset_strings(dataset)) is None
    assert export.leaked_piece(support.TURNS[0][:40], dataset_strings(dataset)) is not None


def test_an_output_over_the_budget_is_refused(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stats, "RESULT_MAX_BYTES", 500)
    run = support.synthetic_run(tmp_path / "run", dataset)
    with pytest.raises(export.ExportError, match="above the budget of 2 MB"):
        do_export(run, tmp_path / "out", dataset)
    assert list((tmp_path / "out").iterdir()) == []


def test_the_host_is_replaced_by_the_example_name(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_QA_BASE_URL", f"https://{PRIVATE_HOST}/v1")
    log = f"== calling https://{PRIVATE_HOST}/v1/messages\nstatus 529\n"
    run = support.synthetic_run(tmp_path / "run", dataset, log=log)
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    manifest["note"] = PRIVATE_HOST
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    final = do_export(run, tmp_path / "out", dataset, hosts=export.endpoint_hosts())
    files = output_files(final)
    assert not any(PRIVATE_HOST in text for text in files.values())
    assert "llm.example.com" in files["logs/run_qa.log"]
    assert "llm.example.com" in files["manifest.json"]


def test_local_paths_are_removed_from_logs(tmp_path: Path, dataset: Path) -> None:
    run = tmp_path / "run"
    support.synthetic_run(
        run, dataset, log=f"started, log: {run}/run_qa.log\nhome {Path.home()}/x\n"
    )
    final = do_export(run, tmp_path / "out", dataset)
    text = output_files(final)["logs/run_qa.log"]
    assert str(run) not in text
    assert str(Path.home()) not in text
    assert "<run-dir>/run_qa.log" in text


def test_an_unfinished_run_is_refused(tmp_path: Path, dataset: Path) -> None:
    run = support.synthetic_run(tmp_path / "run", dataset)
    os.remove(run / "DONE")
    with pytest.raises(export.ExportError, match="not complete"):
        do_export(run, tmp_path / "out", dataset)


def test_a_question_that_the_dataset_lacks_is_refused(tmp_path: Path, dataset: Path) -> None:
    run = support.synthetic_run(tmp_path / "run", dataset)
    judge = run / "judge.jsonl"
    judge.write_text(
        judge.read_text("utf-8").replace("locomo-conv-26#0", "locomo-conv-99#0"), encoding="utf-8"
    )
    with pytest.raises(export.ExportError, match="the dataset does not"):
        do_export(run, tmp_path / "out", dataset)


def test_the_cost_comes_from_the_token_sums_and_the_prices(tmp_path: Path, dataset: Path) -> None:
    final = do_export(support.synthetic_run(tmp_path / "run", dataset), tmp_path / "out", dataset)
    cost = json.loads((final / "metrics.json").read_text("utf-8"))["cost"]
    assert cost["stages"]["reader"]["usd"]["value"] == pytest.approx(1.0 * 1.0 + 0.1 * 5.0)
    assert cost["stages"]["judge"]["usd"]["value"] == pytest.approx(1.5)
    assert cost["stages"]["ingestSummarizer"]["usd"]["value"] == 0.0
    assert cost["totalUsd"]["value"] == pytest.approx(3.0)
    unpriced = do_export(
        support.synthetic_run(tmp_path / "run2", dataset), tmp_path / "out2", dataset, prices={}
    )
    cost = json.loads((unpriced / "metrics.json").read_text("utf-8"))["cost"]
    assert cost["totalUsd"]["value"] is None and cost["totalUsd"]["nullReason"]


def test_the_summarizer_price_defaults_to_the_reader_price(tmp_path: Path, dataset: Path) -> None:
    source = support.synthetic_run(tmp_path / "run", dataset)
    manifest = json.loads((source / "manifest.json").read_text("utf-8"))
    manifest["write_path"]["summarizerCalls"] = 1
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (source / "summarizer_calls.jsonl").write_text(
        json.dumps(
            {
                "id": "c",
                "case": "x",
                "role": "consolidation",
                "ms": 5.0,
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "attempts": 1,
                "truncated": False,
                "ok": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    final = do_export(source, tmp_path / "out", dataset)
    metrics = json.loads((final / "metrics.json").read_text("utf-8"))
    assert metrics["cost"]["pricePerMillion"]["summarizer"] == [1.0, 5.0]
    assert metrics["cost"]["stages"]["ingestSummarizer"]["usd"]["value"] == pytest.approx(0.002)
    assert metrics["calls"]["writePathLlmCalls"]["value"] == 1


def test_the_index_row_is_added_and_replaced(tmp_path: Path, dataset: Path) -> None:
    final = do_export(support.synthetic_run(tmp_path / "run", dataset), tmp_path / "out", dataset)
    run = json.loads((final / "run.json").read_text("utf-8"))
    rows = stats.load_questions(final).values()
    index = tmp_path / "out" / "INDEX.md"
    for _ in range(2):
        export.append_index(
            index, run["run_id"], export.index_row(run, rows, tables.load_metrics(final))
        )
    text = index.read_text("utf-8")
    assert text.count(f"[{run['run_id']}]") == 1
    assert text.index("results:begin index") < text.index(run["run_id"]) < text.index("results:end")
    problems, directories, blocks = verify.verify(tmp_path / "out", [index])
    assert (problems, directories, blocks) == ([], 1, 1)


def test_price_options_are_checked() -> None:
    assert export.parse_prices(["reader=1,5", "judge=0.5,2.5"]) == {
        "reader": (1.0, 5.0),
        "judge": (0.5, 2.5),
    }
    assert export.parse_prices(["summarizer=1,5"]) == {"summarizer": (1.0, 5.0)}
    with pytest.raises(export.ExportError):
        export.parse_prices(["meter=1,5"])
