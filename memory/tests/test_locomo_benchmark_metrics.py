"""The metrics bundle: shared helpers, schema, builder, tables, verifier and the side-by-side table.

No test reads the host. The runner writes the load average, the CPU count and the memory peak into
``stages.json``, and the builder reads only files. The tests write those files with stub values.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
su = support.load_script("stats_util")
schema = support.load_script("metrics_schema")
build = support.load_script("metrics_build")
tables = support.load_script("tables")
export = support.load_script("export_run")
verify = support.load_script("verify_results")
render = support.load_script("render_results")
run = support.load_script("bench_run")

SCHEMA_FILE = support.SHARED / "metrics.schema.json"
PRICES = {"reader": [1.0, 5.0], "judge": [1.0, 5.0]}
ABSTENTION = "LoCoMo category 5 is excluded by default"


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return support.mini_dataset(tmp_path / "locomo10.json")


def rows_of(run_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "id": json.loads(line)["id"],
            "category": "multi-hop",
            "split": support.load_script("bench_profile").locomo_split(json.loads(line)["id"]),
            "correct": json.loads(line)["correct"],
        }
        for line in (run_dir / "judge.jsonl").read_text("utf-8").splitlines()
    ]


def metrics_of(
    run_dir: Path, mode: str = "llm", preset: str = "d2v3-llm", prices: Any = PRICES
) -> dict[str, Any]:
    return build.build_metrics(
        run_dir, rows_of(run_dir), run_id="20261123-abc1234-d2v3-llm", benchmark="locomo",
        mode=mode, preset=preset, env={"git": {"commit": "abc", "dirty": False}},
        prices=prices, abstention_reason=ABSTENTION,
    )  # fmt: skip


@pytest.fixture
def full_run(tmp_path: Path, dataset: Path) -> Path:
    return support.instrument_run(support.synthetic_run(tmp_path / "run", dataset), mode="llm")


def test_percentile_is_nearest_rank() -> None:
    ordered = [float(n) for n in range(1, 11)]
    assert [su.percentile(ordered, p) for p in (50, 90, 95, 99, 100)] == [5, 9, 10, 10, 10]
    assert su.percentile([7.0], 50) == 7.0


def test_a_stat_of_nothing_is_null_with_a_reason() -> None:
    empty = su.stat([None, "x", True], "not recorded")
    assert empty["count"] == 0 and empty["p50"] is None and empty["nullReason"] == "not recorded"
    full = su.stat([1, 2, 3, 4], "unused")
    assert (full["count"], full["mean"], full["p50"], full["max"]) == (4, 2.5, 2.0, 4.0)
    assert full["nullReason"] is None


def test_a_null_scalar_needs_a_reason() -> None:
    assert su.scalar(3) == {"value": 3, "nullReason": None}
    with pytest.raises(ValueError):
        su.scalar(None)


def test_case_figures_merge_without_inventing_percentiles() -> None:
    one = {"count": 4, "mean": 2.0, "p50": 1.0, "p90": 3.0, "p95": 3.0, "p99": 3.0, "max": 3.0}
    two = {"count": 6, "mean": 4.0, "p50": 2.0, "p90": 8.0, "p95": 9.0, "p99": 9.0, "max": 9.0}
    assert su.merge_case_stats([one], "r")["p50"] == 1.0
    merged = su.merge_case_stats([one, two], "r")
    assert (merged["count"], merged["mean"], merged["max"]) == (10, 3.2, 9.0)
    assert merged["p50"] is None and merged["nullReason"]
    assert su.merge_case_stats([None, {"count": 0}], "gone")["nullReason"] == "gone"


def test_wilson_shares_match_the_percent_version() -> None:
    low, high = su.wilson(1292, 1540)
    assert (round(low * 100, 1), round(high * 100, 1)) == (82.0, 85.6)


def test_the_schema_file_is_the_one_the_code_builds() -> None:
    assert json.loads(SCHEMA_FILE.read_text("utf-8")) == schema.build_schema()


def test_a_built_bundle_validates(full_run: Path) -> None:
    assert schema.metrics_problems(metrics_of(full_run)) == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.pop("size"),
        lambda m: m["scores"]["overall"].pop("ci95"),
        lambda m: m["latencyMs"]["reader"].update(count="many"),
        lambda m: m["scores"]["overall"].update(accuracy=1.5),
        lambda m: m["run"].update(mode="hybrid"),
        lambda m: m["calls"].update(extra=1),
        lambda m: m.update(schemaVersion=1),
        lambda m: m["latencyMs"]["reader"].update(p50=-1.0),
        lambda m: m["resources"]["loadAverage"]["ingestStart"].update(value=[1.0, 2.0]),
    ],
)
def test_a_broken_bundle_fails_the_schema(full_run: Path, mutate: Any) -> None:
    metrics = metrics_of(full_run)
    mutate(metrics)
    assert schema.metrics_problems(metrics)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["cost"]["totalUsd"].update(value=None, nullReason=None),
        lambda m: m["store"]["databaseBytes"].update(nullReason="x"),
        lambda m: m["latencyMs"]["recallEndToEnd"].update(p50=99999.0),
        lambda m: m["latencyMs"]["reader"].update(nullReason="x"),
        lambda m: m["scores"]["overall"].update(accuracy=0.0),
    ],
)
def test_the_rules_that_a_schema_cannot_state_are_checked(full_run: Path, mutate: Any) -> None:
    metrics = metrics_of(full_run)
    assert schema.validate(metrics, schema.build_schema()) == []
    mutate(metrics)
    assert schema.semantic_problems(metrics)


def test_the_builder_computes_the_latency_blocks(full_run: Path) -> None:
    latency = metrics_of(full_run)["latencyMs"]
    recall = latency["recallEndToEnd"]
    assert (recall["count"], recall["mean"], recall["p50"], recall["max"]) == (8, 13.5, 13.0, 17.0)
    assert latency["reader"]["p50"] == 130.0 and latency["judge"]["max"] == 170.0
    assert latency["recallStages"]["gateScore"]["mean"] == 1.0
    assert latency["recallStages"]["render"]["p50"] == 0.5
    assert latency["recallStages"]["mcpOverhead"]["count"] == 8
    assert latency["chainPerQuestion"]["mean"] == pytest.approx(13.5 + 135.0 + 135.0)
    assert latency["ingestPerTurn"]["capture"]["count"] == 10
    assert latency["ingestPerTurn"]["capture"]["p50"] is None
    digest = latency["consolidationCall"]["consolidation"]
    assert (digest["count"], digest["max"]) == (2, 2000.0)
    assert (
        latency["consolidationCall"]["synthesis"]["nullReason"]
        == "no call of this role in this run"
    )
    assert "network-bound" in latency["basis"]


def test_the_builder_counts_calls_and_cost(full_run: Path) -> None:
    metrics = metrics_of(full_run)
    assert metrics["calls"]["writePathLlmCalls"]["value"] == 3
    assert metrics["calls"]["byRole"]["consolidation"]["value"] == 2
    assert metrics["calls"]["byRole"]["adjudicator"]["value"] == 1
    assert metrics["calls"]["retries"]["summarizer"]["value"] == 1
    assert metrics["calls"]["retries"]["reader"]["value"] == 1
    stage = metrics["cost"]["stages"]["ingestSummarizer"]
    assert stage["promptTokens"]["value"] == 3000 and stage["usd"]["value"] == pytest.approx(0.006)
    assert metrics["cost"]["totalUsd"]["value"] == pytest.approx(0.006 + 1.5 + 1.5)
    assert (
        metrics["cost"]["meterUsd"]["value"] is None and metrics["cost"]["meterUsd"]["nullReason"]
    )


def test_the_cost_of_a_run_leaves_out_the_calls_of_the_cases_it_loaded(full_run: Path) -> None:
    plain = metrics_of(full_run)
    assert "carriedSummarizerCalls" not in plain["cost"]
    assert "loaded from finished stores" not in plain["cost"]["basis"]
    path = full_run / "summarizer_calls.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row, case in zip(rows, ("old", "old", "new"), strict=True):
        row["case"] = case
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = json.loads((full_run / "manifest.json").read_text(encoding="utf-8"))
    manifest["reuse"] = {"mode": "auto", "requested": 2, "reused": [{"case": "old"}]}
    (full_run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    metrics = metrics_of(full_run)

    stage = metrics["cost"]["stages"]["ingestSummarizer"]
    assert stage["promptTokens"]["value"] == 1000 and stage["usd"]["value"] == pytest.approx(0.002)
    assert metrics["cost"]["totalUsd"]["value"] == pytest.approx(0.002 + 1.5 + 1.5)
    assert metrics["cost"]["carriedSummarizerCalls"] == 2
    assert "2 summarizer calls came with cases that this run loaded" in metrics["cost"]["basis"]
    assert metrics["calls"]["writePathLlmCalls"]["value"] == 3
    assert schema.metrics_problems(metrics) == []


def test_a_raw_run_shows_no_write_path_call_and_one_row_per_turn(
    tmp_path: Path, dataset: Path
) -> None:
    raw = support.instrument_run(support.synthetic_run(tmp_path / "raw", dataset), mode="raw")
    metrics = metrics_of(raw, mode="raw", preset="d2v3-raw")
    assert metrics["calls"]["writePathLlmCalls"]["value"] == 0
    assert metrics["cost"]["stages"]["ingestSummarizer"]["usd"]["value"] == 0.0
    assert metrics["store"]["rowsByTier"]["value"] == {"episodic": 10, "semantic": 0}
    assert metrics["store"]["turnsIngested"]["value"] == 10
    assert metrics["run"]["mode"] == "raw" and schema.metrics_problems(metrics) == []


def test_the_store_section_reads_the_ingest_rows(full_run: Path) -> None:
    store = metrics_of(full_run)["store"]
    assert store["rowsByTier"]["value"] == {"episodic": 22, "semantic": 4}
    assert (store["digestRows"]["value"], store["factRows"]["value"]) == (2, 4)
    assert store["databaseBytes"]["value"] == 2000
    assert store["embedding"]["dimension"]["value"] == 384
    assert store["embeddingRowsPerSecond"]["value"] == 50.0
    assert store["ingestWallSeconds"]["value"] == 4.0


def _checked(count: int) -> dict[str, Any]:
    return {"corpus": {"undigested_sessions": {"count": count, "session_ids": [], "reason": "r"}}}


def test_the_store_section_sums_the_undigested_sessions_of_the_cases() -> None:
    store = build.store_section([_checked(2), _checked(0), _checked(1)])
    assert store["undigestedSessions"] == {"value": 3, "nullReason": None}
    assert build.store_section([_checked(0)])["undigestedSessions"]["value"] == 0


@pytest.mark.parametrize("rows", [[], [{"id": "c"}], [{"corpus": {"measured": "raw"}}]])
def test_a_run_without_the_count_shows_it_as_null_with_a_reason(rows: list[Any]) -> None:
    node = build.store_section(rows)["undigestedSessions"]
    assert node == {"value": None, "nullReason": build.NO_UNDIGESTED_COUNT}


def test_the_undigested_count_is_an_optional_schema_key(full_run: Path) -> None:
    metrics = metrics_of(full_run)
    assert metrics["store"]["undigestedSessions"]["nullReason"] == build.NO_UNDIGESTED_COUNT
    assert schema.metrics_problems(metrics) == []
    del metrics["store"]["undigestedSessions"]
    assert schema.metrics_problems(metrics) == []
    metrics["store"]["undigestedSessions"] = {"value": "two", "nullReason": None}
    assert schema.metrics_problems(metrics)
    metrics["store"]["undigestedSessions"] = {"value": -1, "nullReason": None}
    assert schema.metrics_problems(metrics)


@pytest.mark.parametrize(
    ("load", "cores", "quiet"),
    [(0.5, 4, True), (1.9, 4, True), (2.0, 4, False), (8.0, 4, False), (0.9, 1, False)],
)
def test_quiet_host_follows_the_load_and_the_cpu_count(
    tmp_path: Path, dataset: Path, load: float, cores: int, quiet: bool
) -> None:
    source = support.instrument_run(
        support.synthetic_run(tmp_path / "run", dataset), load1=load, cores=cores
    )
    resources = metrics_of(source)["resources"]
    assert resources["quietHost"]["value"] is quiet
    assert (
        resources["cpu"]["count"]["value"] == cores
        and resources["cpu"]["model"]["value"] == "Test CPU"
    )
    assert resources["peakRssMiB"]["recall"]["value"] == 200.0
    assert resources["loadAverage"]["recallStart"]["value"][0] == load
    assert resources["concurrentJobs"]["value"] == 0


def test_a_run_without_stages_has_null_resources_with_reasons(
    tmp_path: Path, dataset: Path
) -> None:
    source = support.synthetic_run(tmp_path / "run", dataset)
    resources = metrics_of(source)["resources"]
    assert resources["quietHost"]["value"] is None and resources["quietHost"]["nullReason"]
    assert resources["peakRssMiB"]["ingest"]["nullReason"] == build.NOT_RECORDED


def test_a_historical_run_validates_with_not_recorded(tmp_path: Path, dataset: Path) -> None:
    old = support.synthetic_run(tmp_path / "run", dataset)
    manifest = json.loads((old / "manifest.json").read_text("utf-8"))
    manifest.pop("write_path")
    (old / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    metrics = metrics_of(old)
    assert schema.metrics_problems(metrics) == []
    assert metrics["latencyMs"]["reader"]["nullReason"] == build.NOT_RECORDED
    assert (
        metrics["latencyMs"]["consolidationCall"]["consolidation"]["nullReason"]
        == build.NOT_RECORDED
    )
    assert metrics["calls"]["writePathLlmCalls"]["nullReason"] == build.NOT_RECORDED
    assert metrics["cost"]["totalUsd"]["value"] is None


def test_the_builder_never_reads_the_host(full_run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("the builder must not probe the host")

    monkeypatch.setattr(os, "getloadavg", refuse)
    monkeypatch.setattr(os, "cpu_count", refuse)
    monkeypatch.setattr(platform, "system", refuse)
    monkeypatch.setattr(platform, "processor", refuse)
    monkeypatch.setattr(subprocess, "run", refuse)
    assert metrics_of(full_run)["resources"]["cpu"]["count"]["value"] == 4


def test_the_bundle_leaks_no_path_and_no_host(full_run: Path) -> None:
    text = json.dumps(metrics_of(full_run))
    assert str(full_run) not in text and str(Path.home()) not in text
    assert "/Us" + "ers/" not in text


def test_the_config_hash_follows_the_settings(full_run: Path) -> None:
    first = metrics_of(full_run)["reproducibility"]["configHash"]
    manifest = json.loads((full_run / "manifest.json").read_text("utf-8"))
    manifest["settings"]["seed"] = 5
    (full_run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert metrics_of(full_run)["reproducibility"]["configHash"] != first
    assert len(first) == 16


def test_tables_render_each_leaf_kind() -> None:
    assert tables.leaf_text(su.scalar(None, "why")) == "null (why)"
    assert tables.leaf_text(su.scalar([0.5, 1.0, 2.0])) == "[0.500, 1.000, 2.000]"
    assert tables.leaf_text(su.scalar({"a": 1, "b": 2})) == "a 1, b 2"
    assert tables.leaf_text(su.null_stat("gone")) == "n=0 (null: gone)"
    assert tables.leaf_text(su.stat([1, 2, 3], "x")).startswith("n=3 mean=2.000 p50=2.000")
    assert tables.cell("a|b\nc") == "a/b c"


def test_a_metrics_block_lists_every_leaf_of_its_section(full_run: Path) -> None:
    metrics = metrics_of(full_run)
    block = tables.metrics_block("run-x", metrics, "latency")
    assert block.startswith("<!-- results:begin metrics run=run-x section=latency -->")
    assert "`recallStages.gateScore`" in block and block.endswith("<!-- results:end -->")
    assert set(tables.SECTIONS) == {
        "latency",
        "size",
        "cost",
        "calls",
        "store",
        "resources",
        "reproducibility",
    }


def committed(
    results: Path,
    tmp_path: Path,
    dataset: Path,
    name: str,
    preset: str,
    *,
    smoke: bool = False,
    load: float = 0.5,
) -> Path:
    mode = tables.mode_of_preset(preset)
    source = support.instrument_run(
        support.synthetic_run(tmp_path / f"src-{name}", dataset), mode=mode, load1=load
    )
    summary = json.loads((source / "summary.json").read_text("utf-8"))
    summary["smoke"] = smoke
    (source / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return export.export(
        source, results, name, dataset=dataset, smoke=False, env={"git": {"commit": "abc", "dirty": False}},
        preset=preset, prices={"reader": (1.0, 5.0), "judge": (1.0, 5.0)}, hosts=[],
    )  # fmt: skip


def test_the_modes_table_says_no_run_yet_when_nothing_is_committed(tmp_path: Path) -> None:
    table = tables.modes_table(tmp_path / "none", ("d2v3-raw", "d2v3-llm"))
    lines = table.splitlines()
    assert lines[0].startswith("| Mode | Preset | Questions | Accuracy %")
    assert "| raw | `d2v3-raw` | no run yet | -" in lines[2]
    assert "| llm | `d2v3-llm` | no run yet | -" in lines[3]


def test_the_modes_table_shows_the_newest_non_smoke_run_of_each_preset(
    tmp_path: Path, dataset: Path
) -> None:
    results = tmp_path / "results"
    committed(results, tmp_path, dataset, "20261120-aaaaaaa-d2v3-raw", "d2v3-raw")
    committed(results, tmp_path, dataset, "20261122-bbbbbbb-d2v3-raw", "d2v3-raw")
    committed(results, tmp_path, dataset, "20261123-ccccccc-d2v3-raw-smoke", "d2v3-raw", smoke=True)
    committed(results, tmp_path, dataset, "20261121-ddddddd-d2v3-llm", "d2v3-llm", load=9.0)
    table = tables.modes_table(results, ("d2v3-raw", "d2v3-llm"))
    raw_row, llm_row = table.splitlines()[2:]
    assert (
        "`20261122-bbbbbbb-d2v3-raw`" in raw_row
        and "aaaaaaa" not in raw_row
        and "ccccccc" not in raw_row
    )
    assert "| 0 | 0.00 |" in raw_row
    assert "| 3 | 0.0060 |" in llm_row and "(host not quiet)" in llm_row
    assert "| 13.0 / 17.0" in raw_row


def test_a_subset_is_named_in_its_table_row(tmp_path: Path, dataset: Path) -> None:
    source = support.instrument_run(support.synthetic_run(tmp_path / "src", dataset), mode="raw")
    manifest = json.loads((source / "manifest.json").read_text("utf-8"))
    manifest["settings"] = {"seed": 3, "limit": 4}
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    final = export.export(
        source,
        tmp_path / "results",
        "20261123-abc1234-d2v3-raw",
        dataset=dataset,
        smoke=False,
        env={},
        preset="d2v3-raw",
        prices={},
        hosts=[],
    )
    assert "subset: limit 4, seed 3" in tables.modes_table(final.parent, ("d2v3-raw",))


def test_render_results_writes_and_checks_the_generated_files(
    tmp_path: Path, dataset: Path
) -> None:
    results = tmp_path / "results"
    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n\n" + tables.modes_block("locomo", ("d2v3-raw", "d2v3-llm"), results) + "\n\nend\n",
        encoding="utf-8",
    )
    assert render.refresh(results, readme, check=True)
    assert render.refresh(results, readme) and not render.refresh(results, readme, check=True)
    committed(results, tmp_path, dataset, "20261122-bbbbbbb-d2v3-raw", "d2v3-raw")
    assert render.refresh(results, readme, check=True) != []
    render.refresh(results, readme)
    assert "`20261122-bbbbbbb-d2v3-raw`" in readme.read_text("utf-8")
    assert readme.read_text("utf-8").startswith("intro\n") and readme.read_text("utf-8").endswith(
        "end\n"
    )
    assert "Generated by `scripts/render_results.py`" in (results / "RESULTS.md").read_text("utf-8")
    assert "second raw rows per turn" not in (results / "RESULTS.md").read_text("utf-8")
    assert "two raw rows per turn" in (results / "RESULTS.md").read_text("utf-8")


def test_render_results_refuses_a_readme_without_a_block(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("no block\n", encoding="utf-8")
    with pytest.raises(ValueError, match="modes block"):
        render.refresh(tmp_path / "results", readme)


def resign(directory: Path) -> None:
    """Write SHA256SUMS again after a test changed a file on purpose."""
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(directory).as_posix()}"
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def exported(tmp_path: Path, dataset: Path) -> Path:
    return committed(
        tmp_path / "results", tmp_path, dataset, "20261122-bbbbbbb-d2v3-llm", "d2v3-llm"
    )


def test_an_exported_run_passes_every_check(exported: Path) -> None:
    problems: list[str] = []
    verify.verify_run(exported, problems)
    assert problems == []
    assert verify.main(["--run", str(exported)]) == 0
    text = (exported / "RESULTS.md").read_text("utf-8")
    for section in tables.SECTIONS:
        assert f"section={section} -->" in text


def edit_metrics(exported: Path, change: Any) -> None:
    path = exported / "metrics.json"
    data = json.loads(path.read_text("utf-8"))
    change(data)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    resign(exported)


def problems_of(exported: Path) -> list[str]:
    problems: list[str] = []
    verify.verify_run(exported, problems)
    return problems


def test_a_missing_metrics_file_fails(exported: Path) -> None:
    (exported / "metrics.json").unlink()
    resign(exported)
    assert any("metrics.json is missing" in p for p in problems_of(exported))


def test_a_missing_key_fails_the_schema(exported: Path) -> None:
    edit_metrics(exported, lambda m: m["store"].pop("databaseBytes"))
    assert any("databaseBytes" in p for p in problems_of(exported))


def test_a_wrong_type_fails_the_schema(exported: Path) -> None:
    edit_metrics(exported, lambda m: m["calls"]["byRole"].update(reader="eight"))
    assert any("byRole.reader" in p for p in problems_of(exported))


def test_a_score_that_does_not_recompute_fails(exported: Path) -> None:
    def change(m: dict[str, Any]) -> None:
        m["scores"]["overall"]["correct"] += 1
        m["scores"]["overall"]["accuracy"] = round(
            m["scores"]["overall"]["correct"] / m["scores"]["overall"]["questions"], 6
        )

    edit_metrics(exported, change)
    assert any("scores.overall does not match questions.jsonl" in p for p in problems_of(exported))


def test_a_changed_metrics_table_fails(exported: Path, tmp_path: Path) -> None:
    text = (exported / "RESULTS.md").read_text("utf-8")
    forged = text.replace("n=8 mean=13.500", "n=8 mean=12.500", 1)
    assert forged != text
    (exported / "RESULTS.md").write_text(forged, encoding="utf-8")
    problems: list[str] = []
    verify.check_markdown([exported / "RESULTS.md"], exported.parent, problems)
    assert any("latency table does not match metrics.json" in p for p in problems)


def test_a_stale_modes_table_fails_until_it_is_rendered_again(
    exported: Path, tmp_path: Path
) -> None:
    results = exported.parent
    page = tmp_path / "README.md"
    page.write_text(
        tables.modes_block("locomo", ("d2v3-raw", "d2v3-llm"), tmp_path / "empty") + "\n",
        encoding="utf-8",
    )
    problems: list[str] = []
    verify.check_markdown([page], results, problems)
    assert any("modes table is out of date" in p for p in problems)
    page.write_text(
        tables.modes_block("locomo", ("d2v3-raw", "d2v3-llm"), results) + "\n", encoding="utf-8"
    )
    problems = []
    verify.check_markdown([page], results, problems)
    assert problems == []


def test_an_index_row_that_disagrees_with_metrics_fails(exported: Path, tmp_path: Path) -> None:
    results = exported.parent
    run = json.loads((exported / "run.json").read_text("utf-8"))
    rows = support.load_script("bench_stats").load_questions(exported)
    metrics = tables.load_metrics(exported)
    export.append_index(
        results / "INDEX.md", exported.name, export.index_row(run, rows.values(), metrics)
    )
    problems, _, blocks = verify.verify(results, [results / "INDEX.md"])
    assert problems == [] and blocks == 1
    index = results / "INDEX.md"
    index.write_text(
        index.read_text("utf-8").replace("| llm | 8 |", "| raw | 8 |"), encoding="utf-8"
    )
    problems, _, _ = verify.verify(results, [index])
    assert any("Mode is 'raw'" in p for p in problems)


@pytest.mark.timeout(300)
def test_the_committed_folder_still_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert verify.main([]) == 0
    assert "ok" in capsys.readouterr().out


def test_the_committed_readme_and_results_are_current() -> None:
    results = support.LOCOMO / "results"
    assert render.refresh(results, support.LOCOMO / "README.md", check=True) == []


def test_the_export_refuses_a_bundle_that_breaks_the_schema(
    tmp_path: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = build.build_metrics

    def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        data = real(*args, **kwargs)
        data.pop("calls")
        return data

    monkeypatch.setattr(export.metrics_build, "build_metrics", broken)
    source = support.instrument_run(support.synthetic_run(tmp_path / "src", dataset))
    with pytest.raises(export.ExportError, match="does not match its schema"):
        export.export(
            source,
            tmp_path / "out",
            "20261123-abc1234-d2v3-llm",
            dataset=dataset,
            smoke=False,
            env={},
            preset="d2v3-llm",
            prices={},
            hosts=[],
        )
    assert list((tmp_path / "out").iterdir()) == [] if (tmp_path / "out").exists() else True


def test_the_exported_metrics_hold_no_dataset_text(tmp_path: Path, dataset: Path) -> None:
    source = support.instrument_run(support.synthetic_run(tmp_path / "src", dataset))
    final = export.export(
        source,
        tmp_path / "out",
        "20261123-abc1234-d2v3-llm",
        dataset=dataset,
        smoke=False,
        env={},
        preset="d2v3-llm",
        prices={},
        hosts=[],
    )
    text = (final / "metrics.json").read_text("utf-8") + (final / "RESULTS.md").read_text("utf-8")
    for turn in (*support.TURNS, support.SHORT_TURN):
        assert turn[:30] not in text


def test_a_raw_preset_with_consolidate_or_a_summarizer_variable_is_refused(tmp_path: Path) -> None:
    def write(name: str, args: str, env: str = "") -> Path:
        (tmp_path / f"{name}.toml").write_text(
            f'name = "{name}"\nrunner = "run_qa"\nargs = [{args}]\n[env]\n{env}\n', encoding="utf-8"
        )
        return tmp_path

    with pytest.raises(run.ConfigError, match="must not pass --consolidate"):
        run.load_preset("x-raw", write("x-raw", '"--consolidate"'))
    with pytest.raises(run.ConfigError, match="must pass --consolidate"):
        run.load_preset("x-llm", write("x-llm", '"--speakers", "name"'))
    with pytest.raises(run.ConfigError, match="MEMORY_SUMMARIZER_PROVIDER"):
        run.load_preset(
            "y-raw",
            write("y-raw", '"--speakers", "name"', 'MEMORY_SUMMARIZER_PROVIDER = "extractive"'),
        )
    assert run.load_preset("z-raw", write("z-raw", '"--speakers", "name"')).mode == "raw"


def test_the_shipped_presets_have_the_right_modes() -> None:
    modes = {
        name: run.load_preset(name).mode for name in ("d2v3-raw", "d2v3-llm", "d2", "a10", "grid")
    }
    assert modes == {"d2v3-raw": "raw", "d2v3-llm": "llm", "d2": "llm", "a10": "llm", "grid": "llm"}
    raw, llm = run.load_preset("d2v3-raw"), run.load_preset("d2v3-llm")
    assert "--consolidate" not in raw.args and "--consolidate" in llm.args
    assert [a for a in llm.args if a != "--consolidate"] == list(raw.args)
    assert raw.env == llm.env and not [k for k in raw.env if k.startswith("MEMORY_SUMMARIZER_")]
    assert not (support.LOCOMO / "config" / "presets" / "d2v3.toml").exists()


def test_a_stray_summarizer_variable_never_reaches_a_raw_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "MEMORY_SUMMARIZER_API_KEY",
        "MEMORY_SUMMARIZER_PROVIDER",
        "MEMORY_SUMMARIZER_BASE_URL",
    ):
        monkeypatch.setenv(name, "x")
    preset = run.load_preset("d2v3-raw")
    env = run.runner_environment(preset, None, smoke=False)
    assert not [name for name in env if name.startswith("MEMORY_SUMMARIZER_")]
    assert {"MEMORY_SUMMARIZER_API_KEY", "MEMORY_SUMMARIZER_PROVIDER"} <= set(
        run.ignored_variables(preset, None, smoke=False)
    )


def test_the_default_preset_is_the_llm_headline() -> None:
    assert run.build_parser().parse_args([]).preset == "d2v3-llm"


def test_the_docs_name_the_schema_and_the_caveats() -> None:
    assert (support.SHARED / "metrics.schema.json").is_file()
    readme = (support.LOCOMO / "README.md").read_text("utf-8")
    assert "benchmarks/_shared/metrics.schema.json" in readme and "network-bound" in readme
    assert "second copy of each raw turn" in readme and "two raw rows per" in readme


RUN_SH = support.LOCOMO / "run.sh"


def smoke(
    preset: str, runs: Path, results: Path, extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "MEMTRUNK_PYTHON": sys.executable, "MEMTRUNK_LOCOMO_POLL": "0.2"} | (
        extra or {}
    )
    return subprocess.run(
        ["bash", str(RUN_SH), "--smoke", "--yes", "--preset", preset, "--runs-dir", str(runs), "--results-dir", str(results)],
        env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False,
    )  # fmt: skip


@pytest.mark.timeout(120)
def test_the_smoke_flow_emits_and_verifies_metrics_for_both_modes(tmp_path: Path) -> None:
    runs, results = tmp_path / "runs", tmp_path / "results"
    # A stray summarizer variable must not turn a raw run into a refused one: the runner drops it.
    raw = smoke("d2v3-raw", runs, results, {"MEMORY_SUMMARIZER_PROVIDER": "extractive"})
    llm = smoke("d2v3-llm", runs, results)
    assert raw.returncode == 0, raw.stdout + raw.stderr
    assert llm.returncode == 0, llm.stdout + llm.stderr
    assert (
        "ignored inherited variables" in raw.stdout and "MEMORY_SUMMARIZER_PROVIDER" in raw.stdout
    )
    found = {p.name.split("-d2v3-")[1].split("-")[0]: p for p in results.iterdir() if p.is_dir()}
    assert set(found) == {"raw", "llm"}
    raw_metrics, llm_metrics = (tables.load_metrics(found[m]) for m in ("raw", "llm"))
    assert raw_metrics and llm_metrics
    assert raw_metrics["run"]["mode"] == "raw" and llm_metrics["run"]["mode"] == "llm"
    assert raw_metrics["calls"]["writePathLlmCalls"]["value"] == 0
    assert raw_metrics["store"]["rowsByTier"]["value"] == {"episodic": 17}
    assert schema.metrics_problems(raw_metrics) == [] and schema.metrics_problems(llm_metrics) == []
    assert raw_metrics["scores"] == llm_metrics["scores"]
    markdown = [
        results / "INDEX.md",
        results / "RESULTS.md",
        *(p / "RESULTS.md" for p in found.values()),
    ]
    assert verify.main(["--results", str(results), "--markdown", *map(str, markdown)]) == 0
    index = (results / "INDEX.md").read_text("utf-8")
    assert index.count("| raw |") == 1 and index.count("| llm |") == 1
    assert "no run yet" in (results / "RESULTS.md").read_text("utf-8")


def edit_json(path: Path, change: Any) -> None:
    data = json.loads(path.read_text("utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def rewrite_rows(path: Path, change: Any) -> None:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    for index, row in enumerate(rows):
        change(index, row)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def assert_write_path_null(metrics: dict[str, Any], fragment: str) -> None:
    assert schema.metrics_problems(metrics) == []
    calls, cost = metrics["calls"], metrics["cost"]
    for node in (
        calls["writePathLlmCalls"], calls["byRole"]["consolidation"], calls["byRole"]["adjudicator"],
        calls["retries"]["summarizer"], calls["failures"]["summarizer"],
        cost["stages"]["ingestSummarizer"]["promptTokens"], cost["stages"]["ingestSummarizer"]["usd"],
        cost["totalUsd"],
    ):  # fmt: skip
        assert node["value"] is None and fragment in node["nullReason"]
    digest = metrics["latencyMs"]["consolidationCall"]["consolidation"]
    assert digest["count"] == 0 and fragment in digest["nullReason"]
    assert calls["byRole"]["reader"]["value"] == 8


def test_a_missing_call_file_gives_null_not_zero(full_run: Path) -> None:
    (full_run / "summarizer_calls.jsonl").unlink()
    assert_write_path_null(metrics_of(full_run), "missing or short")


def test_a_short_call_file_gives_null_not_a_low_count(full_run: Path) -> None:
    path = full_run / "summarizer_calls.jsonl"
    path.write_text(
        "".join(path.read_text("utf-8").splitlines(keepends=True)[:2]), encoding="utf-8"
    )
    assert_write_path_null(metrics_of(full_run), "holds 2 rows but the manifest counts 3")


def test_an_ingest_run_that_did_not_complete_gives_null(full_run: Path) -> None:
    def stop(data: dict[str, Any]) -> None:
        data["stages"]["ingest"]["runs"][0]["completed"] = False

    edit_json(full_run / "stages.json", stop)
    assert_write_path_null(metrics_of(full_run), "did not complete")


def test_a_complete_run_and_a_raw_run_without_a_file_keep_their_numbers(
    full_run: Path, tmp_path: Path, dataset: Path
) -> None:
    assert metrics_of(full_run)["calls"]["writePathLlmCalls"]["value"] == 3
    raw = support.instrument_run(support.synthetic_run(tmp_path / "raw", dataset), mode="raw")
    assert not (raw / "summarizer_calls.jsonl").exists()
    assert metrics_of(raw, mode="raw")["calls"]["writePathLlmCalls"]["value"] == 0


def test_the_cost_basis_and_the_meter_reason_are_honest(full_run: Path) -> None:
    cost = metrics_of(full_run)["cost"]
    assert "reader endpoint and the reader model" in cost["basis"]
    assert cost["meterUsd"]["nullReason"] == "the bundle does not read the loopback meter"


def test_a_stage_that_did_not_run_is_null_not_zero(full_run: Path) -> None:
    def zero(index: int, row: dict[str, Any]) -> None:
        row["timings"]["gate_score"] = 0.0
        if index in (1, 2, 3):
            row["timings"]["query_embed"] = 0.0

    rewrite_rows(full_run / "recall.jsonl", zero)
    stages = metrics_of(full_run)["latencyMs"]["recallStages"]
    assert stages["gateScore"]["count"] == 0 and stages["gateScore"]["nullReason"] == build.NOT_RUN
    assert stages["queryEmbed"]["count"] == 4
    assert stages["total"]["count"] == 8 and stages["render"]["count"] == 8


def test_a_run_without_timings_says_not_recorded_for_the_stages(
    tmp_path: Path, dataset: Path
) -> None:
    stages = metrics_of(support.synthetic_run(tmp_path / "run", dataset))["latencyMs"][
        "recallStages"
    ]
    assert stages["gateScore"]["nullReason"] == build.NOT_RECORDED


def set_runners(run_dir: Path, value: Any) -> None:
    def change(data: dict[str, Any]) -> None:
        for name in ("ingest", "recall", "read", "judge"):
            for entry in data["stages"][name]["runs"]:
                entry["concurrentRunners"] = value

    edit_json(run_dir / "stages.json", change)


def test_quiet_host_needs_no_other_runner(full_run: Path) -> None:
    assert metrics_of(full_run)["resources"]["quietHost"]["value"] is True
    set_runners(full_run, {"value": 1, "nullReason": None})
    resources = metrics_of(full_run)["resources"]
    assert resources["quietHost"]["value"] is False and resources["concurrentJobs"]["value"] == 1


def test_quiet_host_is_null_when_the_runner_count_is_missing(full_run: Path) -> None:
    set_runners(full_run, {"value": None, "nullReason": "not measured"})
    metrics = metrics_of(full_run)
    assert (
        metrics["resources"]["quietHost"]["value"] is None
        and schema.metrics_problems(metrics) == []
    )
    assert tables.quiet_note(metrics) == " (host load unknown)"
    assert tables.mode_row("d2v3-llm", ("run-x", metrics))[9].endswith("(host load unknown)")


def test_os_and_python_carry_a_reason_when_missing(tmp_path: Path, dataset: Path) -> None:
    metrics = metrics_of(support.synthetic_run(tmp_path / "run", dataset))
    for key in ("os", "python"):
        node = metrics["resources"][key]
        assert node["value"] is None and node["nullReason"] == build.NOT_RECORDED
    assert schema.metrics_problems(metrics) == []


def test_small_costs_show_enough_digits() -> None:
    node = su.scalar
    assert tables.usd_text(node(0.006)) == "0.0060" and tables.usd_text(node(0.00004)) == "0.0000"
    assert tables.usd_text(node(0.0)) == "0.00" and tables.usd_text(node(0.01)) == "0.01"
    assert (
        tables.usd_text(node(12.3456)) == "12.35" and tables.usd_text(su.scalar(None, "x")) == "n/a"
    )


@pytest.mark.parametrize("damage", ["drop-size", "drop-run", "truncate"])
def test_a_malformed_metrics_file_gives_messages_not_a_crash(exported: Path, damage: str) -> None:
    path = exported / "metrics.json"
    if damage == "truncate":
        path.write_text(path.read_text("utf-8")[:200], encoding="utf-8")
    else:
        edit_metrics(exported, lambda m: m.pop("size" if damage == "drop-size" else "run"))
    resign(exported)
    results = exported.parent
    page = results / "page.md"
    page.write_text(
        tables.metrics_block(
            exported.name, tables.valid_metrics(exported) or {"latencyMs": {}}, "latency"
        )
        if tables.valid_metrics(exported)
        else f"<!-- results:begin metrics run={exported.name} section=latency -->\n| Metric | Value |\n|---|---|\n<!-- results:end -->\n"
        + tables.modes_block("locomo", ("d2v3-llm",), results)
        + "\n",
        encoding="utf-8",
    )
    problems, _, _ = verify.verify(results, [page])
    assert problems
    assert verify.main(["--results", str(results), "--markdown", str(page)]) == 1
    assert verify.main(["--run", str(exported)]) == 1
    assert tables.select_runs(results, ("d2v3-llm",))["d2v3-llm"] is None


def test_run_sh_names_the_mode_choice_for_consolidate(capsys: pytest.CaptureFixture[str]) -> None:
    assert run.main(["--preset", "d2v3-raw", "--consolidate"]) == 2
    error = capsys.readouterr().err
    assert "not an option of run.sh" in error and "d2v3-llm" in error and "d2v3-raw" in error
    with pytest.raises(SystemExit) as stop:
        run.main(["--nope"])
    assert stop.value.code == 2


def test_the_docs_match_the_code() -> None:
    flat = " ".join((support.LOCOMO / "README.md").read_text("utf-8").split())
    sentence = "The latency numbers come from in-process timers. The latency of an LLM host is network-bound."
    assert sentence in flat and "loopback" not in sentence
    assert "A run through `run.sh` does not stop on such a variable" in flat
    assert "`run.sh` drops every inherited `MEMORY_*` variable" in flat
    assert "No other runner was running" in flat and "(host load unknown)" in flat
    assert "The resolution is 5 percent for times from 0.01 ms to 100,000 ms" in flat
    assert (
        "not tamper-evident" in flat and "A `raw` run makes no call, so an open stage entry" in flat
    )
    assert (
        "or that ran and rounds to 0.000 ms, is left out" in flat and "`approximate: true`" in flat
    )
    assert "A run that you stopped and resumed has an ingest run that did not complete" in flat
    changelog = (support.REPOSITORY / "CHANGELOG.md").read_text("utf-8")
    assert "`d2v3` is now `d2v3-llm`. There is no alias." in changelog
    assert "timingHistograms" in changelog
