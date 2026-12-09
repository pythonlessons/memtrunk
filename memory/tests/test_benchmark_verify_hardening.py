"""The checks of verify_results that tie a result to its own record.

They cover the source of a twin, the closed names of a row, the recomputed host and cost fields,
and the one-line message for a result that is missing.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()
verify = support.load_script("verify_results")
render = support.load_script("render_results")
compare = support.load_script("compare_runs")
stats = support.load_script("bench_stats")
profiles = support.load_script("bench_profile")
build = support.load_script("metrics_build")

LOCOMO, LME = profiles.LOCOMO, profiles.LONGMEMEVAL
SOURCE = "20261101-abc1234-d2v3-raw"


@pytest.fixture(scope="module")
def smoke(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("smoke")
    done = subprocess.run(
        [
            "bash", str(support.LOCOMO / "run.sh"), "--smoke", "--yes", "--preset", "d2v3-raw",
            "--runs-dir", str(root / "runs"), "--results-dir", str(root / "results"),
        ],
        env={
            **os.environ, "MEMTRUNK_PYTHON": sys.executable, "MEMTRUNK_LOCOMO_POLL": "0.2",
            "MEMTRUNK_MEMORY_EXTENSIONS": "off",
        },
        capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    (found,) = (p for p in (root / "results").iterdir() if p.is_dir())
    return found


def reseal(directory: Path) -> None:
    sums = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(directory).as_posix()}"
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (directory / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def edit_json(path: Path, change: Any) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    change(value)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def problems_of(directory: Path) -> list[str]:
    found: list[str] = []
    verify.verify_run(directory, found)
    return found


def twin_folder(smoke: Path, tmp_path: Path) -> tuple[Path, Path, str]:
    """A results folder with a source result and a twin result that names it."""
    folder = tmp_path / "results"
    source, twin = folder / SOURCE, folder / "20261102-def5678-d2v3-raw"
    shutil.copytree(smoke, source)
    shutil.copytree(smoke, twin)
    full = hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()

    def name_the_source(manifest: dict[str, Any]) -> None:
        manifest["from_run"] = {"files": {}, "runId": SOURCE, "manifestSha256": full}

    def record_it(metrics: dict[str, Any]) -> None:
        origin = metrics["reproducibility"]
        origin["sourceRunId"] = {"value": SOURCE, "nullReason": None}
        origin["sourceManifestSha256"] = {"value": full[:16], "nullReason": None}

    for directory in (source, twin):

        def own_id(metrics: dict[str, Any], directory: Path = directory) -> None:
            metrics["run"]["runId"] = directory.name
            metrics["reproducibility"]["runId"] = directory.name

        edit_json(directory / "metrics.json", own_id)
        edit_json(directory / "run.json", lambda r, d=directory: r.update(run_id=d.name))
        reseal(directory)
    edit_json(twin / "manifest.json", name_the_source)
    edit_json(twin / "metrics.json", record_it)
    reseal(twin)
    return source, twin, full


def test_a_twin_that_names_its_source_consistently_is_accepted(smoke: Path, tmp_path: Path) -> None:
    source, twin, _ = twin_folder(smoke, tmp_path)
    assert problems_of(twin) == []
    assert problems_of(source) == []


def test_a_resealed_change_of_the_source_run_id_is_refused(smoke: Path, tmp_path: Path) -> None:
    _, twin, _ = twin_folder(smoke, tmp_path)
    edit_json(twin / "manifest.json", lambda m: m["from_run"].update(runId="20260101-zzz9999-raw"))
    reseal(twin)
    found = problems_of(twin)
    assert any(
        "reproducibility.sourceRunId differs from manifest.json from_run" in p for p in found
    )


def test_a_resealed_removal_of_from_run_is_refused(smoke: Path, tmp_path: Path) -> None:
    _, twin, _ = twin_folder(smoke, tmp_path)
    edit_json(twin / "manifest.json", lambda m: m.pop("from_run"))
    reseal(twin)
    found = problems_of(twin)
    assert any("sourceRunId differs" in p for p in found)
    assert any("sourceManifestSha256 differs" in p for p in found)


def test_a_manifest_hash_that_does_not_fit_the_source_result_is_refused(
    smoke: Path, tmp_path: Path
) -> None:
    _, twin, _ = twin_folder(smoke, tmp_path)
    other = "0" * 64
    edit_json(twin / "manifest.json", lambda m: m["from_run"].update(manifestSha256=other))
    edit_json(
        twin / "metrics.json",
        lambda m: m["reproducibility"]["sourceManifestSha256"].update(value=other[:16]),
    )
    reseal(twin)
    found = problems_of(twin)
    assert any("does not match from_run.manifestSha256" in p for p in found), found
    assert not any("differs from manifest.json" in p for p in found)


def test_a_source_that_is_not_in_the_folder_is_not_compared(smoke: Path, tmp_path: Path) -> None:
    source, twin, _ = twin_folder(smoke, tmp_path)
    shutil.rmtree(source)
    assert problems_of(twin) == []


def test_a_historical_source_is_not_compared_by_hash(smoke: Path, tmp_path: Path) -> None:
    source, twin, _ = twin_folder(smoke, tmp_path)
    edit_json(source / "manifest.json", lambda m: m.update(scrubbed=True))
    edit_json(source / "run.json", lambda r: r.update(historical=True))
    reseal(source)
    assert not any("source result" in p for p in problems_of(twin))
    edit_json(source / "run.json", lambda r: r.pop("historical"))
    reseal(source)
    assert any("source result" in p for p in problems_of(twin))


def test_the_source_hash_in_metrics_is_the_short_form(smoke: Path) -> None:
    origin = {"from_run": {"runId": "r", "manifestSha256": "ab" * 32}}
    section = build.reproducibility_section("run", "p", origin, {}, (), {})
    assert section["sourceManifestSha256"]["value"] == "ab" * 8
    assert build.SOURCE_HASH_LENGTH == 16


def test_the_run_record_must_state_every_field_but_historical(smoke: Path) -> None:
    metrics = json.loads((smoke / "metrics.json").read_text(encoding="utf-8"))
    found: list[str] = []
    verify.check_run_record(smoke, metrics, found)
    assert found == []
    for field in ("smoke", "mode"):
        broken = copy.deepcopy(metrics)
        del broken["run"][field]
        found = []
        verify.check_run_record(smoke, broken, found)
        assert any(f"differs from metrics.json run.{field}" in p for p in found), field
    plain = copy.deepcopy(metrics)
    plain["run"].pop("historical", None)
    found = []
    verify.check_run_record(smoke, plain, found)
    assert found == []


def test_a_missing_smoke_flag_is_not_read_as_false(smoke: Path, tmp_path: Path) -> None:
    """A result that is not a smoke run records ``smoke: false``. A metrics.json without the field
    must not pass for it, so only the field ``historical`` has a default."""
    copy_of = tmp_path / "result"
    shutil.copytree(smoke, copy_of)
    edit_json(copy_of / "run.json", lambda record: record.update(smoke=False))
    metrics = json.loads((copy_of / "metrics.json").read_text(encoding="utf-8"))
    metrics["run"]["smoke"] = False
    found: list[str] = []
    verify.check_run_record(copy_of, metrics, found)
    assert found == []
    del metrics["run"]["smoke"]
    verify.check_run_record(copy_of, metrics, found)
    assert any("run.json smoke differs from metrics.json run.smoke" in p for p in found)


@pytest.mark.parametrize(
    ("row", "wording"),
    [
        ({"id": "locomo-conv-26#4", "category": "novel"}, "category must be one of"),
        ({"id": "x", "category": "single-hop", "split": "somewhere"}, "split must be one of"),
        ({"id": "x", "category": "single-hop", "question_type": "multi-session"}, "question_type"),
    ],
)
def test_a_locomo_row_holds_only_the_closed_names(row: dict[str, Any], wording: str) -> None:
    assert any(wording in p for p in stats.row_problems(row, LOCOMO))


def test_the_closed_names_of_each_benchmark() -> None:
    for category in ("multi-hop", "temporal", "open-domain", "single-hop", "adversarial"):
        assert stats.row_problems({"category": category, "split": "dev"}, LOCOMO) == []
    assert stats.row_problems({"category": "single-hop", "split": "other"}, LOCOMO) == []
    ok = {"id": "longmemeval-q1#0", "category": "abstention", "split": "all"}
    assert stats.row_problems(ok | {"question_type": "multi-session"}, LME) == []
    assert stats.row_problems({"category": "multi-hop", "split": "all"}, LME)
    assert stats.row_problems(ok | {"question_type": "abstention"}, LME)
    assert stats.row_problems(ok | {"split": "dev"}, LME)
    assert stats.row_problems({"id": "a long id with 1 to 64 characters_#.-"}, LOCOMO) == []


def test_a_resealed_row_with_an_unknown_category_fails_the_check(
    smoke: Path, tmp_path: Path
) -> None:
    copy_of = tmp_path / "result"
    shutil.copytree(smoke, copy_of)
    lines = (copy_of / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0]) | {"category": "invented"}
    lines[0] = json.dumps(first, separators=(",", ":"))
    (copy_of / "questions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    reseal(copy_of)
    assert any("category must be one of the names of LoCoMo" in p for p in problems_of(copy_of))


def quiet_metrics(smoke: Path) -> dict[str, Any]:
    metrics = json.loads((smoke / "metrics.json").read_text(encoding="utf-8"))
    resources = metrics["resources"]
    resources["cpu"]["count"] = {"value": 8, "nullReason": None}
    for key in ("ingestStart", "recallStart"):
        resources["loadAverage"][key] = {"value": [1.0, 1.0, 1.0], "nullReason": None}
    resources["concurrentJobs"] = {"value": 0, "nullReason": None}
    resources["quietHost"] = build.quiet_host(8, [1.0, 1.0], 0)
    return metrics


def test_the_quiet_host_flag_is_recomputed_from_the_recorded_load(smoke: Path) -> None:
    metrics = quiet_metrics(smoke)
    assert metrics["resources"]["quietHost"]["value"] is True
    found: list[str] = []
    verify.check_resources("r", metrics, found)
    assert found == []
    lying = copy.deepcopy(metrics)
    lying["resources"]["quietHost"] = {"value": False, "nullReason": None}
    verify.check_resources("r", lying, found)
    assert any("quietHost does not follow its own rule" in p for p in found)
    busy = copy.deepcopy(metrics)
    busy["resources"]["concurrentJobs"] = {"value": 1, "nullReason": None}
    found = []
    verify.check_resources("r", busy, found)
    assert found, "another runner was active, so the host was not quiet"
    loaded = copy.deepcopy(metrics)
    loaded["resources"]["loadAverage"]["recallStart"]["value"] = [4.0, 1.0, 1.0]
    found = []
    verify.check_resources("r", loaded, found)
    assert found, "a load of half the CPU count is not quiet"


def test_a_result_with_a_false_quiet_host_flag_fails_the_check(smoke: Path, tmp_path: Path) -> None:
    copy_of = tmp_path / "result"
    shutil.copytree(smoke, copy_of)
    metrics = quiet_metrics(smoke)
    metrics["resources"]["quietHost"] = {"value": False, "nullReason": None}
    (copy_of / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    reseal(copy_of)
    assert any("quietHost does not follow its own rule" in p for p in problems_of(copy_of))


def test_the_quiet_host_rule_has_one_source() -> None:
    assert build.quiet_host(8, [3.9, 3.9], 0)["value"] is True
    assert build.quiet_host(8, [4.0, 1.0], 0)["value"] is False
    assert build.quiet_host(8, [1.0, 1.0], 2)["value"] is False
    assert build.quiet_host(None, [1.0, 1.0], 0)["value"] is None
    assert build.quiet_host(8, [1.0], 0)["nullReason"]


def priced_metrics(smoke: Path) -> dict[str, Any]:
    metrics = json.loads((smoke / "metrics.json").read_text(encoding="utf-8"))
    cost = metrics["cost"]
    cost["pricePerMillion"] = {"reader": [1.0, 2.0], "judge": [3.0, 4.0], "summarizer": [1.0, 2.0]}
    totals = []
    for stage, (prompt, completion) in {
        "ingestSummarizer": (1000, 500), "reader": (2000000, 1000000), "judge": (500, 500)
    }.items():  # fmt: skip
        role = "summarizer" if stage == "ingestSummarizer" else stage
        price = cost["pricePerMillion"][role]
        usd = round((prompt * price[0] + completion * price[1]) / 1_000_000, 6)
        cost["stages"][stage] = {
            "promptTokens": {"value": prompt, "nullReason": None},
            "completionTokens": {"value": completion, "nullReason": None},
            "usd": {"value": usd, "nullReason": None},
        }
        totals.append(usd)
    cost["totalUsd"] = {"value": round(sum(totals), 6), "nullReason": None}
    return metrics


def test_the_cost_is_recomputed_from_the_tokens_and_the_prices(smoke: Path) -> None:
    metrics = priced_metrics(smoke)
    found: list[str] = []
    verify.check_cost("r", metrics, found)
    assert found == []
    cheap = copy.deepcopy(metrics)
    cheap["cost"]["stages"]["reader"]["usd"]["value"] = 3.0
    found = []
    verify.check_cost("r", cheap, found)
    assert any("cost.reader.usd is 3.0" in p for p in found)
    rounded = copy.deepcopy(metrics)
    rounded["cost"]["stages"]["reader"]["usd"]["value"] += 0.0000015
    found = []
    verify.check_cost("r", rounded, found)
    assert found == [] or all("totalUsd" not in p for p in found)
    wrong_total = copy.deepcopy(metrics)
    wrong_total["cost"]["totalUsd"]["value"] += 1
    found = []
    verify.check_cost("r", wrong_total, found)
    assert any("totalUsd is not the sum of the stages" in p for p in found)
    unpriced = copy.deepcopy(metrics)
    unpriced["cost"]["pricePerMillion"]["judge"] = None
    found = []
    verify.check_cost("r", unpriced, found)
    assert any("cost.judge.usd has no price" in p for p in found)


def test_a_result_whose_cost_was_edited_fails_the_check(smoke: Path, tmp_path: Path) -> None:
    copy_of = tmp_path / "result"
    shutil.copytree(smoke, copy_of)
    metrics = priced_metrics(smoke)
    metrics["cost"]["stages"]["reader"]["usd"]["value"] = 0.5
    (copy_of / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    reseal(copy_of)
    assert any("cost.reader.usd" in p for p in problems_of(copy_of))


# --- a missing result ------------------------------------------------------------------------

RESULTS = support.LOCOMO / "results"


@pytest.fixture
def folder_without_a_result(tmp_path: Path) -> Path:
    shutil.copytree(RESULTS, tmp_path / "results")
    shutil.rmtree(tmp_path / "results" / "historical-a3")
    return tmp_path / "results"


def test_verify_names_a_missing_result_in_one_line_without_a_traceback(
    folder_without_a_result: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = folder_without_a_result
    status = verify.main(
        [
            "--results",
            str(results),
            "--markdown",
            str(results / "HISTORY.md"),
            str(results / "INDEX.md"),
        ]
    )
    error = capsys.readouterr().err
    assert status == 1 and "Traceback" not in error
    assert "historical-a3" in error and "is missing" in error
    assert all(len(line) < 400 for line in error.splitlines())


def test_the_history_check_reports_the_missing_result_as_a_problem(
    folder_without_a_result: Path,
) -> None:
    problems, _, _ = verify.verify(folder_without_a_result, [])
    assert any(p.startswith("HISTORY.md: the result historical-a3 is missing") for p in problems)


def test_an_index_row_of_a_missing_result_is_one_line(tmp_path: Path) -> None:
    shutil.copytree(RESULTS, tmp_path / "results")
    shutil.rmtree(tmp_path / "results" / "20261124-78be133-d2v3-llm")
    problems: list[str] = []
    verify.check_markdown([tmp_path / "results" / "INDEX.md"], tmp_path / "results", problems)
    assert problems and all("20261124-78be133-d2v3-llm" in p for p in problems[:1])
    assert all("Traceback" not in p for p in problems)


def test_render_names_a_missing_result_in_one_line(
    folder_without_a_result: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = render.main(["--results", str(folder_without_a_result), "--check"])
    error = capsys.readouterr().err
    assert status == 1 and "Traceback" not in error
    assert error.strip() == "render_results: the result historical-a3 is missing"


def test_compare_names_a_missing_result(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    present = RESULTS / "historical-a2"
    status = compare.main([str(tmp_path / "gone-1"), str(present)])
    assert status == 1
    assert capsys.readouterr().err.strip() == "error: the result gone-1 is missing"


def test_the_cost_tolerance_has_a_sharp_boundary(smoke: Path) -> None:
    metrics = priced_metrics(smoke)
    reader = metrics["cost"]["stages"]["reader"]["usd"]
    inside, beyond = 1.9e-6, 2.1e-6  # the rounding of a cost is 2e-6
    for shift, flagged in ((inside, False), (-inside, False), (beyond, True), (-beyond, True)):
        shifted = copy.deepcopy(metrics)
        shifted["cost"]["stages"]["reader"]["usd"]["value"] = reader["value"] + shift
        found: list[str] = []
        verify.check_cost("r", shifted, found)
        assert any("cost.reader.usd" in p for p in found) is flagged, shift


def test_a_readme_block_names_a_missing_result_in_one_line(tmp_path: Path) -> None:
    canonical = "20261124-78be133-d2v3-llm"
    shutil.copytree(RESULTS, tmp_path / "results")
    shutil.rmtree(tmp_path / "results" / canonical)
    problems: list[str] = []
    verify.check_markdown([support.LOCOMO / "README.md"], tmp_path / "results", problems)
    named = [p for p in problems if canonical in p and ("is missing" in p or "lacks" in p)]
    assert named and all(p.startswith("README.md:") and "\n" not in p for p in named)
    assert not [p for p in problems if "Traceback" in p or "FileNotFoundError" in p]


@pytest.mark.parametrize("file", ["metrics.json", "run.json", "summary.json", "questions.jsonl"])
def test_a_missing_canonical_file_names_the_result(
    file: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.copytree(RESULTS, tmp_path / "results")
    (tmp_path / "results" / "historical-a3" / file).unlink()
    results = tmp_path / "results"
    status = verify.main(["--results", str(results), "--markdown", str(results / "INDEX.md")])
    error = capsys.readouterr().err
    assert status == 1 and "Traceback" not in error and "historical-a3" in error
    assert all(len(line) < 300 for line in error.splitlines())
    status = render.main(["--results", str(results), "--check"])
    error = capsys.readouterr().err
    if file in ("metrics.json", "questions.jsonl"):
        assert status == 1 and "historical-a3" in error and "Traceback" not in error
        assert len(error.strip().splitlines()) == 1
    else:
        assert status == 0, "the tables do not read this file"


def test_the_missing_file_message_names_the_result_and_the_file() -> None:
    tables = support.load_script("tables")
    error = FileNotFoundError(
        2, "No such file", "/x/results/20261124-abc1234-d2v3-raw/metrics.json"
    )
    assert tables.missing_file_message(error) == (
        "the result 20261124-abc1234-d2v3-raw lacks metrics.json"
    )
    assert tables.missing_file_message(FileNotFoundError()) == "a result file is missing"


BAD_BLOCKS = [
    ("history benchmark=longmemeval table=no-such-table", "no-such-table"),
    ("history benchmark=longmemeval", "'table'"),
    ("history benchmark=no-such-benchmark table=retrieval-types", "no-such-benchmark"),
    ("metrics run=20261124-a986e17-retrieval-gate-on section=no-such-section", "no-such-section"),
]


@pytest.mark.parametrize(("block", "named"), BAD_BLOCKS)
def test_a_block_with_an_unknown_name_gives_one_line_and_exit_1(
    block: str, named: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lme = profiles.LONGMEMEVAL.folder / "results"
    results = tmp_path / "results"
    shutil.copytree(lme, results)
    page = tmp_path / "PAGE.md"
    modes = "<!-- results:begin modes benchmark=longmemeval presets=retrieval-gate-on -->\n\n<!-- results:end -->"
    page.write_text(
        f"# Page\n\n{modes}\n\n<!-- results:begin {block} -->\nold\n<!-- results:end -->\n"
    )
    status = render.main(
        ["--benchmark", "longmemeval", "--results", str(results), "--readme", str(page), "--check"]
    )
    error = capsys.readouterr().err
    assert status == 1 and "Traceback" not in error
    assert len(error.strip().splitlines()) == 1
    assert error.startswith("render_results: PAGE.md: the ") and "block (" in error
    assert named in error


def test_a_block_with_an_unknown_name_in_another_document_names_that_file(
    tmp_path: Path,
) -> None:
    page = tmp_path / "OTHER.md"
    text = "<!-- results:begin history benchmark=longmemeval table=zzz -->\nx\n<!-- results:end -->"
    with pytest.raises(render.BlockError, match="OTHER.md: the history block .*zzz"):
        render.generated_text(text, profiles.LONGMEMEVAL.folder / "results", page.name)


def shard_sources(count: int) -> list[dict[str, Any]]:
    return [
        {
            "files": {},
            "runId": f"{SOURCE}-shard{index}of{count}",
            "manifestSha256": f"{index:x}" * 64,
        }
        for index in range(1, count + 1)
    ]


def joined_twin(smoke: Path, tmp_path: Path, *, recorded: bool) -> Path:
    """A joined twin: the manifest lists its source shards in from_run_shards and holds no from_run."""
    twin = tmp_path / "20261102-def5678-d2v3-raw"
    shutil.copytree(smoke, twin)
    sources = shard_sources(3)
    section = build.reproducibility_section("run", "p", {"from_run_shards": sources}, {}, (), {})
    reason = section["sourceRunId"]["nullReason"]

    def own_id(metrics: dict[str, Any]) -> None:
        metrics["run"]["runId"] = metrics["reproducibility"]["runId"] = twin.name
        if recorded:
            metrics["reproducibility"]["sourceRunId"]["nullReason"] = reason
            metrics["reproducibility"]["sourceManifestSha256"]["nullReason"] = reason

    edit_json(twin / "metrics.json", own_id)
    edit_json(twin / "run.json", lambda r: r.update(run_id=twin.name))
    edit_json(twin / "manifest.json", lambda m: m.update(from_run_shards=sources))
    reseal(twin)
    return twin


def test_the_metrics_of_a_joined_twin_name_the_field_of_its_source_shards() -> None:
    manifest = {"from_run_shards": shard_sources(10)}
    section = build.reproducibility_section("run", "p", manifest, {}, (), {})
    for key in ("sourceRunId", "sourceManifestSha256"):
        assert section[key]["value"] is None
        assert "10 source shards" in section[key]["nullReason"]
        assert "from_run_shards" in section[key]["nullReason"]
    plain = build.reproducibility_section("run", "p", {}, {}, (), {})
    assert "from_run_shards" not in plain["sourceRunId"]["nullReason"]


def test_a_joined_twin_that_names_its_source_shards_is_accepted(
    smoke: Path, tmp_path: Path
) -> None:
    assert problems_of(joined_twin(smoke, tmp_path, recorded=True)) == []


def test_a_joined_twin_with_the_default_reason_is_refused(smoke: Path, tmp_path: Path) -> None:
    found = problems_of(joined_twin(smoke, tmp_path, recorded=False))
    assert any("does not name that field" in p and "from_run_shards" in p for p in found), found


@pytest.mark.parametrize(
    ("origin", "corpus"),
    [
        ({"value": "20261101-abc1234-raw", "nullReason": None}, "`20261101-abc1234-raw`"),
        (
            {"value": None, "nullReason": "the run copies 10 source shards: see from_run_shards"},
            "source shards",
        ),
        (
            {"value": None, "nullReason": "this run does not copy the corpus of another run"},
            "own ingest",
        ),
    ],
)
def test_the_corpus_cell_tells_a_source_run_source_shards_and_an_own_ingest_apart(
    origin: dict[str, Any], corpus: str
) -> None:
    assert support.load_script("history_tables").corpus_label(origin) == corpus
