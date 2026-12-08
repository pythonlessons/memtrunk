"""The estimate, the package size projection and the results folder of the DolphinBench runner.

No test makes a model call or a network call. The runs are fake run directories in a temporary
folder. The one test that needs a DolphinBench clone skips when ``DOLPHINBENCH_ROOT`` is unset.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks.dolphinbench import __main__ as cli  # noqa: E402
from memtrunk_benchmarks.dolphinbench import ledger, partial, report, rundir  # noqa: E402

TEXT_MARKER = "PERSONA-TEXT-MARKER-5e0d9b21"
CREATED = datetime(2026, 11, 23, 9, 30, tzinfo=UTC)
CLEAN_TREE = ("abc1234", False)
TOTALS = {"morgan": {"sessions": 2, "tests": 2}, "alex": {"sessions": 1, "tests": 1}}
MEASURED = {
    "morgan": {
        "sessions": 3400,
        "tests": 200,
        "session_chars": 2_377_318,
        "test_chars": 33_828,
        "tool_bytes": 28_926,
        "test_tool_bytes": [28_926] * 200,
    },
    "alex": {
        "sessions": 5011,
        "tests": 200,
        "session_chars": 2_478_505,
        "test_chars": 31_470,
        "tool_bytes": 19_669,
        "test_tool_bytes": [19_669] * 200,
    },
    "riley": {
        "sessions": 5128,
        "tests": 200,
        "session_chars": 2_465_849,
        "test_chars": 67_571,
        "tool_bytes": 23_673,
        "test_tool_bytes": [23_673] * 200,
    },
}


def ledger_row(phase: str, persona: str, interaction: str, nano: int) -> dict[str, Any]:
    return {
        "t": "2026-11-23T09:00:00.000+00:00",
        "phase": phase,
        "persona": persona,
        "interaction": interaction,
        "attempt": 1,
        "model": "claude-haiku-5-5",
        "role": "agent",
        "status": 200,
        "input": 100,
        "output": 20,
        "cache_read": 0,
        "cache_write": 0,
        "cost_nano": nano,
        "cost_usd": nano / ledger.NANO,
        "basis": "usage",
        "ms": 10.0,
        "error": None,
    }


def _save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _evidence(persona: str, interaction: str) -> dict[str, Any]:
    call = {"id": "c1", "name": "calendar_list", "arguments": {"day": "mon"}}
    messages = [
        {"role": "system", "content": "system text"},
        {"role": "user", "content": f"{TEXT_MARKER} asks about {persona} {interaction}"},
        {"role": "assistant", "content": "looking", "tool_calls": [call], "usage": {}},
        {"role": "tool", "tool_call_id": "c1", "content": f"{TEXT_MARKER} result"},
        {"role": "assistant", "content": f"{TEXT_MARKER} answer", "usage": {}},
    ]
    return {"settings": {}, "row": {"messages": messages, "duration_ms": 12.5}, "attempts": []}


def _partial_rows(base: Path, outcomes: dict[tuple[str, str], str]) -> list[dict[str, Any]]:
    rows = []
    for (persona, test_id), outcome in outcomes.items():
        row = {
            "schema": 1,
            "persona": persona,
            "test_id": test_id,
            "outcome": outcome,
            "lower": outcome == "passed",
            "upper": outcome != "failed",
            "judge_called": outcome == "undecided",
            "checks": [],
        }
        _save(base / "partial" / persona / f"{test_id}.json", row)
        rows.append(row)
    return rows


def make_run(
    base: Path,
    *,
    grading: str = "partial",
    done: bool = True,
    submission: bool = False,
    package_marker: bool = True,
) -> rundir.RunConfig:
    """A finished fake run: a clone manifest, a config, evidence, a ledger and grades."""
    clone, run_dir = base / "clone", base / "run"
    output = run_dir / "output"
    sources = {name: {"sessions": c["sessions"], "tests": c["tests"]} for name, c in TOTALS.items()}
    _save(clone / "manifest.json", {"sources": sources})
    run_dir.mkdir(parents=True)
    options = {"model": "claude-haiku-5-5", "memory_mode": "hooks", "arm": "memtrunk"}
    (run_dir / "run.yaml").write_text(
        rundir.render_config(clone, output, options), encoding="utf-8"
    )
    _save(output / "run.json", {"version": 1, "release": "r" * 64, "configuration": {"a": 1}})
    state = {"schema": 1, "status": "done", "stage": "done", "grading": grading}
    _save(output / "state.json", state | {"budget_usd": 5, "started_utc": "t", "pid": 1})
    rows = []
    for persona, counts in TOTALS.items():
        for number in range(1, counts["sessions"] + 1):
            _save(output / "ingestion" / persona / f"{number:06d}.json", _evidence(persona, "i"))
            rows.append(ledger_row("ingestion", persona, f"{number:06d}", 20_000))
        for number in range(1, counts["tests"] + 1):
            _save(output / "tests" / persona / f"{number:03d}.json", _evidence(persona, "t"))
            rows.append(ledger_row("tests", persona, f"{number:03d}", 30_000))
    (output / "ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (output / "run.log").write_text("== stage ingest\n== done\n", encoding="utf-8")
    outcomes = {
        ("morgan", "001"): "passed",
        ("morgan", "002"): "failed",
        ("alex", "001"): "undecided",
    }
    if grading == "partial":
        _save(
            output / "partial" / "summary.json", partial.summarize(_partial_rows(output, outcomes))
        )
    else:
        for (persona, test_id), outcome in outcomes.items():
            checks = [{"check": 0, "passed": outcome == "passed"}]
            _save(output / "grades" / persona / f"{test_id}.json", {"checks": checks})
    if submission:
        with zipfile.ZipFile(output / "submission.zip", "w") as archive:
            for name in report.PACKAGE_FILES:
                archive.writestr(name, "{}")
        if package_marker:
            (output / report.PACKAGE_MARKER).write_text("", encoding="utf-8")
    if done:
        (output / "DONE").write_text("", encoding="utf-8")
    return rundir.load_config(run_dir / "run.yaml")


@pytest.fixture(autouse=True)
def _tree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "tree_info", lambda: CLEAN_TREE)


def collect(config: rundir.RunConfig, tmp_path: Path, **options: Any) -> Path:
    return report.collect(config, results_dir=tmp_path / "results", now=CREATED, **options)


def files_of(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_the_estimate_labels_every_figure_and_leaves_the_judge_without_a_price() -> None:
    figures = report.estimate(MEASURED, "claude-haiku-5-5")
    text = report.format_estimate(figures)
    assert figures["label"] == "ESTIMATE" and figures["memory_usd"] == 0.0
    assert figures["total_low_usd"] < figures["total_high_usd"]
    for phase in figures["phases"].values():
        assert phase["label"] == "ESTIMATE" and phase["low_usd"] < phase["high_usd"]
    assert all(line.startswith("ESTIMATE") for line in text.splitlines() if "USD" in line)
    assert "ESTIMATE ingestion:" in text and "ESTIMATE tests:" in text
    assert "ESTIMATE memory processing: 0.00 USD" in text
    judge = next(line for line in text.splitlines() if line.startswith("Judge:"))
    assert "price is not known" in judge and "at most 610 calls" in judge
    assert figures["judge"] == {
        "price_known": False,
        "max_calls": 610,
        "note": figures["judge"]["note"],
    }
    assert figures["assumptions"] and "No call was made" in text


def test_the_estimate_follows_the_price_table_and_the_tool_size() -> None:
    small = {"p": {**MEASURED["alex"], "tool_bytes": 1_000, "test_tool_bytes": [1_000] * 200}}
    large = {"p": {**MEASURED["alex"], "tool_bytes": 20_000}}
    low = report.estimate(small, "claude-haiku-5-5")["phases"]["ingestion"]["low_usd"]
    high = report.estimate(large, "claude-haiku-5-5")["phases"]["ingestion"]["low_usd"]
    assert high > low > 0
    with pytest.raises(ledger.UnknownModel):
        report.estimate(small, "no-such-model")


def test_the_projection_shows_that_the_measured_ingestion_file_can_pass_the_limit() -> None:
    files = report.package_projection(MEASURED)["files"]
    ingestion, tests = files["ingestion.json"], files["tests.json"]
    assert ingestion["label"] == "ESTIMATE" and ingestion["limit_bytes"] == 512 * 1024 * 1024
    assert ingestion["low_bytes"] < report.WARN_BYTES < ingestion["high_bytes"]
    assert ingestion["warn"] and ingestion["over_limit"]
    assert not tests["warn"] and not tests["over_limit"]
    lines = report.format_projection(report.package_projection(MEASURED))
    assert "WARNING" in lines[0] and "passes the limit" in lines[0]
    assert "WARNING" not in lines[1] and all(line.startswith("ESTIMATE") for line in lines)


def test_a_small_release_projects_no_warning() -> None:
    small = {
        name: {**item, "sessions": 10, "tests": 2, "test_tool_bytes": [100, 100]}
        for name, item in MEASURED.items()
    }
    files = report.package_projection(small)["files"]
    assert not any(item["warn"] for item in files.values())


def test_partial_collect_writes_the_folder_with_a_partial_name_and_never_a_valid_flag(
    tmp_path: Path,
) -> None:
    folder = collect(make_run(tmp_path), tmp_path)
    assert folder.name == "2026-11-23-abc1234-claude-haiku-5-5-memtrunk-partial"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["leaderboard_valid"] is False and manifest["grading"] == "partial"
    assert manifest["incomplete"] is False and manifest["full_run"] is True
    assert manifest["tree"] == {"sha": "abc1234", "dirty": False}
    assert manifest["release_digest"] == "r" * 64 and len(manifest["identity_digest"]) == 64
    assert manifest["options"] == {
        "model": "claude-haiku-5-5",
        "memory_mode": "hooks",
        "arm": "memtrunk",
    }
    assert manifest["cost_usd"]["ingestion"] == pytest.approx(3 * 20_000 / 1e9)
    assert manifest["cost_usd"]["tests"] == pytest.approx(3 * 30_000 / 1e9)
    assert manifest["created_utc"].startswith("2026-11-23T09:30:00")
    assert manifest["env_names_set"] == {"recorded_during_the_run": False, "names": {}}
    assert (folder / "summary.json").read_bytes() == (
        tmp_path / "run" / "output" / "partial" / "summary.json"
    ).read_bytes()
    results = (folder / "RESULTS.md").read_text()
    assert results.splitlines()[0] == partial.BANNER
    assert results == partial.render_markdown(json.loads((folder / "summary.json").read_text()))


def test_the_folder_name_adds_dirty_and_incomplete() -> None:
    options = {"model": "claude-haiku-5-5", "arm": "memtrunk"}
    assert report.folder_name(options, "judged", CREATED, ("f00d", False)) == (
        "2026-11-23-f00d-claude-haiku-5-5-memtrunk"
    )
    assert report.folder_name(options, "partial", CREATED, ("f00d", True)) == (
        "2026-11-23-f00d-claude-haiku-5-5-memtrunk-partial-dirty"
    )
    assert report.folder_name(options, "judged", CREATED, ("f00d", True), incomplete=True) == (
        "2026-11-23-f00d-claude-haiku-5-5-memtrunk-incomplete-dirty"
    )


def test_the_results_folder_holds_no_persona_text_no_evidence_and_no_package(
    tmp_path: Path,
) -> None:
    folder = collect(make_run(tmp_path, grading="judged", submission=True), tmp_path)
    assert files_of(folder) == [
        "RESULTS.md",
        "SHA256SUMS",
        "cost.json",
        "logs/ledger.jsonl.gz",
        "logs/run.log.gz",
        "manifest.json",
        "summary.json",
        "tests.jsonl",
    ]
    for name in files_of(folder):
        raw = (folder / name).read_bytes()
        raw = gzip.decompress(raw) if name.endswith(".gz") else raw
        assert TEXT_MARKER.encode() not in raw
    rows = [json.loads(line) for line in (folder / "tests.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert set(rows[0]) == {
        "persona",
        "test_id",
        "outcome",
        "passed",
        "cost_usd",
        "latency_ms",
        "assistant_turns",
        "tools",
    }
    assert rows[0] | {"cost_usd": 0} == {
        "persona": "alex",
        "test_id": "001",
        "outcome": "failed",
        "passed": False,
        "cost_usd": 0,
        "latency_ms": 12.5,
        "assistant_turns": 2,
        "tools": ["calendar_list"],
    }
    assert rows[0]["cost_usd"] == pytest.approx(30_000 / 1e9)


def test_sha256sums_matches_every_file_and_the_index_gets_one_row(tmp_path: Path) -> None:
    results = tmp_path / "results"
    folder = collect(make_run(tmp_path), tmp_path)
    sums = (folder / "SHA256SUMS").read_text().splitlines()
    listed = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in sums}
    assert sorted(listed) == [n for n in files_of(folder) if n != "SHA256SUMS"]
    for name, digest in listed.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    index = (results / "INDEX.md").read_text().splitlines()
    assert index[0].startswith("| Folder |") and len(index) == 3
    assert folder.name in index[2] and "| partial | false | true |" in index[2]


def test_a_second_collect_into_the_same_folder_is_refused(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    collect(config, tmp_path)
    with pytest.raises(rundir.RunError, match="exists"):
        collect(config, tmp_path)
    assert (tmp_path / "results" / "INDEX.md").read_text().count("\n") == 3


def test_an_unfinished_run_is_refused_and_an_allowed_one_says_incomplete_everywhere(
    tmp_path: Path,
) -> None:
    config = make_run(tmp_path, done=False)
    with pytest.raises(rundir.RunError, match="not finished"):
        collect(config, tmp_path)
    assert not (tmp_path / "results").exists()
    folder = collect(config, tmp_path, allow_incomplete=True)
    assert "incomplete" in folder.name
    assert (folder / "RESULTS.md").read_text().startswith(report.INCOMPLETE_BANNER)
    assert json.loads((folder / "manifest.json").read_text())["incomplete"] is True
    assert json.loads((folder / "summary.json").read_text())["incomplete"] is True
    assert json.loads((folder / "cost.json").read_text())["incomplete"] is True
    assert "| false | false |" in (tmp_path / "results" / "INDEX.md").read_text()


def test_a_judged_run_with_a_valid_package_is_valid_and_without_one_it_is_not(
    tmp_path: Path,
) -> None:
    valid = collect(make_run(tmp_path / "a", grading="judged", submission=True), tmp_path)
    manifest = json.loads((valid / "manifest.json").read_text())
    summary = json.loads((valid / "summary.json").read_text())
    assert manifest["leaderboard_valid"] is True and summary["leaderboard_valid"] is True
    assert (summary["tests"], summary["graded"], summary["passed"], summary["failed"]) == (
        3,
        3,
        1,
        2,
    )
    assert "NOT LEADERBOARD VALID" not in (valid / "RESULTS.md").read_text()
    missing = collect(make_run(tmp_path / "b", grading="judged"), tmp_path / "other")
    summary = json.loads((missing / "summary.json").read_text())
    assert summary["leaderboard_valid"] is False and "marker is missing" in summary["reason"]
    assert (missing / "RESULTS.md").read_text().startswith("NOT LEADERBOARD VALID")


def test_a_package_with_the_wrong_files_or_no_zip_format_is_not_valid(tmp_path: Path) -> None:
    config = make_run(tmp_path, grading="judged")
    assert "missing" in report.zip_problem(config.file("submission.zip"))
    config.file("submission.zip").write_bytes(b"not a zip")
    assert "not a readable archive" in report.zip_problem(config.file("submission.zip"))
    with zipfile.ZipFile(config.file("submission.zip"), "w") as archive:
        archive.writestr("ingestion.json", "{}")
    assert "exactly" in report.zip_problem(config.file("submission.zip"))


def test_a_partial_run_is_never_valid_even_with_a_package_in_the_directory(tmp_path: Path) -> None:
    config = make_run(tmp_path, grading="partial", submission=True)
    manifest = json.loads((collect(config, tmp_path) / "manifest.json").read_text())
    assert manifest["leaderboard_valid"] is False


def test_the_partial_summary_of_an_unfinished_evaluate_is_built_from_the_saved_rows(
    tmp_path: Path,
) -> None:
    config = make_run(tmp_path, done=False)
    config.file("partial/summary.json").unlink()
    folder = collect(config, tmp_path, allow_incomplete=True)
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["tests"] == 3 and summary["incomplete"] is True
    assert summary["leaderboard_valid"] is False
    for path in config.output.glob("partial/*/*.json"):
        path.unlink()
    again = collect(config, tmp_path / "second", allow_incomplete=True)
    summary = json.loads((again / "summary.json").read_text())
    assert summary["tests"] == 0 and summary["leaderboard_valid"] is False
    assert (again / "RESULTS.md").read_text().splitlines()[0] == report.INCOMPLETE_BANNER


def test_collect_needs_a_state_file_and_records_the_names_that_the_run_saw(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    _save(config.file("env.json"), {"names": {"AZURE_OPENAI_ENDPOINT": False}})
    manifest = json.loads((collect(config, tmp_path) / "manifest.json").read_text())
    assert manifest["env_names_set"]["names"] == {"AZURE_OPENAI_ENDPOINT": False}
    config.file("state.json").unlink()
    with pytest.raises(rundir.RunError, match="never started"):
        collect(config, tmp_path / "x")


def test_a_run_with_missing_evidence_is_not_a_full_run(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    next(config.output.glob("ingestion/morgan/*.json")).unlink()
    manifest = json.loads((collect(config, tmp_path) / "manifest.json").read_text())
    assert manifest["full_run"] is False
    assert manifest["evidence"]["ingestion"] == {"morgan": 1, "alex": 1}


def test_the_estimate_command_prints_the_figures_from_a_probe(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(report, "probe_release", lambda clone, *, cwd: {"personas": MEASURED})
    assert cli.main(["estimate", "--dolphinbench", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "ESTIMATE ingestion:" in text and "Judge: the price is not known" in text
    assert cli.main(["estimate", "--dolphinbench", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "ESTIMATE"


@pytest.mark.skipif(not os.environ.get("DOLPHINBENCH_ROOT"), reason="DOLPHINBENCH_ROOT is unset")
def test_the_probe_of_the_real_release_matches_the_measured_figures(tmp_path: Path) -> None:
    clone = Path(os.environ["DOLPHINBENCH_ROOT"])
    probe = report.probe_release(clone, cwd=tmp_path)
    assert probe["model_calls"] == 0 and set(probe["personas"]) == {"morgan", "alex", "riley"}
    for name, measured in MEASURED.items():
        item = probe["personas"][name]
        assert item["tool_bytes"] == measured["tool_bytes"]
        assert (item["sessions"], item["tests"]) == (measured["sessions"], measured["tests"])
    figures = report.estimate(probe["personas"], "claude-haiku-5-5")
    assert 0 < figures["total_low_usd"] < figures["total_high_usd"]


def read(folder: Path, name: str) -> Any:
    return json.loads((folder / name).read_text(encoding="utf-8"))


def assert_not_valid_anywhere(folder: Path, reason: str | None = None) -> None:
    manifest, summary = read(folder, "manifest.json"), read(folder, "summary.json")
    assert manifest["leaderboard_valid"] is False and summary["leaderboard_valid"] is False
    results = (folder / "RESULTS.md").read_text(encoding="utf-8")
    assert "leaderboard_valid: true" not in results.lower()
    if reason:
        assert reason in manifest["leaderboard_reason"]


def test_a_tampered_partial_summary_that_says_valid_is_false_everywhere(tmp_path: Path) -> None:
    config = make_run(tmp_path, grading="partial", submission=True)
    path = config.file("partial/summary.json")
    path.write_text(json.dumps(json.loads(path.read_text()) | {"leaderboard_valid": True}))
    folder = collect(config, tmp_path)
    assert_not_valid_anywhere(folder, "partial grading never gives")
    assert (folder / "RESULTS.md").read_text().splitlines()[0] == partial.BANNER


def test_the_partial_guard_holds_even_when_every_other_condition_is_met(tmp_path: Path) -> None:
    config = make_run(tmp_path, grading="partial", submission=True)
    assert report.package_problem(config) is None
    assert report.leaderboard_verdict(config, "partial", incomplete=False)[0] is False
    assert report.leaderboard_verdict(config, "judged", incomplete=False)[0] is True


def test_a_judged_run_with_a_leftover_zip_and_no_package_marker_is_not_valid(
    tmp_path: Path,
) -> None:
    config = make_run(tmp_path, grading="judged", submission=True, package_marker=False)
    assert_not_valid_anywhere(collect(config, tmp_path), "marker is missing")


def test_a_zip_much_older_than_the_package_marker_is_a_leftover(tmp_path: Path) -> None:
    config = make_run(tmp_path, grading="judged", submission=True)
    old = config.file("submission.zip").stat().st_mtime - 3600
    os.utime(config.file("submission.zip"), (old, old))
    assert_not_valid_anywhere(collect(config, tmp_path), "leftover")
    config = make_run(tmp_path / "fresh", grading="judged", submission=True)
    near = config.file("submission.zip").stat().st_mtime - 5
    os.utime(config.file("submission.zip"), (near, near))
    assert report.package_problem(config) is None


def test_an_incomplete_judged_run_with_a_valid_zip_is_not_valid_anywhere(tmp_path: Path) -> None:
    config = make_run(tmp_path, grading="judged", submission=True, done=False)
    folder = collect(config, tmp_path, allow_incomplete=True)
    assert_not_valid_anywhere(folder, "not finished")
    assert (folder / "RESULTS.md").read_text().startswith(report.INCOMPLETE_BANNER)
    assert read(folder, "summary.json")["incomplete"] is True


def test_a_judged_run_that_meets_every_condition_is_valid_in_all_three_files(
    tmp_path: Path,
) -> None:
    folder = collect(make_run(tmp_path, grading="judged", submission=True), tmp_path)
    assert read(folder, "manifest.json")["leaderboard_valid"] is True
    assert read(folder, "summary.json")["leaderboard_valid"] is True
    assert "leaderboard_valid: true" in (folder / "RESULTS.md").read_text()


def test_the_default_results_folder_follows_the_checkout_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "access", lambda path, mode: True)
    here = Path(report.__file__).resolve().parent
    answers = {"rev-parse": "true", "check-ignore": None}
    monkeypatch.setattr(report, "git", lambda directory, *args, cwd: answers[args[0]])
    assert report.default_results_dir() == here / "results"
    answers["check-ignore"] = ""
    assert report.default_results_dir() == Path.cwd() / "results"
    answers |= {"rev-parse": None, "check-ignore": None}
    assert report.default_results_dir() == Path.cwd() / "results"
    answers["rev-parse"] = "true"
    monkeypatch.setattr(os, "access", lambda path, mode: False)
    assert report.default_results_dir() == Path.cwd() / "results"
    monkeypatch.setattr(os, "access", lambda path, mode: True)
    monkeypatch.setattr(report, "__file__", "/venv/lib/site-packages/pkg/dolphinbench/report.py")
    assert report.default_results_dir() == Path.cwd() / "results"


def test_collect_without_results_dir_never_writes_into_the_package_of_an_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(report, "default_results_dir", lambda: Path.cwd() / "results")
    folder = report.collect(make_run(tmp_path / "run"), now=CREATED)
    assert folder.parent == Path.cwd() / "results" and (folder.parent / "INDEX.md").is_file()


def test_the_estimate_says_that_the_price_table_is_not_checked_and_the_cache_is_conservative() -> (
    None
):
    text = report.format_estimate(report.estimate(MEASURED, "claude-haiku-5-5"))
    assert "not yet checked against the provider price page" in text
    assert "cache prices are conservative" in text
    assert all(line.startswith("ESTIMATE") for line in text.splitlines() if "USD" in line)


def test_the_zip_age_check_has_both_edges(tmp_path: Path) -> None:
    config = make_run(tmp_path, grading="judged", submission=True)
    stamp = config.file(report.PACKAGE_MARKER).stat().st_mtime
    zip_path = config.file("submission.zip")
    cases = {
        -report.ZIP_SLACK_SECONDS: None,
        -report.ZIP_SLACK_SECONDS - 0.5: "leftover",
        0: None,
        report.ZIP_NEWER_SECONDS: None,
        report.ZIP_NEWER_SECONDS + 0.5: "newer than the package stage marker",
        3600: "newer than the package stage marker",
    }
    for offset, expected in cases.items():
        os.utime(zip_path, (stamp + offset, stamp + offset))
        problem = report.package_problem(config)
        assert (problem is None) if expected is None else (expected in problem), offset


def test_a_zip_newer_than_the_marker_is_not_valid_anywhere(tmp_path: Path) -> None:
    config = make_run(tmp_path, grading="judged", submission=True)
    later = config.file(report.PACKAGE_MARKER).stat().st_mtime + 60
    os.utime(config.file("submission.zip"), (later, later))
    assert_not_valid_anywhere(collect(config, tmp_path), "newer")


def test_the_first_row_removes_the_placeholder_line_of_the_index(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    (results / "INDEX.md").write_text(f"No run yet.\n\n{report.INDEX_HEADER}", encoding="utf-8")
    folder = collect(make_run(tmp_path / "run"), tmp_path)
    lines = (results / "INDEX.md").read_text().splitlines()
    assert "No run yet." not in lines and lines[0].startswith("| Folder |")
    assert len(lines) == 3 and folder.name in lines[2]
    collect(make_run(tmp_path / "other", grading="judged"), tmp_path)
    assert len((results / "INDEX.md").read_text().splitlines()) == 4
