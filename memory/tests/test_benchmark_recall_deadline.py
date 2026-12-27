"""The recall deadline in the manifest, in metrics.json and in the addendum of a run.

A recall that misses the deadline falls back to the control ranking. A result must state the
deadline that its run used. A run that did not record it can get an addendum.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _common, longmemeval_bench  # noqa: E402

from tests import locomo_benchmark_support as support  # noqa: E402
from tests.settings_support import reset_settings_caches  # noqa: E402

support.require_folder()
addendum = support.load_script("run_addendum")
build = support.load_script("metrics_build")
schema = support.load_script("metrics_schema")
export = support.load_script("export_run")
verify = support.load_script("verify_results")
history = support.load_script("history_tables")
profiles = support.load_script("bench_profile")

LME = profiles.LONGMEMEVAL
SHIPPED = 6000
REASON = addendum.REASONS[0]
LONGER = 60000
SCRIPT = support.SHARED / "add_run_addendum.py"
ISOLATED = (
    "MEMTRUNK_CONFIG_DIR",
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_RERANKER_PROVIDER",
    "MEMORY_RECALL_DEADLINE_MS",
)


@pytest.fixture
def isolated(monkeypatch: pytest.MonkeyPatch) -> Any:
    for key in ISOLATED:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    reset_settings_caches()
    yield
    reset_settings_caches()


def test_the_record_holds_the_effective_and_the_shipped_deadline(
    isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _common.recall_deadline_record() == {"effective_ms": SHIPPED, "shipped_ms": SHIPPED}
    monkeypatch.setenv("MEMORY_RECALL_DEADLINE_MS", str(LONGER))
    reset_settings_caches()
    assert _common.recall_deadline_record() == {"effective_ms": LONGER, "shipped_ms": SHIPPED}


ISOLATION_KEYS = (
    "MEMTRUNK_CONFIG_DIR",
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_RERANKER_PROVIDER",
)


@pytest.fixture(scope="module")
def retrieval_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A finished smoke run of the retrieval arm, in the form of a run that the new runner made."""
    out = tmp_path_factory.mktemp("deadline") / "run"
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


def manifest_of(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def test_the_retrieval_manifest_records_the_deadline(retrieval_run: Path) -> None:
    assert manifest_of(retrieval_run)["recall_deadline"] == {
        "effective_ms": SHIPPED,
        "shipped_ms": SHIPPED,
    }


def test_the_retrieval_manifest_records_a_longer_deadline(
    tmp_path: Path, isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_RECALL_DEADLINE_MS", str(LONGER))
    reset_settings_caches()
    assert longmemeval_bench.main(["--smoke", "--out", str(tmp_path / "run")]) == 0
    assert manifest_of(tmp_path / "run")["recall_deadline"] == {
        "effective_ms": LONGER,
        "shipped_ms": SHIPPED,
    }


def test_a_resume_with_another_deadline_is_refused(
    tmp_path: Path,
    isolated: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    assert longmemeval_bench.main(["--smoke", "--out", str(out)]) == 0
    monkeypatch.setenv("MEMORY_RECALL_DEADLINE_MS", str(LONGER))
    reset_settings_caches()
    capsys.readouterr()
    assert longmemeval_bench.main(["--smoke", "--out", str(out), "--resume"]) == 2
    assert "'recall_deadline' differs" in capsys.readouterr().err


# --- the metrics fields ---------------------------------------------------------------------


def test_the_manifest_gives_the_deadline_and_says_so() -> None:
    manifest = {"recall_deadline": {"effective_ms": LONGER, "shipped_ms": SHIPPED}}
    found = build.recall_deadline(manifest, None)
    assert found["recallDeadlineMs"]["value"] == LONGER
    assert found["recallDeadlineIsDefault"]["value"] is False
    assert found["recallDeadlineSource"] == "manifest"
    shipped = build.recall_deadline(
        {"recall_deadline": {"effective_ms": 6000, "shipped_ms": 6000}}, None
    )
    assert shipped["recallDeadlineIsDefault"]["value"] is True


def test_the_addendum_serves_only_when_the_manifest_holds_no_deadline() -> None:
    note = {"recallDeadlineMs": LONGER, "recallDeadlineDefaultMs": SHIPPED}
    found = build.recall_deadline({}, note)
    assert found["recallDeadlineMs"]["value"] == LONGER
    assert found["recallDeadlineIsDefault"]["value"] is False
    assert found["recallDeadlineSource"] == "addendum"
    both = {"recall_deadline": {"effective_ms": 7000, "shipped_ms": SHIPPED}}
    assert build.recall_deadline(both, note)["recallDeadlineSource"] == "manifest"
    assert build.recall_deadline(both, note)["recallDeadlineMs"]["value"] == 7000


def test_a_run_that_predates_the_field_gets_nulls_with_the_reason() -> None:
    for note in (None, {"reason": "only a reason"}):
        found = build.recall_deadline({"settings": {}}, note)
        assert found["recallDeadlineSource"] is None
        for key in ("recallDeadlineMs", "recallDeadlineIsDefault"):
            assert found[key] == {
                "value": None,
                "nullReason": "not recorded: the run predates this field",
            }


def test_an_addendum_without_the_shipped_deadline_leaves_the_default_flag_null() -> None:
    found = build.recall_deadline({}, {"recallDeadlineMs": LONGER})
    assert found["recallDeadlineMs"]["value"] == LONGER
    assert found["recallDeadlineIsDefault"]["value"] is None
    assert found["recallDeadlineIsDefault"]["nullReason"]


def test_the_config_hash_changes_with_a_recorded_deadline_only() -> None:
    plain = build.config_hash((), {}, {"settings": {}})
    short = build.config_hash((), {}, {"settings": {}, "recall_deadline": {"effective_ms": 6000}})
    longer = build.config_hash(
        (), {}, {"settings": {}, "recall_deadline": {"effective_ms": LONGER}}
    )
    assert len({plain, short, longer}) == 3
    assert build.config_hash((), {}, {"settings": {}}) == plain


def test_the_schema_accepts_a_sealed_result_without_the_keys_and_a_new_one_with_them() -> None:
    sealed = json.loads(
        (LME.folder / "results" / "20261124-a986e17-retrieval-gate-on" / "metrics.json").read_text()
    )
    assert "recallDeadlineMs" not in sealed["reproducibility"]
    assert schema.metrics_problems(sealed) == []
    sealed["reproducibility"] |= build.recall_deadline(
        {"recall_deadline": {"effective_ms": LONGER, "shipped_ms": SHIPPED}}, None
    )
    assert schema.metrics_problems(sealed) == []
    sealed["reproducibility"]["recallDeadlineSource"] = "elsewhere"
    assert schema.metrics_problems(sealed)


# --- the addendum ----------------------------------------------------------------------------

GOOD = {
    "recallDeadlineMs": LONGER,
    "recallDeadlineDefaultMs": SHIPPED,
    "reason": REASON,
}


def test_a_valid_addendum_has_no_problem() -> None:
    assert addendum.problems(GOOD) == []
    assert all(addendum.problems({"reason": reason}) == [] for reason in addendum.REASONS)
    assert addendum.problems({"recallDeadlineMs": 0, "recallDeadlineDefaultMs": SHIPPED}) == []


@pytest.mark.parametrize(
    ("data", "wording"),
    [
        ({}, "at least one key"),
        ([1], "an object"),
        ({"other": 1}, "'other' is not allowed"),
        ({"recallDeadlineMs": "60000", "recallDeadlineDefaultMs": 6000}, "whole number"),
        ({"recallDeadlineMs": True, "recallDeadlineDefaultMs": 6000}, "whole number"),
        ({"recallDeadlineMs": 60000.0, "recallDeadlineDefaultMs": 6000}, "whole number"),
        ({"recallDeadlineMs": -1, "recallDeadlineDefaultMs": 6000}, "whole number"),
        ({"recallDeadlineMs": 60001, "recallDeadlineDefaultMs": 6000}, "whole number"),
        ({"recallDeadlineMs": 60000}, "needs recallDeadlineDefaultMs"),
        ({"reason": ""}, "allowed reasons"),
        ({"reason": 5}, "allowed reasons"),
        ({"reason": "a longer deadline for a loaded host."}, "allowed reasons"),
        ({"reason": REASON + " "}, "allowed reasons"),
    ],
)
def test_an_invalid_addendum_is_named(data: Any, wording: str) -> None:
    found = addendum.problems(data)
    assert found and any(wording in text for text in found), found


FREE_TEXT = [
    "a" * 64,
    "0123456789abcdef" * 4,
    "token abcdefghijklmnopqrstuvwxyz012345",
    "ask alice about db01.corp.net",
    "mail alice",
    "fe80::1ff:fe23:4567:890a",
    "dGhpcyBpcyBhIHNlY3JldA==",
    "What did the user say about the trip?",
    "A longer deadline for a loaded host",
    "A longer deadline for a loaded host. Alice ran it.",
]


@pytest.mark.parametrize("text", FREE_TEXT)
def test_free_text_is_not_a_reason(text: str) -> None:
    found = addendum.problems({"reason": text})
    assert found and "allowed reasons" in found[0]


def test_the_reasons_are_a_short_closed_list_of_plain_sentences() -> None:
    assert 3 <= len(addendum.REASONS) <= 5
    for reason in addendum.REASONS:
        assert reason.isascii() and reason.endswith(".") and len(reason) < 60
        assert all(len(word) <= 20 for word in reason.split())


def test_the_addendum_must_agree_with_the_manifest() -> None:
    manifest = {"recall_deadline": {"effective_ms": LONGER, "shipped_ms": SHIPPED}}
    assert addendum.consistency_problems(GOOD, manifest) == []
    assert addendum.consistency_problems(GOOD, {}) == []
    off = {"recallDeadlineMs": 30000, "recallDeadlineDefaultMs": 5000}
    found = addendum.consistency_problems(off, manifest)
    assert len(found) == 2 and "effective_ms" in found[0] and "shipped_ms" in found[1]


def run_directory(tmp_path: Path, source: Path, *, old: bool) -> Path:
    """A copy of a finished run. An old run has a manifest without the deadline."""
    copy = tmp_path / "run"
    shutil.copytree(source, copy)
    if old:
        manifest = manifest_of(copy)
        del manifest["recall_deadline"]
        (copy / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return copy


def command(*arguments: str | int | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, arguments)],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip


def test_the_script_writes_the_addendum_and_merges_a_second_call(
    tmp_path: Path, retrieval_run: Path
) -> None:
    run = run_directory(tmp_path, retrieval_run, old=True)
    done = command(
        "--run-dir", run, "--recallDeadlineMs", LONGER, "--recallDeadlineDefaultMs", SHIPPED
    )
    assert done.returncode == 0, done.stderr
    assert json.loads((run / addendum.NAME).read_text()) == {
        "recallDeadlineDefaultMs": SHIPPED,
        "recallDeadlineMs": LONGER,
    }
    assert command("--run-dir", run, "--reason", REASON).returncode == 0
    assert json.loads((run / addendum.NAME).read_text())["reason"] == REASON
    assert json.loads((run / addendum.NAME).read_text())["recallDeadlineMs"] == LONGER
    assert manifest_of(run) == {
        k: v for k, v in manifest_of(retrieval_run).items() if k != "recall_deadline"
    }


@pytest.mark.parametrize(
    ("arguments", "wording"),
    [
        (["--reason", "see /etc/passwd"], "invalid choice"),
        (["--recallDeadlineMs", "99999", "--recallDeadlineDefaultMs", "6000"], "whole number"),
        (["--recallDeadlineMs", "60000"], "needs recallDeadlineDefaultMs"),
        ([], "give at least one key"),
        (["--unknown", "1"], "unrecognized"),
    ],
)
def test_the_script_refuses_what_the_allowlist_does_not_hold(
    arguments: list[str], wording: str, tmp_path: Path, retrieval_run: Path
) -> None:
    run = run_directory(tmp_path, retrieval_run, old=True)
    done = command("--run-dir", run, *arguments)
    assert done.returncode != 0 and wording in done.stderr
    assert not (run / addendum.NAME).exists()


def test_the_script_refuses_a_value_that_contradicts_the_manifest(
    tmp_path: Path, retrieval_run: Path
) -> None:
    run = run_directory(tmp_path, retrieval_run, old=False)
    done = command(
        "--run-dir", run, "--recallDeadlineMs", LONGER, "--recallDeadlineDefaultMs", SHIPPED
    )
    assert (
        done.returncode == 1
        and "differs from the manifest recall_deadline.effective_ms" in done.stderr
    )
    assert not (run / addendum.NAME).exists()
    assert (
        command(
            "--run-dir", run, "--recallDeadlineMs", SHIPPED, "--recallDeadlineDefaultMs", SHIPPED
        ).returncode
        == 0
    )


def test_the_script_refuses_a_directory_that_is_not_a_run(tmp_path: Path) -> None:
    done = command("--run-dir", tmp_path, "--reason", REASON)
    assert done.returncode == 1 and "is not a run directory" in done.stderr


# --- export, verify and the README tables -----------------------------------------------------


def exported(run: Path, tmp_path: Path) -> Path:
    results = tmp_path / "results"
    done = export.export(
        run, results, "20261201-abc1234-retrieval-gate-on",
        dataset=None, smoke=True, env={}, preset="retrieval-gate-on", prices={}, hosts=[],
        profile=LME,
    )  # fmt: skip
    return done


def reseal(directory: Path) -> None:
    sums = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(directory).as_posix()}"
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (directory / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def problems_of(directory: Path) -> list[str]:
    found: list[str] = []
    verify.verify_run(directory, found)
    return found


def metrics_of(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))


def test_a_new_run_states_its_deadline_from_the_manifest_and_has_no_addendum(
    tmp_path: Path, retrieval_run: Path
) -> None:
    result = exported(run_directory(tmp_path, retrieval_run, old=False), tmp_path)
    repro = metrics_of(result)["reproducibility"]
    assert repro["recallDeadlineMs"]["value"] == SHIPPED
    assert repro["recallDeadlineIsDefault"]["value"] is True
    assert repro["recallDeadlineSource"] == "manifest"
    assert not (result / addendum.NAME).exists()
    assert problems_of(result) == []


def test_an_old_run_without_an_addendum_is_null_with_the_reason(
    tmp_path: Path, retrieval_run: Path
) -> None:
    result = exported(run_directory(tmp_path, retrieval_run, old=True), tmp_path)
    repro = metrics_of(result)["reproducibility"]
    assert repro["recallDeadlineMs"] == {
        "value": None, "nullReason": "not recorded: the run predates this field",
    }  # fmt: skip
    assert repro["recallDeadlineSource"] is None
    assert problems_of(result) == []


def sealed_addendum_result(tmp_path: Path, retrieval_run: Path) -> Path:
    run = run_directory(tmp_path, retrieval_run, old=True)
    assert command(
        "--run-dir", run, "--recallDeadlineMs", LONGER, "--recallDeadlineDefaultMs", SHIPPED,
        "--reason", "A longer deadline for a loaded host.",
    ).returncode == 0  # fmt: skip
    return exported(run, tmp_path)


def test_the_export_copies_the_addendum_and_metrics_name_it_as_the_source(
    tmp_path: Path, retrieval_run: Path
) -> None:
    result = sealed_addendum_result(tmp_path, retrieval_run)
    assert json.loads((result / addendum.NAME).read_text()) == {
        "reason": "A longer deadline for a loaded host.",
        "recallDeadlineDefaultMs": SHIPPED,
        "recallDeadlineMs": LONGER,
    }
    repro = metrics_of(result)["reproducibility"]
    assert repro["recallDeadlineMs"]["value"] == LONGER
    assert repro["recallDeadlineIsDefault"]["value"] is False
    assert repro["recallDeadlineSource"] == "addendum"
    assert any(
        line.endswith("  addendum.json")
        for line in (result / "SHA256SUMS").read_text().splitlines()
    )
    assert "recall_deadline" not in manifest_of(result)
    assert problems_of(result) == []


def test_the_export_refuses_an_invalid_addendum(tmp_path: Path, retrieval_run: Path) -> None:
    run = run_directory(tmp_path, retrieval_run, old=True)
    (run / addendum.NAME).write_text('{"recallDeadlineMs": "60000"}', encoding="utf-8")
    with pytest.raises(export.ExportError, match="addendum.json:"):
        exported(run, tmp_path)
    (run / addendum.NAME).write_text("not json", encoding="utf-8")
    with pytest.raises(export.ExportError, match="not valid JSON"):
        exported(run, tmp_path)


def test_the_export_refuses_an_addendum_that_contradicts_the_manifest(
    tmp_path: Path, retrieval_run: Path
) -> None:
    run = run_directory(tmp_path, retrieval_run, old=False)
    (run / addendum.NAME).write_text(
        json.dumps({"recallDeadlineMs": LONGER, "recallDeadlineDefaultMs": SHIPPED}),
        encoding="utf-8",
    )
    with pytest.raises(export.ExportError, match="differs from the manifest"):
        exported(run, tmp_path)


def test_the_export_command_works_on_an_existing_run_directory_with_an_addendum(
    tmp_path: Path, retrieval_run: Path
) -> None:
    run = run_directory(tmp_path, retrieval_run, old=True)
    assert (
        command(
            "--run-dir", run, "--recallDeadlineMs", LONGER, "--recallDeadlineDefaultMs", SHIPPED
        ).returncode
        == 0
    )
    entry = LME.folder / "scripts" / "export_run.py"
    done = subprocess.run(
        [
            sys.executable, str(entry), str(run), "--out", str(tmp_path / "results"),
            "--run-id", "20261201-abc1234-retrieval-gate-on", "--smoke",
            "--preset", "retrieval-gate-on",
        ],
        capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    result = tmp_path / "results" / "20261201-abc1234-retrieval-gate-on"
    assert metrics_of(result)["reproducibility"]["recallDeadlineSource"] == "addendum"
    assert problems_of(result) == []


def test_a_changed_addendum_value_is_found_even_after_a_reseal(
    tmp_path: Path, retrieval_run: Path
) -> None:
    result = sealed_addendum_result(tmp_path, retrieval_run)
    path = result / addendum.NAME
    path.write_text(
        json.dumps({**json.loads(path.read_text()), "recallDeadlineMs": 30000}), encoding="utf-8"
    )
    reseal(result)
    found = problems_of(result)
    assert any("reproducibility.recallDeadlineMs does not match" in p for p in found), found


def test_an_invalid_addendum_in_a_result_is_found(tmp_path: Path, retrieval_run: Path) -> None:
    result = sealed_addendum_result(tmp_path, retrieval_run)
    path = result / addendum.NAME
    path.write_text(json.dumps({"recallDeadlineMs": LONGER, "extra": "x"}), encoding="utf-8")
    reseal(result)
    found = problems_of(result)
    assert any("addendum.json:" in p and "'extra' is not allowed" in p for p in found), found
    path.write_text("{", encoding="utf-8")
    reseal(result)
    assert any("addendum.json is not valid JSON" in p for p in problems_of(result))


def test_an_addendum_that_contradicts_the_manifest_in_a_result_is_found(
    tmp_path: Path, retrieval_run: Path
) -> None:
    result = exported(run_directory(tmp_path, retrieval_run, old=False), tmp_path)
    (result / addendum.NAME).write_text(
        json.dumps({"recallDeadlineMs": LONGER, "recallDeadlineDefaultMs": SHIPPED}),
        encoding="utf-8",
    )
    reseal(result)
    assert any("differs from the manifest" in p for p in problems_of(result))


def test_metrics_that_do_not_state_the_deadline_of_an_addendum_are_found(
    tmp_path: Path, retrieval_run: Path
) -> None:
    result = sealed_addendum_result(tmp_path, retrieval_run)
    metrics = metrics_of(result)
    for key in ("recallDeadlineMs", "recallDeadlineIsDefault", "recallDeadlineSource"):
        del metrics["reproducibility"][key]
    (result / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    reseal(result)
    assert any("does not state the recall deadline" in p for p in problems_of(result))


def test_a_sealed_result_without_the_field_still_verifies() -> None:
    results = LME.folder / "results"
    for run in ("20261124-a986e17-retrieval-gate-on", "20261124-a986e17-retrieval-gate-off"):
        assert problems_of(results / run) == []


def test_the_table_cell_for_a_missing_key_is_not_recorded_and_a_value_is_formatted() -> None:
    assert history.NOT_RECORDED == "not recorded"
    assert history.format_metric("mint", 60000) == "60,000"


def test_the_host_table_of_the_readme_shows_the_deadline_columns() -> None:
    page = (LME.folder / "README.md").read_text(encoding="utf-8")
    table = page[page.index("table=retrieval-host") :].split("<!-- results:end -->")[0]
    assert "| Recall deadline ms | Deadline source |" in table
    assert table.count("not recorded") >= 4


def test_the_readmes_explain_the_recall_deadline() -> None:
    for benchmark in ("locomo", "longmemeval"):
        page = (LME.folder.parent / benchmark / "README.md").read_text(encoding="utf-8")
        flat = " ".join(page.split())
        section = flat[flat.index("## Recall deadline") : flat.index("## Cost and time")]
        for needed in (
            "The shipped recall deadline is 6 seconds",
            "The deadline sets how long the gate may score",
            "The gate also stops after 0.75 seconds at any deadline",
            "cannot remove a fallback that comes from this fixed cap",
            "falls back to the control ranking",
            "refuse such a question",
            "The gate reads the age of each memory from the clock",
            "two runs can differ with no deadline miss",
            "A gate-off run records a deadline too. The deadline has no effect on it.",
            "The addendum states the deadline of the run.",
            "not recorded: the run predates this field",
            "add_run_addendum.py --run-dir RUN_DIR",
            "The script and the check refuse any other text.",
            *addendum.REASONS,
        ):
            assert needed in section, (benchmark, needed)
        for gone in ("does not depend on it", "used a longer deadline than the shipped one"):
            assert gone not in section, (benchmark, gone)


def test_a_second_call_that_changes_a_value_warns_on_stderr(
    tmp_path: Path, retrieval_run: Path
) -> None:
    run = run_directory(tmp_path, retrieval_run, old=True)
    base = ("--run-dir", run, "--recallDeadlineDefaultMs", SHIPPED)
    first = command(*base, "--recallDeadlineMs", LONGER)
    assert first.returncode == 0 and "warning" not in first.stderr
    same = command(*base, "--recallDeadlineMs", LONGER)
    assert same.returncode == 0 and "warning" not in same.stderr
    changed = command(*base, "--recallDeadlineMs", 30000)
    assert changed.returncode == 0
    assert "warning: recallDeadlineMs was 60000 and is now 30000" in changed.stderr
    assert json.loads((run / addendum.NAME).read_text())["recallDeadlineMs"] == 30000


def test_a_free_text_reason_in_a_result_is_found(tmp_path: Path, retrieval_run: Path) -> None:
    result = sealed_addendum_result(tmp_path, retrieval_run)
    path = result / addendum.NAME
    path.write_text(
        json.dumps({**json.loads(path.read_text()), "reason": "Run by alice on db01.corp.net"}),
        encoding="utf-8",
    )
    reseal(result)
    assert any("allowed reasons" in p for p in problems_of(result)), problems_of(result)


def test_the_script_lists_the_allowed_reasons_in_its_help() -> None:
    done = command("--help")
    assert done.returncode == 0
    assert all(reason in " ".join(done.stdout.split()) for reason in addendum.REASONS)
