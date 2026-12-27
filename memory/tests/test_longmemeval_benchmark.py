"""The LongMemEval folder: presets, fetch script, smoke runs, evidence form and the check.

The smoke runs go through ``run.sh`` with the offline stubs. No test makes a paid or a network call.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from memtrunk_benchmarks import longmemeval_bench

from tests import locomo_benchmark_support as support

support.require_folder()
run = support.load_script("bench_run")
stats = support.load_script("bench_stats")
profiles = support.load_script("bench_profile")
verify = support.load_script("verify_results")
export = support.load_script("export_run")
render = support.load_script("render_results")
compare = support.load_script("compare_runs")
build = support.load_script("metrics_build")
tables = support.load_script("tables")

LME = profiles.LONGMEMEVAL
FOLDER = LME.folder
RUN_SH = FOLDER / "run.sh"
ARMS = (
    "raw-product-gate-on",
    "raw-product-gate-on-score",
    "raw-product-gate-on-density",
    "raw-product-gate-off",
    "raw-product-gate-on-chat",
    "raw-product-gate-off-chat",
)
STRONGER = ("raw-product-gate-on-stronger", "raw-product-gate-off-stronger")
LLM_ALL = ("llm-all-score", "llm-all-density")
PRESETS = (
    "retrieval-gate-on",
    "retrieval-gate-off",
    "raw",
    "raw-gate-off",
    *ARMS,
    *STRONGER,
    "llm",
    "llm-large",
    *LLM_ALL,
)
SIX_TYPES = LME.categories[:6]


def shell(
    *arguments: str, env: dict[str, str] | None = None, timeout: int = 300
) -> subprocess.CompletedProcess[str]:
    base = {
        **os.environ,
        "MEMTRUNK_PYTHON": sys.executable,
        "MEMTRUNK_LONGMEMEVAL_POLL": "0.2",
        "MEMTRUNK_MEMORY_EXTENSIONS": "off",
    }
    return subprocess.run(
        ["bash", str(RUN_SH), *arguments],
        env=base | (env or {}),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def smoke(preset: str, root: Path) -> Path:
    done = shell(
        "--smoke", "--yes", "--preset", preset,
        "--runs-dir", str(root / "runs"), "--results-dir", str(root / "results"),
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert "verified: verify_results.py found no mismatch" in done.stdout
    (found,) = (p for p in (root / "results").iterdir() if p.is_dir() and preset in p.name)
    return found


@pytest.fixture(scope="module")
def smoked(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """One offline smoke run of a retrieval preset and a QA preset, kept for the whole module."""
    root = tmp_path_factory.mktemp("lme")
    return {preset: smoke(preset, root) for preset in ("retrieval-gate-on", "raw")}


def metrics_of(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_folder_has_the_sixteen_presets_and_no_more() -> None:
    names = sorted(p.stem for p in (FOLDER / "config" / "presets").glob("*.toml"))
    assert names == sorted(PRESETS)
    assert tuple(LME.presets) == PRESETS


@pytest.mark.parametrize("name", PRESETS)
def test_a_preset_follows_the_rules_of_its_mode(name: str) -> None:
    preset = run.load_preset(name, profile=LME)
    assert preset.env == {"MEMORY_EMBEDDING_PROVIDER": "local", "MEMORY_RERANKER_PROVIDER": "none"}
    assert preset.mode == LME.presets[name]
    assert preset.consolidates == name.startswith("llm")
    assert not any(key.startswith("MEMORY_SUMMARIZER") for key in preset.env)
    assert (preset.runner == "retrieval") == name.startswith("retrieval")
    assert "--from-run" not in preset.args


def test_the_gate_and_the_reader_prompt_are_set_in_every_preset() -> None:
    for name in PRESETS:
        args = run.load_preset(name, profile=LME).args
        gate = args[args.index("--selection") + 1]
        assert gate == ("off" if "gate-off" in name else "on")
        if name.startswith("retrieval") or name in (*ARMS, *STRONGER, *LLM_ALL):
            assert "--reader-prompt" not in args
        else:
            assert args[args.index("--reader-prompt") + 1] == "v3"


def test_only_the_twin_and_the_arms_copy_a_corpus_and_the_subset_is_fixed() -> None:
    copying = ("raw-gate-off", *ARMS, *STRONGER)
    assert all(run.load_preset(n, profile=LME).from_preset == "raw" for n in copying)
    assert all(
        run.load_preset(n, profile=LME).from_preset is None for n in PRESETS if n not in copying
    )
    for name, size in (("llm", "10"), ("llm-large", "70")):
        args = run.load_preset(name, profile=LME).args
        assert args[args.index("--sample-per-type") + 1] == size
        assert args[args.index("--seed") + 1] == "0"


def test_a_retrieval_preset_runs_the_retrieval_module_without_qa_options() -> None:
    preset = run.load_preset("retrieval-gate-on", profile=LME)
    assert run.runner_arguments(preset, None, Path("d.json"), smoke=False, profile=LME) == [
        "--dataset", "d.json", "--selection", "on", "--packer-mode", "density",
    ]  # fmt: skip
    command = run.render_command(preset, "d.json", LME)
    assert (
        "memtrunk_benchmarks.longmemeval_bench --dataset d.json --selection on --packer-mode density"
        in command
    )
    assert "--benchmark" not in command
    qa = run.runner_arguments(
        run.load_preset("raw", profile=LME), None, Path("d.json"), smoke=False, profile=LME
    )
    assert qa[:2] == ["--benchmark", "longmemeval"]


def test_locomo_has_no_retrieval_runner(tmp_path: Path) -> None:
    (tmp_path / "x.toml").write_text(
        'name = "x"\nrunner = "retrieval"\nargs = []\n', encoding="utf-8"
    )
    with pytest.raises(run.ConfigError, match="no retrieval runner"):
        run.load_preset("x", tmp_path, profiles.LOCOMO)


def test_a_twin_preset_needs_the_qa_runner(tmp_path: Path) -> None:
    (tmp_path / "x.toml").write_text(
        'name = "x"\nrunner = "retrieval"\nfrom_preset = "raw"\nargs = []\n', encoding="utf-8"
    )
    with pytest.raises(run.ConfigError, match="from_preset"):
        run.load_preset("x", tmp_path, LME)


def finished(runs: Path, name: str) -> Path:
    directory = runs / name
    directory.mkdir(parents=True)
    (directory / run.FINALIZED).write_text("", encoding="utf-8")
    return directory


def test_the_twin_copies_the_newest_finished_raw_run(tmp_path: Path) -> None:
    twin = run.load_preset("raw-gate-off", profile=LME)
    with pytest.raises(run.RunFailed, match="run the preset raw first"):
        run.source_run(tmp_path, twin, smoke=False)
    finished(tmp_path, "20261101-abc1234-raw")
    newest = finished(tmp_path, "20261120-def5678-raw-dirty")
    (tmp_path / "20261122-aaa1111-raw").mkdir()
    finished(tmp_path, "20261123-bbb2222-raw-gate-off")
    finished(tmp_path, "20261123-ccc3333-raw-smoke")
    assert run.source_run(tmp_path, twin, smoke=False) == newest


def test_the_twin_has_no_smoke_path(tmp_path: Path) -> None:
    done = shell(
        "--smoke", "--yes", "--preset", "raw-gate-off",
        "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
    )  # fmt: skip
    assert done.returncode != 0
    assert "has no smoke path" in done.stdout + done.stderr


@pytest.mark.parametrize("name", ARMS)
def test_an_arm_has_no_smoke_path(tmp_path: Path, name: str) -> None:
    done = shell(
        "--smoke", "--yes", "--preset", name,
        "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
    )  # fmt: skip
    assert done.returncode != 0
    assert "has no smoke path" in done.stdout + done.stderr


def test_the_modes_table_lists_the_sixteen_presets_with_their_modes() -> None:
    assert [tables.mode_of_preset(name) for name in PRESETS] == ["raw"] * 12 + ["llm"] * 4
    block = tables.modes_block("longmemeval", PRESETS, FOLDER / "results")
    assert [line.split("|")[1].strip() for line in block.splitlines()[3:-1]] == [
        *["raw"] * 12, *["llm"] * 4,
    ]  # fmt: skip


def test_the_committed_tables_are_current_and_verified() -> None:
    assert render.refresh(FOLDER / "results", FOLDER / "README.md", check=True, profile=LME) == []
    assert verify.main(["--benchmark", "longmemeval"]) == 0


def test_the_bucket_of_a_question_comes_from_its_type_and_its_id() -> None:
    entries = longmemeval_bench.smoke_entries()
    types = export.question_types(None, smoke=True, profile=LME)
    assert set(types.values()) == {e["question_type"] for e in entries}
    buckets, _ = export.load_dataset(None, smoke=True, profile=LME)
    for entry in entries:
        identifier = f"longmemeval-{entry['question_id']}#0"
        expected = "abstention" if entry["question_id"].endswith("_abs") else entry["question_type"]
        assert buckets[identifier] == expected
        assert types[identifier] == entry["question_type"]
    assert export.question_types(None, smoke=True, profile=profiles.LOCOMO) == {}


def test_a_retrieval_smoke_result_has_the_retrieval_sections(smoked: dict[str, Path]) -> None:
    directory = smoked["retrieval-gate-on"]
    assert {p.name for p in directory.iterdir()} >= {"abstention.jsonl", "questions.jsonl"}
    metrics = metrics_of(directory)
    assert metrics["run"]["benchmark"] == "longmemeval" and metrics["run"]["mode"] == "raw"
    retrieval = metrics["retrieval"]
    assert retrieval["recallAny5"]["value"]["questions"] == 6
    assert retrieval["recallAny5"]["value"]["correct"] == 6
    assert retrieval["recallAll5"]["value"]["questions"] == 6
    assert retrieval["abstentionProxy"]["value"]["questions"] == 1
    assert 0 < retrieval["ndcg10"]["value"] <= 1 and 0 < retrieval["mrr"]["value"] <= 1
    assert (retrieval["k"]["value"], retrieval["hitK"]["value"]) == (10, 5)
    assert metrics["scores"]["overall"]["questions"] == 6
    assert set(metrics["scores"]["byCategory"]) == set(SIX_TYPES)
    assert metrics["scores"]["answerable"]["value"] is None
    assert metrics["scores"]["taskAveraged"]["value"] is None


def test_a_retrieval_result_marks_the_qa_sections_null_with_a_reason(
    smoked: dict[str, Path],
) -> None:
    metrics = metrics_of(smoked["retrieval-gate-on"])
    for stage in ("reader", "judge"):
        assert metrics["latencyMs"][stage]["count"] == 0
        assert metrics["cost"]["stages"][stage]["usd"]["value"] is None
        assert (
            "no reader and no judge call" in metrics["cost"]["stages"][stage]["usd"]["nullReason"]
        )
    assert (
        metrics["cost"]["totalUsd"]["value"] is None and metrics["cost"]["totalUsd"]["nullReason"]
    )
    assert metrics["calls"]["writePathLlmCalls"]["value"] == 0
    assert metrics["scores"]["errors"]["incomplete"] == 0
    assert metrics["reproducibility"]["weightsHash"]["value"] is None
    assert "smoke" in metrics["reproducibility"]["weightsHash"]["nullReason"]


def test_a_retrieval_row_holds_ids_and_numbers_only(smoked: dict[str, Path]) -> None:
    directory = smoked["retrieval-gate-on"]
    rows = read_rows(directory / "questions.jsonl")
    assert len(rows) == 6
    assert set(rows[0]) >= {"id", "category", "split", "correct", "all5", "rr", "ndcg10", "ranked"}
    assert all(row["split"] == "all" and row["correct"] is True for row in rows)
    (held,) = read_rows(directory / "abstention.jsonl")
    assert set(held) == {"id", "question_type", "unsupported"}
    entries = longmemeval_bench.smoke_entries()
    texts = [str(e[key]) for e in entries for key in ("question", "answer") if e[key]]
    everything = "".join(p.read_text(encoding="utf-8") for p in directory.glob("*.json*"))
    assert not [text for text in texts if text in everything]


def test_a_qa_smoke_result_has_the_answerable_view_and_the_task_average(
    smoked: dict[str, Path],
) -> None:
    directory = smoked["raw"]
    rows = read_rows(directory / "questions.jsonl")
    assert len(rows) == 7 and "question_type" in rows[0]
    metrics = metrics_of(directory)
    assert metrics["scores"]["overall"]["questions"] == 7
    assert metrics["scores"]["answerable"]["value"]["questions"] == 6
    assert metrics["scores"]["abstention"]["value"] in (0.0, 1.0)
    assert metrics["scores"]["taskAveraged"]["value"] == pytest.approx(
        stats.task_averaged(rows) / 100, abs=1e-6
    )
    assert metrics["retrieval"]["recallAny5"]["value"] is None
    assert not (directory / "abstention.jsonl").exists()
    text = (directory / "RESULTS.md").read_text(encoding="utf-8")
    assert "| answerable |" in text and "| task-averaged |" in text


def test_the_task_average_folds_an_abstention_question_into_its_type() -> None:
    rows = [
        {"question_type": "multi-session", "correct": True},
        {"question_type": "multi-session", "correct": False},
        {"question_type": "multi-session", "correct": True},
        {"question_type": "temporal-reasoning", "correct": True},
    ]
    assert stats.task_averaged(rows) == pytest.approx((2 / 3 + 1) / 2 * 100)
    assert stats.task_averaged([{"correct": True}]) is None


def test_the_answerable_scope_follows_the_overall_scope() -> None:
    rows = [
        {"category": "multi-session", "split": "all", "correct": True},
        {"category": "abstention", "split": "all", "correct": False},
        {"category": "abstention", "split": "all", "correct": True},
    ]
    counts = stats.accuracy_rows(rows, LME)
    assert list(counts)[:2] == ["overall", "answerable"]
    assert counts["overall"] == (3, 2) and counts["answerable"] == (1, 1)
    assert "answerable" not in stats.accuracy_rows(rows[:1] * 2 + [], profiles.LOCOMO)


def test_a_check_recomputes_every_new_number(smoked: dict[str, Path], tmp_path: Path) -> None:
    problems: list[str] = []
    for directory in smoked.values():
        verify.verify_run(directory, problems)
    assert problems == []
    assert verify.main(["--benchmark", "longmemeval", "--run", str(smoked["raw"])]) == 0

    def edited(source: Path, change: Any) -> list[str]:
        copy = tmp_path / source.name
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(source, copy)
        change(copy)
        refreshed = [
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
            for p in sorted(copy.iterdir())
            if p.name != "SHA256SUMS" and p.is_file()
        ]
        (copy / "SHA256SUMS").write_text("\n".join(refreshed) + "\n", encoding="utf-8")
        found: list[str] = []
        verify.verify_run(copy, found)
        return found

    def drop_a_hit(copy: Path) -> None:
        rows = read_rows(copy / "questions.jsonl")
        rows[0]["correct"] = False
        (copy / "questions.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )

    def flip_the_proxy(copy: Path) -> None:
        (row,) = read_rows(copy / "abstention.jsonl")
        row["unsupported"] = not row["unsupported"]
        (copy / "abstention.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def skew_the_average(copy: Path) -> None:
        metrics = metrics_of(copy)
        metrics["scores"]["taskAveraged"]["value"] = 0.123456
        (copy / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    assert edited(smoked["retrieval-gate-on"], drop_a_hit)
    assert any("retrieval" in p for p in edited(smoked["retrieval-gate-on"], flip_the_proxy))
    assert any("taskAveraged" in p for p in edited(smoked["raw"], skew_the_average))


def test_a_table_cell_that_differs_from_the_rows_is_refused(
    smoked: dict[str, Path], tmp_path: Path
) -> None:
    text = (smoked["raw"] / "RESULTS.md").read_text(encoding="utf-8")
    assert "| task-averaged |" in text
    root = tmp_path / "results"
    shutil.copytree(smoked["raw"], root / smoked["raw"].name)
    page = tmp_path / "page.md"
    row = next(line for line in text.splitlines() if line.startswith("| task-averaged |"))
    page.write_text(text.replace(row, row.replace(row.split("|")[4].strip(), "1.00")))
    assert verify.main(
        ["--benchmark", "longmemeval", "--results", str(root), "--markdown", str(page)]
    )


def test_a_paired_comparison_has_the_answerable_scope(
    smoked: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = read_rows(smoked["raw"] / "questions.jsonl")
    (row,) = (r for r in rows if r["category"] == LME.abstention_bucket)
    row["correct"] = not row["correct"]
    (tmp_path / "questions.jsonl").write_text("".join(f"{json.dumps(r)}\n" for r in rows))
    assert compare.main([str(smoked["raw"]), str(tmp_path), "--benchmark", "longmemeval"]) == 0
    assert "answerable" in (printed := capsys.readouterr().out) and "multi-session" in printed
    scopes = stats.paired_scopes(*map(stats.load_questions, (smoked["raw"], tmp_path)), None, LME)
    assert scopes["all"].gained + scopes["all"].lost == 1
    assert scopes["answerable"].gained == scopes["answerable"].lost == 0
    assert "dev" not in scopes and "held-out" not in scopes


def test_a_smoke_run_does_not_fill_a_row_of_the_modes_table(
    smoked: dict[str, Path], tmp_path: Path
) -> None:
    """A smoke run is not a committed run: its preset still reads no run yet."""
    root = tmp_path / "results"
    root.mkdir()
    shutil.copytree(smoked["raw"], root / smoked["raw"].name)
    text = render.results_text(root, LME)
    waiting = sum(line.startswith("| ") and "no run yet" in line for line in text.splitlines())
    assert waiting == len(LME.presets)


def test_the_manifest_of_a_smoke_run_names_the_settings(smoked: dict[str, Path]) -> None:
    manifest = json.loads((smoked["retrieval-gate-on"] / "manifest.json").read_text("utf-8"))
    assert manifest["kind"] == "retrieval" and manifest["settings"]["smoke"] is True
    assert manifest["settings"]["injectionMaxChars"] == 24000


def test_the_retrieval_arm_makes_no_llm_call_and_needs_no_config(tmp_path: Path) -> None:
    done = shell(
        "--smoke", "--yes", "--preset", "retrieval-gate-off",
        "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
        env={"MEMORY_SUMMARIZER_PROVIDER": "openai"},
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert "write-path LLM calls 0" in done.stdout
    assert "no prices in the config" in done.stdout or "cost n/a" in done.stdout


SCRIPT = FOLDER / "scripts" / "fetch_dataset.sh"


def fetch(script_dir: Path, target: Path, source: Path, size: int | None) -> Any:
    env = {**os.environ, "MEMTRUNK_LONGMEMEVAL_URL": source.as_uri()}
    if size is not None:
        env["MEMTRUNK_LONGMEMEVAL_BYTES"] = str(size)
    return subprocess.run(
        ["bash", str(script_dir / "fetch_dataset.sh"), "--dir", str(target)],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip


@pytest.fixture
def pinned(tmp_path: Path) -> tuple[Path, Path]:
    scripts = tmp_path / "benchmarks" / "longmemeval" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(SCRIPT, scripts / "fetch_dataset.sh")
    shared = tmp_path / "benchmarks" / "_shared"
    shared.mkdir()
    shutil.copy(support.SHARED / "fetch_dataset.sh", shared / "fetch_dataset.sh")
    good = tmp_path / "good.json"
    good.write_text('{"small": "file"}', encoding="utf-8")
    digest = hashlib.sha256(good.read_bytes()).hexdigest()
    (scripts / "longmemeval_s.sha256").write_text(
        f"{digest}  longmemeval_s_cleaned.json\n", encoding="utf-8"
    )
    return scripts, good


def test_the_pin_names_the_file_and_a_sha256() -> None:
    digest, name = (FOLDER / "scripts" / "longmemeval_s.sha256").read_text("utf-8").split()
    assert len(digest) == 64 and int(digest, 16) >= 0
    assert name == "longmemeval_s_cleaned.json"
    assert "277383467" in SCRIPT.read_text(encoding="utf-8")


def test_a_download_with_the_right_size_and_hash_is_written(
    pinned: tuple[Path, Path], tmp_path: Path
) -> None:
    scripts, good = pinned
    done = fetch(scripts, tmp_path / "data", good, good.stat().st_size)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "data" / "longmemeval_s_cleaned.json").read_bytes() == good.read_bytes()
    assert "licensed MIT" in done.stdout and "ShareGPT and UltraChat" in done.stdout


def test_a_download_with_the_wrong_size_is_refused(
    pinned: tuple[Path, Path], tmp_path: Path
) -> None:
    scripts, good = pinned
    done = fetch(scripts, tmp_path / "data", good, good.stat().st_size + 1)
    assert done.returncode == 1
    assert not (tmp_path / "data" / "longmemeval_s_cleaned.json").exists()


def test_a_download_with_the_right_size_and_a_wrong_hash_is_refused(
    pinned: tuple[Path, Path], tmp_path: Path
) -> None:
    scripts, good = pinned
    bad = tmp_path / "bad.json"
    bad.write_text('{"small": "fixe"}', encoding="utf-8")
    done = fetch(scripts, tmp_path / "data", bad, good.stat().st_size)
    assert done.returncode == 1 and "SHA-256 mismatch" in done.stderr
    assert not (tmp_path / "data" / "longmemeval_s_cleaned.json").exists()


def test_the_real_pin_refuses_a_small_file(tmp_path: Path) -> None:
    small = tmp_path / "small.json"
    small.write_text("{}", encoding="utf-8")
    done = fetch(SCRIPT.parent, tmp_path / "data", small, None)
    assert done.returncode == 1 and "size mismatch" in done.stderr
    assert not (tmp_path / "data" / "longmemeval_s_cleaned.json").exists()


def test_a_file_that_is_already_right_needs_no_download(
    pinned: tuple[Path, Path], tmp_path: Path
) -> None:
    scripts, good = pinned
    target = tmp_path / "data"
    target.mkdir()
    shutil.copy(good, target / "longmemeval_s_cleaned.json")
    done = fetch(scripts, target, tmp_path / "absent.json", good.stat().st_size)
    assert done.returncode == 0 and "dataset ok" in done.stdout and "downloading" not in done.stdout


def test_git_ignores_the_local_directories() -> None:
    lines = (FOLDER / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"data/", "runs/", "config/llms*.toml", "!config/llms.example.toml"} <= set(lines)


def test_the_readme_states_the_license_the_records_and_the_pre_registration() -> None:
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    for needed in (
        "MIT",
        "ShareGPT and UltraChat",
        "closed-harness record, which cannot be reproduced here",
        "79.8 percent (375 of 470",
        "Recall_any@5 97.87",
        "4,096 tokens, from `max_tokens` in the config, as in the LoCoMo runs",
        "| Judge output limit | 1,024 tokens",
        "This is the reading that\nwe register before any run.",
        "exact sign test",
    ):
        assert needed in text, needed


GATE_SHA = "ab" * 32


def test_the_weights_hash_comes_from_the_manifest_when_the_gate_is_on() -> None:
    manifest = {"settings": {"selection": {"mode": "on", "artifactSha256": GATE_SHA}}}
    bundled = {"gate_weights": {"file.json": "cd" * 8}}
    assert build.gate_weights(manifest, bundled, ()) == (GATE_SHA[:16], "recorded in the manifest")


def test_a_gate_off_run_names_no_weights_file() -> None:
    bundled = {"gate_weights": {"file.json": "cd" * 8}}
    by_manifest = {"settings": {"selection": {"mode": "off"}}}
    by_preset = ("--selection", "off", "--reader-prompt", "v3")
    for value, reason in (
        build.gate_weights(by_manifest, bundled, ()),
        build.gate_weights({}, bundled, by_preset),
    ):
        assert value is None and "gate is off" in reason


def test_a_run_without_a_gate_record_falls_back_to_the_bundled_file() -> None:
    bundled = {"gate_weights": {"file.json": "cd" * 8}}
    value, note = build.gate_weights({}, bundled, ("--selection", "on"))
    assert value == "cd" * 8 and note.startswith("inferred from the bundled artifact")
    assert build.gate_weights({}, {}, ())[0] is None


def test_the_model_hash_falls_back_to_the_manifest_pin() -> None:
    pinned = {"memory": {"embedding_model": {"onnx_sha256": "ef" * 32}}}
    ingest = [{"turns": 1, "embedding": {"provider": "local", "dim": 4}}]
    assert build.store_section(ingest, pinned)["embedding"]["modelHash"]["value"] == "ef" * 8
    held = [{"turns": 1, "embedding": {"provider": "local", "dim": 4, "modelHash": "12" * 8}}]
    assert build.store_section(held, pinned)["embedding"]["modelHash"]["value"] == "12" * 8


class Recorder:
    """A stand-in for ``subprocess.run`` that keeps the call and reports success."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(command), dict(options.get("env") or {})))
        return subprocess.CompletedProcess(command, 0, stdout="copied", stderr="")


def test_the_twin_copies_the_corpus_with_the_gate_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder()
    monkeypatch.setattr(run.subprocess, "run", recorder)
    twin = run.load_preset("raw-gate-off", profile=LME)
    source, target = tmp_path / "source", tmp_path / "target"
    run.copy_corpus(
        target, source, twin, None, Path("d.json"), run.Console(), smoke=False, profile=LME
    )
    ((command, env),) = recorder.calls
    assert command[command.index("-m") + 1] == "memtrunk_benchmarks.qa_bench"
    assert command[command.index("--from-run") + 1] == str(source)
    assert command[command.index("--out") + 1] == str(target)
    assert command[command.index("--benchmark") + 1] == "longmemeval"
    assert command[command.index("--selection") + 1] == "off"
    assert "--only-gate-differs" in command
    assert "--yes" not in command and "--resume" not in command
    assert env["MEMORY_EMBEDDING_PROVIDER"] == "local"


@pytest.mark.parametrize("name", ARMS)
def test_an_arm_asks_for_the_product_render_and_the_twin_rule_does_not_apply(name: str) -> None:
    arm = run.load_preset(name, profile=LME)
    twin = run.load_preset("raw-gate-off", profile=LME)
    assert (arm.only_gate_differs, twin.only_gate_differs) == (False, True)
    assert arm.args[arm.args.index("--render") + 1] == "product"
    assert "--reader-prompt" not in arm.args and "--consolidate" not in arm.args
    assert arm.mode == "raw" and not arm.consolidates
    assert arm.from_preset == "raw"


@pytest.mark.parametrize(
    ("name", "gate"), [("raw-product-gate-on", "on"), ("raw-product-gate-off", "off")]
)
def test_an_arm_copies_the_corpus_without_the_twin_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, gate: str
) -> None:
    recorder = Recorder()
    monkeypatch.setattr(run.subprocess, "run", recorder)
    arm = run.load_preset(name, profile=LME)
    source, target = tmp_path / "source", tmp_path / "target"
    run.copy_corpus(
        target, source, arm, None, Path("d.json"), run.Console(), smoke=False, profile=LME
    )
    ((command, env),) = recorder.calls
    assert command[command.index("-m") + 1] == "memtrunk_benchmarks.qa_bench"
    assert command[command.index("--from-run") + 1] == str(source)
    assert command[command.index("--out") + 1] == str(target)
    assert command[command.index("--selection") + 1] == gate
    assert command[command.index("--render") + 1] == "product"
    assert "--only-gate-differs" not in command and "--reader-prompt" not in command
    assert "--yes" not in command and "--resume" not in command
    assert env["MEMORY_EMBEDDING_PROVIDER"] == "local"
    assert not any(key.startswith("MEMORY_SUMMARIZER") for key in env)


def test_an_arm_copies_the_newest_finished_raw_run(tmp_path: Path) -> None:
    arm = run.load_preset("raw-product-gate-on", profile=LME)
    with pytest.raises(run.RunFailed, match="run the preset raw first"):
        run.source_run(tmp_path, arm, smoke=False)
    finished(tmp_path, "20261101-abc1234-raw")
    newest = finished(tmp_path, "20261120-def5678-raw-dirty")
    finished(tmp_path, "20261123-bbb2222-raw-product-gate-off")
    finished(tmp_path, "20261123-ccc3333-raw-smoke")
    assert run.source_run(tmp_path, arm, smoke=False) == newest


def test_a_failed_arm_copy_names_the_render_beside_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "differs in settings.k")

    monkeypatch.setattr(run.subprocess, "run", refuse)
    arm = run.load_preset("raw-product-gate-on", profile=LME)
    with pytest.raises(run.RunFailed) as refusal:
        run.copy_corpus(
            tmp_path / "t", tmp_path / "s", arm, None, Path("d.json"), run.Console(),
            smoke=False, profile=LME,
        )  # fmt: skip
    assert "besides the gate and the render" in str(refusal.value)


@pytest.mark.parametrize(
    "line", ["only_gate_differs = false\n", 'from_preset = "raw"\nonly_gate_differs = "no"\n']
)
def test_the_twin_key_needs_a_copy_preset_and_a_boolean(tmp_path: Path, line: str) -> None:
    (tmp_path / "x.toml").write_text(
        f'name = "x"\nrunner = "run_qa"\n{line}args = []\n', encoding="utf-8"
    )
    with pytest.raises(run.ConfigError, match="only_gate_differs"):
        run.load_preset("x", tmp_path, LME)


@pytest.mark.parametrize(("name", "gate"), [(STRONGER[0], "on"), (STRONGER[1], "off")])
def test_a_stronger_arm_copies_the_corpus_and_asks_for_the_model_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, gate: str
) -> None:
    recorder = Recorder()
    monkeypatch.setattr(run.subprocess, "run", recorder)
    arm = run.load_preset(name, profile=LME)
    assert (arm.from_preset, arm.only_gate_differs, arm.allow_model_difference) == (
        "raw", False, True,
    )  # fmt: skip
    assert arm.mode == "raw" and not arm.consolidates
    assert not any("model" in key.lower() for key in arm.env) and "--reader-prompt" not in arm.args
    source, target = tmp_path / "source", tmp_path / "target"
    run.copy_corpus(
        target, source, arm, None, Path("d.json"), run.Console(), smoke=False, profile=LME
    )
    ((command, _),) = recorder.calls
    assert command[command.index("--from-run") + 1] == str(source)
    assert command[command.index("--selection") + 1] == gate
    assert command[command.index("--render") + 1] == "product"
    assert "--allow-model-difference" in command and "--only-gate-differs" not in command


def test_the_arms_without_the_difference_never_pass_the_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder()
    monkeypatch.setattr(run.subprocess, "run", recorder)
    for name in (*ARMS, "raw-gate-off"):
        preset = run.load_preset(name, profile=LME)
        assert preset.allow_model_difference is False
        run.copy_corpus(
            tmp_path / name, tmp_path / "s", preset, None, Path("d.json"), run.Console(),
            smoke=False, profile=LME,
        )  # fmt: skip
    assert all("--allow-model-difference" not in command for command, _ in recorder.calls)


def test_a_stronger_arm_copies_the_newest_finished_raw_run(tmp_path: Path) -> None:
    arm = run.load_preset(STRONGER[0], profile=LME)
    with pytest.raises(run.RunFailed, match="run the preset raw first"):
        run.source_run(tmp_path, arm, smoke=False)
    finished(tmp_path, "20261101-abc1234-raw")
    newest = finished(tmp_path, "20261120-def5678-raw")
    finished(tmp_path, "20261123-bbb2222-raw-product-gate-on-stronger")
    assert run.source_run(tmp_path, arm, smoke=False) == newest


def test_a_failed_stronger_copy_names_the_models_beside_the_gate_and_the_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "differs in settings.k")

    monkeypatch.setattr(run.subprocess, "run", refuse)
    arm = run.load_preset(STRONGER[0], profile=LME)
    with pytest.raises(run.RunFailed) as refusal:
        run.copy_corpus(
            tmp_path / "t", tmp_path / "s", arm, None, Path("d.json"), run.Console(),
            smoke=False, profile=LME,
        )  # fmt: skip
    assert "besides the gate, the render and the models" in str(refusal.value)


@pytest.mark.parametrize(
    ("line", "text"),
    [
        (
            'from_preset = "raw"\nonly_gate_differs = false\nallow_model_difference = "yes"\n',
            "boolean",
        ),
        ("allow_model_difference = true\nonly_gate_differs = false\n", "needs from_preset"),
        ('from_preset = "raw"\nallow_model_difference = true\n', "only_gate_differs = false"),
    ],
)
def test_the_model_difference_key_needs_a_copy_preset_a_boolean_and_no_twin(
    tmp_path: Path, line: str, text: str
) -> None:
    (tmp_path / "x.toml").write_text(
        f'name = "x"\nrunner = "run_qa"\n{line}args = []\n', encoding="utf-8"
    )
    with pytest.raises(run.ConfigError, match=text):
        run.load_preset("x", tmp_path, LME)


def test_the_metrics_record_the_product_render_only_when_a_run_used_it() -> None:
    product = {"settings": {"render": "product"}}
    assert (
        build.reproducibility_section("run", "raw-product-gate-on", product, {}, (), {})["render"]
        == "product"
    )
    assert "render" not in build.reproducibility_section("run", "raw", {"settings": {}}, {}, (), {})


def test_the_metrics_record_the_row_cap_only_when_a_run_used_it() -> None:
    capped = {"settings": {"injectionMaxRowChars": 1000}}
    plain = {"settings": {}}
    arm = build.reproducibility_section("run", "raw-product-gate-on", capped, {}, (), {})
    base = build.reproducibility_section("run", "raw-product-gate-on", plain, {}, (), {})
    assert arm["injectionMaxRowChars"] == 1000 and "injectionMaxRowChars" not in base
    assert arm["configHash"] != base["configHash"]
    schema = json.loads((support.SHARED / "metrics.schema.json").read_text(encoding="utf-8"))
    repro = schema["properties"]["reproducibility"]
    assert repro["properties"]["injectionMaxRowChars"] == {"type": "integer", "minimum": 1}
    assert "injectionMaxRowChars" not in repro["required"]


def test_the_metrics_record_the_row_excerpt_only_when_a_run_used_it() -> None:
    excerpted = {"settings": {"injectionRowExcerpt": True}}
    plain = {"settings": {}}
    arm = build.reproducibility_section("run", "raw-product-gate-on", excerpted, {}, (), {})
    base = build.reproducibility_section("run", "raw-product-gate-on", plain, {}, (), {})
    assert arm["injectionRowExcerpt"] is True and "injectionRowExcerpt" not in base
    assert arm["configHash"] != base["configHash"]
    schema = json.loads((support.SHARED / "metrics.schema.json").read_text(encoding="utf-8"))
    repro = schema["properties"]["reproducibility"]
    assert repro["properties"]["injectionRowExcerpt"] == {"type": "boolean", "const": True}
    assert "injectionRowExcerpt" not in repro["required"]


def test_the_metrics_record_the_exempt_rows_only_when_a_run_used_them() -> None:
    exempted = {"settings": {"injectionRowCapExemptRows": 3}}
    plain = {"settings": {}}
    arm = build.reproducibility_section("run", "raw-product-gate-on", exempted, {}, (), {})
    base = build.reproducibility_section("run", "raw-product-gate-on", plain, {}, (), {})
    assert arm["injectionRowCapExemptRows"] == 3 and "injectionRowCapExemptRows" not in base
    assert arm["configHash"] != base["configHash"]
    schema = json.loads((support.SHARED / "metrics.schema.json").read_text(encoding="utf-8"))
    repro = schema["properties"]["reproducibility"]
    assert repro["properties"]["injectionRowCapExemptRows"] == {"type": "integer", "minimum": 1}
    assert "injectionRowCapExemptRows" not in repro["required"]


def test_the_metrics_record_the_keep_floor_only_when_a_run_used_it() -> None:
    floored = {"settings": {"selectionKeepFloor": 30}}
    plain = {"settings": {}}
    arm = build.reproducibility_section("run", "raw-product-gate-on", floored, {}, (), {})
    base = build.reproducibility_section("run", "raw-product-gate-on", plain, {}, (), {})
    assert arm["selectionKeepFloor"] == 30 and "selectionKeepFloor" not in base
    assert arm["configHash"] != base["configHash"]
    schema = json.loads((support.SHARED / "metrics.schema.json").read_text(encoding="utf-8"))
    repro = schema["properties"]["reproducibility"]
    assert repro["properties"]["selectionKeepFloor"] == {"type": "integer", "minimum": 1}
    assert "selectionKeepFloor" not in repro["required"]


def test_the_metrics_record_the_packer_mode_only_when_a_run_names_it() -> None:
    score = {"settings": {"packerMode": "score"}}
    density = {"settings": {"packerMode": "density"}}
    old = {"settings": {}}
    sections = {
        name: build.reproducibility_section("run", "raw-product-gate-on", manifest, {}, (), {})
        for name, manifest in (("score", score), ("density", density), ("old", old))
    }
    assert sections["score"]["packerMode"] == "score"
    assert sections["density"]["packerMode"] == "density"
    assert "packerMode" not in sections["old"]
    assert len({section["configHash"] for section in sections.values()}) == 3
    schema = json.loads((support.SHARED / "metrics.schema.json").read_text(encoding="utf-8"))
    repro = schema["properties"]["reproducibility"]
    assert repro["properties"]["packerMode"] == {"enum": ["score", "density"]}
    assert "packerMode" not in repro["required"]


def test_a_retrieval_chain_runs_the_retrieval_module_and_asks_for_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder()
    monkeypatch.setattr(run.subprocess, "run", recorder)
    preset = run.load_preset("retrieval-gate-off", profile=LME)
    run.start_chain(
        tmp_path, preset, None, Path("d.json"), run.Console(),
        smoke=False, max_tokens=None, profile=LME,
    )  # fmt: skip
    ((command, env),) = recorder.calls
    assert command[-4:] == ["--dataset", "d.json", "--selection", "off"]
    assert "--yes" not in command and "--require-preflight" not in command
    assert env[run.RETRIEVAL_MODULE_VARIABLE] == "memtrunk_benchmarks.longmemeval_bench"
    qa = Recorder()
    monkeypatch.setattr(run.subprocess, "run", qa)
    run.start_chain(
        tmp_path, run.load_preset("raw", profile=LME), None, Path("d.json"), run.Console(),
        smoke=False, max_tokens=None, profile=LME,
    )  # fmt: skip
    ((qa_command, qa_env),) = qa.calls
    assert qa_command[-1] == "--yes" and "--require-preflight" in qa_command
    assert run.RETRIEVAL_MODULE_VARIABLE not in qa_env


def preset_copy(tmp_path: Path, name: str, edit: Any) -> Path:
    directory = tmp_path / "presets"
    directory.mkdir(exist_ok=True)
    text = (FOLDER / "config" / "presets" / f"{name}.toml").read_text(encoding="utf-8")
    (directory / f"{name}.toml").write_text(edit(text), encoding="utf-8")
    return directory


def test_a_raw_preset_that_consolidates_is_refused(tmp_path: Path) -> None:
    directory = preset_copy(
        tmp_path,
        "raw",
        lambda t: t.replace('args = ["--selection"', 'args = ["--consolidate", "--selection"'),
    )
    with pytest.raises(run.ConfigError, match="declares this preset as raw") as refusal:
        run.load_preset("raw", directory, LME)
    assert "--consolidate makes it llm" in str(refusal.value.problems)


def test_an_llm_preset_that_does_not_consolidate_is_refused(tmp_path: Path) -> None:
    directory = preset_copy(tmp_path, "llm", lambda t: t.replace('"--consolidate", ', ""))
    with pytest.raises(run.ConfigError, match="declares this preset as llm") as refusal:
        run.load_preset("llm", directory, LME)
    assert "the missing --consolidate makes it raw" in str(refusal.value.problems)


def test_a_raw_preset_that_sets_a_summarizer_variable_is_refused(tmp_path: Path) -> None:
    directory = preset_copy(tmp_path, "raw", lambda t: t + 'MEMORY_SUMMARIZER_API_KEY = "x"\n')
    with pytest.raises(
        run.ConfigError, match="a raw preset must not set MEMORY_SUMMARIZER_API_KEY"
    ):
        run.load_preset("raw", directory, LME)


def test_a_consolidating_raw_preset_with_a_summarizer_variable_names_both_faults(
    tmp_path: Path,
) -> None:
    directory = preset_copy(
        tmp_path,
        "raw",
        lambda t: (
            t.replace('args = ["--selection"', 'args = ["--consolidate", "--selection"')
            + 'MEMORY_SUMMARIZER_API_KEY = "x"\n'
        ),
    )
    with pytest.raises(run.ConfigError) as refusal:
        run.load_preset("raw", directory, LME)
    text = " ".join(refusal.value.problems)
    assert "declares this preset as raw" in text and "MEMORY_SUMMARIZER_API_KEY" in text


def test_a_retrieval_preset_that_consolidates_is_refused(tmp_path: Path) -> None:
    directory = preset_copy(
        tmp_path,
        "retrieval-gate-on",
        lambda t: t.replace('args = ["--selection"', 'args = ["--consolidate", "--selection"'),
    )
    with pytest.raises(run.ConfigError, match="must not pass --consolidate"):
        run.load_preset("retrieval-gate-on", directory, LME)


def test_the_locomo_mode_messages_stay_as_they_were(tmp_path: Path) -> None:
    folder = tmp_path / "presets"
    folder.mkdir()
    for name, line in (("d2v3-raw", 'args = ["--consolidate"]'), ("d2v3-llm", "args = []")):
        (folder / f"{name}.toml").write_text(
            f'name = "{name}"\nrunner = "run_qa"\n{line}\n', encoding="utf-8"
        )
    with pytest.raises(run.ConfigError) as raw:
        run.load_preset("d2v3-raw", folder, profiles.LOCOMO)
    with pytest.raises(run.ConfigError) as llm:
        run.load_preset("d2v3-llm", folder, profiles.LOCOMO)
    assert raw.value.problems == ["d2v3-raw.toml: a -raw preset must not pass --consolidate"]
    assert llm.value.problems == ["d2v3-llm.toml: a -llm preset must pass --consolidate"]


def test_the_newest_source_run_is_the_one_that_finished_last(tmp_path: Path) -> None:
    twin = run.load_preset("raw-gate-off", profile=LME)
    names = (
        "20261123-aaa2222-raw",
        "20261123-aaa2222-raw-10",
        "20261123-aaa2222-raw-2",
        "20261123-fff1111-raw",
    )
    for name in names:
        finished(tmp_path, name)

    def stamp(order: tuple[str, ...]) -> None:
        for number, name in enumerate(order):
            os.utime(tmp_path / name / run.FINALIZED, ns=(10**18 + number, 10**18 + number))

    stamp(
        (
            "20261123-fff1111-raw",
            "20261123-aaa2222-raw",
            "20261123-aaa2222-raw-10",
            "20261123-aaa2222-raw-2",
        )
    )
    assert run.source_run(tmp_path, twin, smoke=False).name == "20261123-aaa2222-raw-2"
    stamp(
        (
            "20261123-aaa2222-raw-2",
            "20261123-aaa2222-raw-10",
            "20261123-aaa2222-raw",
            "20261123-fff1111-raw",
        )
    )
    assert run.source_run(tmp_path, twin, smoke=False).name == "20261123-fff1111-raw"
    stamp(
        (
            "20261123-aaa2222-raw-2",
            "20261123-fff1111-raw",
            "20261123-aaa2222-raw",
            "20261123-aaa2222-raw-10",
        )
    )
    assert run.source_run(tmp_path, twin, smoke=False).name == "20261123-aaa2222-raw-10"
    for name in names:
        os.utime(tmp_path / name / run.FINALIZED, ns=(10**18, 10**18))
    assert run.source_run(tmp_path, twin, smoke=False).name == "20261123-aaa2222-raw-10"


def test_the_commit_hash_does_not_pick_the_source_run(tmp_path: Path) -> None:
    twin = run.load_preset("raw-gate-off", profile=LME)
    for name in ("20261123-fff1111-raw", "20261123-aaa2222-raw"):
        finished(tmp_path, name)
    os.utime(tmp_path / "20261123-aaa2222-raw" / run.FINALIZED, ns=(2 * 10**18, 2 * 10**18))
    os.utime(tmp_path / "20261123-fff1111-raw" / run.FINALIZED, ns=(10**18, 10**18))
    assert run.source_run(tmp_path, twin, smoke=False).name == "20261123-aaa2222-raw"


def test_a_failed_twin_copy_tells_the_user_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            command, 1, "", "differs from the source run in settings.k"
        )

    monkeypatch.setattr(run.subprocess, "run", refuse)
    twin = run.load_preset("raw-gate-off", profile=LME)
    with pytest.raises(run.RunFailed) as refusal:
        run.copy_corpus(
            tmp_path / "t", tmp_path / "s", twin, None, Path("d.json"), run.Console(),
            smoke=False, profile=LME,
        )  # fmt: skip
    message = str(refusal.value)
    assert "settings.k" in message and "run the preset raw again" in message


def test_the_metrics_name_the_source_run_of_a_twin() -> None:
    origin = {"from_run": {"runId": "20261123-abc1234-raw", "manifestSha256": "ab" * 32}}
    section = build.reproducibility_section("run", "raw-gate-off", origin, {}, (), {})
    assert section["sourceRunId"]["value"] == "20261123-abc1234-raw"
    assert section["sourceManifestSha256"]["value"] == "ab" * 8
    plain = build.reproducibility_section("run", "raw", {}, {}, (), {})
    assert plain["sourceRunId"]["value"] is None and plain["sourceRunId"]["nullReason"]


def test_the_weights_note_says_where_the_hash_came_from(smoked: dict[str, Path]) -> None:
    source = metrics_of(smoked["retrieval-gate-on"])["reproducibility"]["weightsHashSource"]
    assert "smoke" in source
    bundled = {"gate_weights": {"f.json": "cd" * 8}}
    section = build.reproducibility_section(
        "r", "raw", {}, {"hashes": bundled}, ("--selection", "on"), {}
    )
    assert section["weightsHash"]["value"] == "cd" * 8
    assert section["weightsHashSource"].startswith("inferred from the bundled artifact")
