"""How the benchmark scripts show a run that read its corpus with other models than its source.

The runner records ``modelDifference`` in the manifest. The metrics bundle, the schema, the
verifier, the export and the generated tables must carry it and must not mix such a run into the
row of a headline preset. The tests use the committed LongMemEval results as input.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()
build = support.load_script("metrics_build")
schema = support.load_script("metrics_schema")
tables = support.load_script("tables")
verify = support.load_script("verify_results")
export = support.load_script("export_run")

COMMITTED = support.REPOSITORY / "benchmarks" / "longmemeval" / "results"
BASE = "20261125-49e7431-raw-product-gate-on"
PRESET = "raw-product-gate-on"
STRONGER = "raw-product-gate-on-stronger"
FULL = "a" * 64


def committed_metrics() -> dict[str, Any]:
    return json.loads((COMMITTED / BASE / "metrics.json").read_text(encoding="utf-8"))


def put_run(results: Path, name: str, preset: str, *, difference: bool) -> Path:
    metrics = committed_metrics()
    metrics["run"]["preset"] = preset
    if difference:
        metrics["reproducibility"]["modelDifference"] = True
    directory = results / name
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return directory


# --- the metrics bundle and the schema --------------------------------------------------------


def section(manifest: dict[str, Any]) -> dict[str, Any]:
    return build.reproducibility_section("run", PRESET, manifest, {}, (), {})


def test_the_metrics_record_the_model_difference_only_when_the_manifest_says_so() -> None:
    assert section({"settings": {}, "modelDifference": True})["modelDifference"] is True
    assert "modelDifference" not in section({"settings": {}})
    assert "modelDifference" not in section({"settings": {}, "modelDifference": False})


def test_the_schema_accepts_the_key_as_true_and_nothing_else() -> None:
    metrics = committed_metrics()
    assert "modelDifference" not in metrics["reproducibility"]
    assert schema.metrics_problems(metrics) == []
    metrics["reproducibility"]["modelDifference"] = True
    assert schema.metrics_problems(metrics) == []
    for bad in (False, "yes", None):
        metrics["reproducibility"]["modelDifference"] = bad
        assert schema.metrics_problems(metrics), bad


def test_the_json_schema_file_is_the_generated_one() -> None:
    written = json.loads((support.SHARED / "metrics.schema.json").read_text(encoding="utf-8"))
    assert written == schema.build_schema()
    assert written["properties"]["reproducibility"]["properties"]["modelDifference"] == {
        "const": True
    }


# --- the verifier -----------------------------------------------------------------------------


def twin_problems(
    tmp_path: Path, manifest: dict[str, Any], recorded: dict[str, Any], preset: str = STRONGER
) -> list[str]:
    directory = tmp_path / "run"
    directory.mkdir(exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    origin = manifest.get("from_run") or {}
    short = FULL[: build.SOURCE_HASH_LENGTH] if origin else None
    metrics = committed_metrics()
    metrics["run"]["preset"] = preset
    metrics["reproducibility"] = {
        "sourceRunId": {"value": origin.get("runId")},
        "sourceManifestSha256": {"value": short},
        **recorded,
    }
    (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    problems: list[str] = []
    verify.check_twin(directory, metrics, problems)
    return problems


COPY = {"from_run": {"runId": "source", "manifestSha256": FULL}}


def test_the_verifier_ties_the_model_difference_of_the_metrics_to_the_manifest(
    tmp_path: Path,
) -> None:
    assert (
        twin_problems(tmp_path, {**COPY, "modelDifference": True}, {"modelDifference": True}) == []
    )
    assert twin_problems(tmp_path, COPY, {}) == []
    assert twin_problems(tmp_path, {**COPY, "modelDifference": True}, {}) == [
        "run: metrics.json reproducibility.modelDifference differs from manifest.json"
    ]
    assert twin_problems(tmp_path, COPY, {"modelDifference": True}) == [
        "run: metrics.json reproducibility.modelDifference differs from manifest.json"
    ]


def test_the_verifier_refuses_a_model_difference_without_a_source_run(tmp_path: Path) -> None:
    assert twin_problems(tmp_path, {"modelDifference": True}, {"modelDifference": True}) == [
        "run: manifest.json holds modelDifference but no from_run"
    ]
    assert twin_problems(tmp_path, {}, {}) == []


@pytest.mark.parametrize(
    ("preset", "refused"),
    [
        (STRONGER, False),
        ("raw-product-gate-off-stronger", False),
        (PRESET, True),
        ("unknown", True),
    ],
)
def test_the_verifier_refuses_a_model_difference_on_a_preset_that_does_not_declare_it(
    tmp_path: Path, preset: str, refused: bool
) -> None:
    problems = twin_problems(
        tmp_path, {**COPY, "modelDifference": True}, {"modelDifference": True}, preset
    )
    expected = [
        f"run: manifest.json holds modelDifference, but the preset {preset} "
        "does not set allow_model_difference"
    ]
    assert problems == (expected if refused else [])


def test_the_verifier_does_not_look_at_the_preset_of_a_run_without_the_difference(
    tmp_path: Path,
) -> None:
    assert twin_problems(tmp_path, COPY, {}, "unknown") == []


# --- the export -------------------------------------------------------------------------------


def test_the_export_names_the_difference_in_the_header_only_for_such_a_run() -> None:
    plain = committed_metrics()
    flagged = copy.deepcopy(plain)
    flagged["reproducibility"]["modelDifference"] = True
    assert export.model_difference_line(plain) == ""
    assert "other than the source run" in export.model_difference_line(flagged)
    assert export.model_difference_line(flagged).endswith("\n")


# --- the generated tables ---------------------------------------------------------------------


def test_a_run_with_other_models_is_never_the_newest_run_of_a_preset(tmp_path: Path) -> None:
    results = tmp_path / "results"
    put_run(results, BASE, PRESET, difference=False)
    put_run(results, "20261126-bbbbbbb-" + PRESET, PRESET, difference=True)
    assert tables.select_runs(results, [PRESET])[PRESET][0] == BASE
    newer = "20261126-bbbbbbb-" + PRESET
    put_run(tmp_path / "control", newer, PRESET, difference=False)
    put_run(tmp_path / "control", BASE, PRESET, difference=False)
    assert tables.select_runs(tmp_path / "control", [PRESET])[PRESET][0] == newer


def test_a_preset_with_only_runs_with_other_models_reads_no_run_yet(tmp_path: Path) -> None:
    results = tmp_path / "results"
    put_run(results, "20261126-bbbbbbb-" + STRONGER, STRONGER, difference=True)
    assert tables.select_runs(results, [STRONGER]) == {STRONGER: None}
    assert tables.NO_RUN in tables.modes_table(results, [STRONGER])


def test_a_pin_shows_the_run_with_other_models_and_the_row_says_so(tmp_path: Path) -> None:
    results = tmp_path / "results"
    put_run(results, BASE, PRESET, difference=False)
    name = "20261126-bbbbbbb-" + STRONGER
    put_run(results, name, STRONGER, difference=True)
    (results / "history.toml").write_text(
        f'[pinned_runs]\n{STRONGER} = "{name}"\n', encoding="utf-8"
    )
    chosen = tables.select_runs(results, [PRESET, STRONGER])
    assert chosen[STRONGER][0] == name and chosen[PRESET][0] == BASE
    stronger_row = tables.mode_row(STRONGER, chosen[STRONGER])
    plain_row = tables.mode_row(PRESET, chosen[PRESET])
    assert stronger_row[1] == f"`{STRONGER}`{tables.OTHER_MODELS}"
    assert plain_row[1] == f"`{PRESET}`"


def test_a_pin_of_a_run_with_other_models_to_a_headline_preset_is_refused(tmp_path: Path) -> None:
    results = tmp_path / "results"
    name = "20261126-bbbbbbb-" + STRONGER
    put_run(results, name, STRONGER, difference=True)
    (results / "history.toml").write_text(f'[pinned_runs]\n{PRESET} = "{name}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid committed run of the preset"):
        tables.select_runs(results, [PRESET])


def test_a_pinned_run_with_other_models_needs_a_stronger_preset_name(tmp_path: Path) -> None:
    results = tmp_path / "results"
    name = "20261126-bbbbbbb-" + PRESET
    put_run(results, name, PRESET, difference=True)
    (results / "history.toml").write_text(f'[pinned_runs]\n{PRESET} = "{name}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="has other models than its source"):
        tables.select_runs(results, [PRESET])
    plain = tmp_path / "plain"
    put_run(plain, name, PRESET, difference=False)
    (plain / "history.toml").write_text(f'[pinned_runs]\n{PRESET} = "{name}"\n', encoding="utf-8")
    assert tables.select_runs(plain, [PRESET])[PRESET][0] == name


def test_the_committed_runs_do_not_change_the_table(tmp_path: Path) -> None:
    shutil.copytree(COMMITTED / BASE, tmp_path / BASE)
    row = tables.mode_row(PRESET, tables.select_runs(tmp_path, [PRESET])[PRESET])
    assert row[1] == f"`{PRESET}`"


# --- the config files stay out of git ---------------------------------------------------------


def ignored(path: str) -> bool:
    command = ["git", "-C", str(support.REPOSITORY), "check-ignore", "-q", path]
    return subprocess.run(command, check=False).returncode == 0


@pytest.mark.parametrize("benchmark", ["locomo", "longmemeval"])
def test_git_ignores_every_config_file_but_the_example(benchmark: str) -> None:
    config = f"benchmarks/{benchmark}/config"
    assert ignored(f"{config}/llms.toml")
    assert ignored(f"{config}/llms-stronger.toml")
    assert not ignored(f"{config}/llms.example.toml")
    assert (support.REPOSITORY / config / "llms.example.toml").is_file()


@pytest.mark.parametrize("benchmark", ["locomo", "longmemeval"])
def test_the_example_config_holds_no_key_and_each_readme_tells_to_copy_it(benchmark: str) -> None:
    folder = support.REPOSITORY / "benchmarks" / benchmark
    example = (folder / "config" / "llms.example.toml").read_text(encoding="utf-8")
    assert "sk-" not in example and 'key_file = "~/.config/memtrunk/reader.key"' in example
    assert {"model", "max_tokens"} <= set(tomllib.loads(example)["reader"])
    text = " ".join((folder / "README.md").read_text(encoding="utf-8").split())
    assert "Copy `config/llms.example.toml` to `config/llms-stronger.toml`" in text
    assert "Git ignores every `config/llms*.toml` file except the example" in text
