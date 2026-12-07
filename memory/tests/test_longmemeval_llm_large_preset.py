"""The preset ``llm-large`` and the label of a per-bucket sample in the tables.

The numbers come from the committed ``llm`` run and from the files of the folder. No test starts a
run, and no test makes a network call.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from tests import locomo_benchmark_support as support

support.require_folder()
profiles = support.load_script("bench_profile")
tables = support.load_script("tables")
stats_util = support.load_script("stats_util")

LME = profiles.LONGMEMEVAL
RESULTS = LME.folder / "results"
README = " ".join((LME.folder / "README.md").read_text(encoding="utf-8").split())
LLM = "20261125-4c2758d-llm"
PRESET = LME.folder / "config" / "presets" / "llm-large.toml"


def manifest_of(run: str) -> dict:
    return json.loads((RESULTS / run / "manifest.json").read_text(encoding="utf-8"))


def test_the_preset_is_the_llm_preset_with_a_sample_of_70_for_each_bucket() -> None:
    large = tomllib.loads(PRESET.read_text(encoding="utf-8"))
    small = tomllib.loads((PRESET.parent / "llm.toml").read_text(encoding="utf-8"))
    assert large["name"] == "llm-large" and large["runner"] == small["runner"] == "run_qa"
    assert large["env"] == small["env"]
    swapped = [
        "70" if a == "10" and b == "--seed" else a
        for a, b in zip(small["args"], [*small["args"][1:], ""], strict=True)
    ]
    assert large["args"] == swapped
    assert (
        "--consolidate" in large["args"]
        and large["args"][large["args"].index("--selection") + 1] == "on"
    )
    assert LME.presets["llm-large"] == "llm" and "llm-large" in LME.preset_names


def test_the_sample_has_390_questions_because_four_buckets_hold_fewer_than_70() -> None:
    available = {
        name: found for name, (_, found) in manifest_of(LLM)["selection"]["by_bucket"].items()
    }
    assert sum(available.values()) == 500
    assert sum(min(70, count) for count in available.values()) == 390
    assert sorted(name for name, count in available.items() if count < 70) == [
        "abstention",
        "single-session-assistant",
        "single-session-preference",
        "single-session-user",
    ]


def test_the_readme_gives_the_size_the_pairing_and_the_planning_cost() -> None:
    assert "stratified sample of 390 of the 500 questions" in README
    assert "It holds the 70 ids of `llm`" in README
    assert "0.08 USD for each question" in README and "about 31 USD" in README
    assert "Four buckets hold fewer than 70" in README and "0.001 USD" in README
    assert "at most about 9 percent of the 390 questions" in README
    assert "The `llm` preset is the 70-question subset" in README
    assert "--preset llm-large --runs-dir" in README
    assert "Neither row is comparable with the 500-question rows" in README


def test_the_modes_table_shows_the_partial_run_of_the_preset_through_its_pin() -> None:
    run = "20261128-3b282b4-llm-large-partial"
    chosen = tables.select_runs(RESULTS, ["llm-large"])["llm-large"]
    assert chosen[0] == run
    row = tables.mode_row("llm-large", chosen)
    questions = "325 (subset: per_type 70, seed 0, partial: 5 of 6 shards, 325 of 390 questions)"
    assert row[:5] == ["llm", "`llm-large`", questions, "79.38", "74.7 to 83.4"]
    assert row[8] == "n/a" and row[-1] == f"`{run}`"
    metrics = json.loads((RESULTS / run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["scores"]["overall"]["correct"] == 258
    assert metrics["reproducibility"]["missingShards"] == [4]
    flat = " ".join(README.split())
    assert "It scores 258 of 325, which is 79.38 percent." in flat
    assert "The 95 percent interval is 74.7 to 83.4 percent." in flat
    assert "Shard 4 did not finish." in flat
    assert "The score does not compare with a whole run." in flat
    assert "30.10" not in flat
    settings = json.loads((RESULTS / run / "manifest.json").read_text(encoding="utf-8"))["settings"]
    assert not {"selectionKeepFloor", "injectionMaxRowChars", "injectionRowExcerpt"} & set(settings)
    assert "injectionRowCapExemptRows" not in settings
    assert "so the run uses the default settings." in flat
    assert "stratified sample of 390 of the 500 questions" in LME.results_note
    assert "Neither row is comparable with the 500-question rows" in LME.results_note


def test_a_per_bucket_sample_is_a_subset_in_the_tables_without_a_change_to_metrics_json() -> None:
    committed = json.loads((RESULTS / LLM / "metrics.json").read_text(encoding="utf-8"))
    assert committed["run"]["subset"] is None
    metrics = tables.valid_metrics(RESULTS / LLM)
    assert metrics is not None and metrics["run"]["subset"] == {"per_type": 10, "seed": 0}
    assert tables.subset_text(metrics) == "per_type 10, seed 0"
    assert tables.mode_row("llm", (LLM, metrics))[2] == "70 (subset: per_type 10, seed 0)"
    index = (RESULTS / "INDEX.md").read_text(encoding="utf-8")
    assert f"| {LLM}" not in index and "| per_type 10, seed 0 |" in index


def test_the_subset_of_a_manifest_comes_from_the_per_bucket_size_only() -> None:
    sample = {"selection": {"rule": "per-bucket", "per_bucket": 70, "seed": 3}}
    assert stats_util.selection_subset(sample) == {"per_type": 70, "seed": 3}
    assert stats_util.selection_subset({}) is None
    assert stats_util.selection_subset({"selection": {"rule": "all"}}) is None


def built_subset(tmp_path: Path, manifest: dict) -> dict | None:
    build = support.load_script("metrics_build")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    metrics = build.build_metrics(
        tmp_path, [], run_id="r", benchmark="longmemeval", mode="llm", preset="llm-large",
        env={}, prices={}, abstention_reason="x",
    )  # fmt: skip
    return metrics["run"]["subset"]


def test_a_new_run_records_its_per_bucket_sample_as_the_subset(tmp_path: Path) -> None:
    sample = {"selection": {"rule": "per-bucket", "per_bucket": 70, "seed": 0}, "settings": {}}
    assert built_subset(tmp_path, sample) == {"per_type": 70, "seed": 0}


def test_a_run_with_a_limit_keeps_the_limit_as_its_subset(tmp_path: Path) -> None:
    limited = {"settings": {"limit": 5, "seed": 0}, "selection": {"per_bucket": 10, "seed": 0}}
    assert built_subset(tmp_path, limited) == {"limit": 5, "seed": 0}


def test_a_whole_run_has_no_subset(tmp_path: Path) -> None:
    assert built_subset(tmp_path, {"settings": {}}) is None
