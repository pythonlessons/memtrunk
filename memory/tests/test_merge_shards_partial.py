"""A partial merge of shard runs: ``merge_shards --without-shards``.

Every run here is an offline smoke run. No test reaches an endpoint or the network.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from tests import locomo_benchmark_support as support
from tests.settings_support import reset_settings_caches
from tests.test_public_qa_shards import (
    ISOLATION_KEYS,
    LAUNCHER,
    QUESTIONS,
    RUN_SH,
    copy_shards,
    plan,
    qa,
    read,
    shard_runs,
    shell,
    write,
)

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_store, merge_shards, qa_bench  # noqa: E402

support.require_folder()
build = support.load_script("metrics_build")
tables = support.load_script("tables")
verify = support.load_script("verify_results")
stats_util = support.load_script("stats_util")
profiles = support.load_script("bench_profile")
run_script = support.load_script("bench_run")

_ENV_PREFIXES = ("MEMORY_", "MEMTRUNK_")
COUNT = 3


def _memory_env() -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if name.startswith(_ENV_PREFIXES)}


@pytest.fixture(scope="module")
def env_before() -> dict[str, str]:
    return _memory_env()


@pytest.fixture(scope="module")
def runs(
    tmp_path_factory: pytest.TempPathFactory, env_before: dict[str, str]
) -> dict[str, list[Path]]:
    """One whole smoke run and its three shards, made once for the module."""
    root = tmp_path_factory.mktemp("partial")
    with pytest.MonkeyPatch.context() as patch:
        for name in ISOLATION_KEYS:
            patch.setenv(name, "")
            patch.delenv(name)
        for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
            patch.delenv(name)
        patch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        patch.setenv("MEMORY_RERANKER_PROVIDER", "none")
        try:
            whole = root / "whole"
            assert qa("--out", str(whole)) == 0
            return {"whole": [whole], "shards": shard_runs(root / "three", COUNT)}
        finally:
            reset_settings_caches()
            reset_memory_engine_for_testing()


def test_the_smoke_runs_leave_the_environment_as_they_found_it(
    runs: dict[str, list[Path]], env_before: dict[str, str]
) -> None:
    assert _memory_env() == env_before


_SCRATCH: list[Path] = []


@pytest.fixture(autouse=True)
def scratch(tmp_path: Path) -> Iterator[None]:
    _SCRATCH[:] = [tmp_path / "present"]
    yield
    _SCRATCH.clear()


def present(runs: dict[str, list[Path]], *missing: int) -> list[Path]:
    """Copies of the shards that are present, in a directory of their own.

    A finished shard that lies next to the given ones is refused when it is named, so a missing
    shard must be missing from the directory too."""
    kept = [s for index, s in enumerate(runs["shards"], 1) if index not in missing]
    return copy_shards(kept, _SCRATCH[0] / uuid.uuid4().hex)


def partial(runs: dict[str, list[Path]], tmp_path: Path, *missing: int) -> tuple[Path, dict]:
    out = tmp_path / "merged"
    manifest = merge_shards.merge(
        present(runs, *missing), out, dataset=None, smoke=True, without=missing
    )
    return out, manifest


def rows_of(directory: Path, name: str) -> list[dict[str, Any]]:
    path = directory / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def kept_ids(*missing: int) -> list[str]:
    items = plan().items
    return [item.id for p, item in enumerate(items) if p % COUNT + 1 not in missing]


class TestHappyPath:
    def test_the_partial_run_holds_the_questions_of_the_present_shards_in_plan_order(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        out, manifest = partial(runs, tmp_path, 2)
        assert [r["id"] for r in rows_of(out, "read")] == kept_ids(2)
        assert [r["id"] for r in rows_of(out, "judge")] == kept_ids(2)
        assert manifest["questions"] == len(kept_ids(2)) < QUESTIONS
        assert (out / "DONE").read_text() == "done\n"

    def test_every_row_equals_the_row_of_the_unsharded_run(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        out, _ = partial(runs, tmp_path, 2)
        whole = {r["id"]: r for r in rows_of(runs["whole"][0], "judge")}
        for row in rows_of(out, "judge"):
            assert row == whole[row["id"]]

    def test_the_summary_equals_the_unsharded_summary_restricted_to_the_same_questions(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        out, _ = partial(runs, tmp_path, 2)
        summary, whole = read(out / "summary.json"), read(runs["whole"][0] / "summary.json")
        keep = set(kept_ids(2))
        judged = [r for r in rows_of(runs["whole"][0], "judge") if r["id"] in keep]
        assert summary["complete"] is True
        assert summary["overall"]["questions"] == len(keep) < whole["overall"]["questions"]
        assert summary["overall"]["correct"] == sum(bool(r["correct"]) for r in judged)

    def test_the_manifest_names_the_shards_the_missing_shard_and_the_missing_questions(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        _, manifest = partial(runs, tmp_path, 2)
        shards = present(runs, 2)
        assert manifest["shards"] == COUNT
        assert manifest["shard_run_ids"] == [s.name for s in shards]
        assert manifest["missing_shards"] == [2]
        assert manifest["planned_questions"] == QUESTIONS
        assert manifest["missing_questions"] == QUESTIONS - len(kept_ids(2))
        assert manifest["selection"]["selected"] == len(kept_ids(2))
        assert sum(n for n, _ in manifest["selection"]["by_bucket"].values()) == len(kept_ids(2))
        assert "shard" not in manifest

    def test_the_questions_that_are_missing_belong_to_the_named_shard_by_the_shard_rule(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        out, manifest = partial(runs, tmp_path, 2)
        owned = {item.id for item in qa_bench.shard_items(plan().items, 2, COUNT)}
        assert owned.isdisjoint(r["id"] for r in rows_of(out, "read"))
        assert len(owned) == manifest["missing_questions"]

    def test_two_missing_shards_make_a_partial_run_too(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        out, manifest = partial(runs, tmp_path, 1, 3)
        assert manifest["missing_shards"] == [1, 3]
        assert [r["id"] for r in rows_of(out, "judge")] == kept_ids(1, 3)

    def test_a_merge_without_the_option_is_a_whole_run_and_has_no_partial_key(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        manifest = merge_shards.merge(runs["shards"], tmp_path / "all", dataset=None, smoke=True)
        assert not {"missing_shards", "planned_questions", "missing_questions"} & manifest.keys()
        assert manifest["shards"] == COUNT and len(manifest["shard_run_ids"]) == COUNT

    def test_the_given_directory_of_an_unfinished_named_shard_is_left_out(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        shards = copy_shards(runs["shards"], tmp_path / "in")
        (shards[1] / "DONE").unlink()
        manifest = merge_shards.merge(
            shards, tmp_path / "out", dataset=None, smoke=True, without=[2]
        )
        assert manifest["missing_shards"] == [2]
        assert manifest["shard_run_ids"] == [shards[0].name, shards[2].name]

    def test_the_command_line_names_the_partial_run(
        self,
        runs: dict[str, list[Path]],
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        argv = ["--out", str(tmp_path / "m"), "--smoke", "--without-shards", "2", "--shards"]
        assert merge_shards.main([*argv, *map(str, present(runs, 2))]) == 0
        assert "partial, shards [2] missing" in capsys.readouterr().out


class TestRefusals:
    def refuse(self, shards: list[Path], tmp_path: Path, message: str, without: list[int]) -> None:
        out = tmp_path / "merged"
        with pytest.raises((qa_bench.RunRefused, _qa_store.StoreError), match=message):
            merge_shards.merge(shards, out, dataset=None, smoke=True, without=without)
        assert not out.exists() or not any(out.iterdir())

    def test_a_missing_shard_that_nothing_names_is_refused_as_before(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        self.refuse(present(runs, 2), tmp_path, r"shard 2 of 3 is missing", [])

    def test_a_missing_shard_that_the_option_does_not_name_is_refused(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        self.refuse(
            present(runs, 2, 3), tmp_path, r"shard 3 of 3 is missing.*--without-shards", [2]
        )

    def test_a_finished_shard_cannot_be_named(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        self.refuse(runs["shards"], tmp_path, r"shard 2 is finished: it cannot be named", [2])

    def test_a_shard_that_is_not_part_of_the_run_cannot_be_named(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        self.refuse(present(runs, 2), tmp_path, r"names shard 7: the run has 3 shards", [2, 7])
        self.refuse(runs["shards"], tmp_path, r"names shard 0: the run has 3 shards", [0])

    def test_a_shard_named_twice_is_refused(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        self.refuse(present(runs, 2), tmp_path, r"names a shard twice", [2, 2])

    def test_no_present_shard_is_a_refusal(self, tmp_path: Path) -> None:
        self.refuse([], tmp_path, r"no finished shard is given", [1])

    def test_a_present_shard_that_is_not_finished_is_refused_when_it_is_not_named(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        shards = copy_shards(runs["shards"], tmp_path / "in")
        (shards[0] / "DONE").unlink()
        shutil.rmtree(shards[1])
        self.refuse([shards[0], shards[2]], tmp_path, r"not finished", [2])


def _metrics(runs: dict[str, list[Path]], tmp_path: Path, *missing: int) -> dict[str, Any]:
    out, _ = partial(runs, tmp_path, *missing)
    return build.build_metrics(
        out, [], run_id="r", benchmark="longmemeval", mode="raw", preset="raw",
        env={}, prices={}, abstention_reason="x",
    )  # fmt: skip


class TestMetricsAndLabel:
    def test_metrics_carry_the_missing_shards_and_the_label(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        metrics = _metrics(runs, tmp_path, 2)
        label = f"2 of 3 shards, {len(kept_ids(2))} of {QUESTIONS} questions"
        assert metrics["reproducibility"]["missingShards"] == [2]
        assert metrics["run"]["subset"]["partial"] == label
        assert tables.subset_text(metrics) == f"partial: {label}"

    def test_a_whole_run_has_neither_the_key_nor_the_label(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        out = tmp_path / "all"
        merge_shards.merge(runs["shards"], out, dataset=None, smoke=True)
        metrics = build.build_metrics(
            out, [], run_id="r", benchmark="longmemeval", mode="raw", preset="raw",
            env={}, prices={}, abstention_reason="x",
        )  # fmt: skip
        assert "missingShards" not in metrics["reproducibility"]
        assert metrics["run"]["subset"] is None

    def test_a_sample_keeps_its_own_subset_next_to_the_label(self) -> None:
        manifest = {
            "selection": {"per_bucket": 70, "seed": 0},
            "missing_shards": [4],
            "shards": 6,
            "questions": 325,
            "planned_questions": 390,
        }
        assert stats_util.partial_label(manifest) == "5 of 6 shards, 325 of 390 questions"
        assert stats_util.partial_label({"shards": 6}) is None

    def test_the_label_text_is_the_one_of_the_readme(self) -> None:
        metrics = {
            "run": {
                "subset": {
                    "per_type": 70,
                    "seed": 0,
                    "partial": "5 of 6 shards, 325 of 390 questions",
                }
            }
        }
        assert tables.subset_text(metrics) == (
            "per_type 70, seed 0, partial: 5 of 6 shards, 325 of 390 questions"
        )

    def test_the_schema_holds_the_key_as_optional(self) -> None:
        schema = json.loads((support.SHARED / "metrics.schema.json").read_text(encoding="utf-8"))
        repro = schema["properties"]["reproducibility"]
        assert repro["properties"]["missingShards"]["type"] == "array"
        assert "missingShards" not in repro["required"]

    def test_a_partial_run_never_takes_the_place_of_the_newest_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        whole = {"run": {"preset": "llm-large", "smoke": False}, "reproducibility": {}}
        part = {
            "run": {"preset": "llm-large", "smoke": False},
            "reproducibility": {"missingShards": [4]},
        }
        by_name = {"20260102-b": part, "20260101-a": whole}
        for name in by_name:
            (tmp_path / name).mkdir()
        monkeypatch.setattr(tables, "valid_metrics", lambda d: copy.deepcopy(by_name.get(d.name)))
        monkeypatch.setattr(tables, "pinned_runs", lambda results: {})
        found = tables.select_runs(tmp_path, ["llm-large"])
        assert found["llm-large"] is not None and found["llm-large"][0] == "20260101-a"

    def test_a_pin_may_show_a_partial_run_and_the_row_stays_labelled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        part = {
            "run": {"preset": "llm-large", "smoke": False, "subset": {"partial": "5 of 6 shards"}},
            "reproducibility": {"missingShards": [4]},
        }
        (tmp_path / "20260102-b").mkdir()
        monkeypatch.setattr(tables, "valid_metrics", lambda d: copy.deepcopy(part))
        monkeypatch.setattr(tables, "pinned_runs", lambda results: {"llm-large": "20260102-b"})
        found = tables.select_runs(tmp_path, ["llm-large"])
        assert found["llm-large"] is not None and tables.is_partial(found["llm-large"][1])
        assert "partial: 5 of 6 shards" in tables.subset_text(found["llm-large"][1])


class TestVerifier:
    def check(
        self,
        manifest: dict[str, Any],
        metrics: dict[str, Any],
        tmp_path: Path,
        results: str | None = None,
    ) -> list[str]:
        directory = tmp_path / "20260101-run"
        directory.mkdir(parents=True, exist_ok=True)
        write(directory / "manifest.json", manifest)
        if results is not None:
            (directory / "RESULTS.md").write_text(results, encoding="utf-8")
        problems: list[str] = []
        verify.check_partial(directory, metrics, problems)
        return problems

    def pair(self, runs: dict[str, list[Path]], tmp_path: Path) -> tuple[dict, dict]:
        out, manifest = partial(runs, tmp_path, 2)
        metrics = build.build_metrics(
            out, [], run_id="r", benchmark="longmemeval", mode="raw", preset="raw",
            env={}, prices={}, abstention_reason="x",
        )  # fmt: skip
        return manifest, metrics

    def test_a_consistent_partial_run_passes(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        manifest, metrics = self.pair(runs, tmp_path)
        assert self.check(manifest, metrics, tmp_path / "v") == []

    def test_results_md_must_carry_the_notice_of_a_partial_run(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        manifest, metrics = self.pair(runs, tmp_path)
        notice = stats_util.partial_notice(stats_util.partial_label(manifest) or "")
        assert self.check(manifest, metrics, tmp_path / "a", f"# R\n\n{notice}") == []
        problems = self.check(manifest, metrics, tmp_path / "b", "# R\n\n- Preset: `raw`\n")
        assert any("RESULTS.md must name the partial run" in p for p in problems)
        wrong = "# R\n\n- Partial run: 3 of 3 shards, 7 of 7 questions.\n"
        assert any("RESULTS.md" in p for p in self.check(manifest, metrics, tmp_path / "c", wrong))

    def test_results_md_of_a_whole_run_must_not_claim_a_partial_run(self, tmp_path: Path) -> None:
        metrics = {"run": {"subset": None}, "reproducibility": {}}
        problems = self.check({"shards": 3}, metrics, tmp_path, "# R\n\n- Partial run: x.\n")
        assert any("RESULTS.md" in p for p in problems)

    def test_a_whole_run_passes(self, tmp_path: Path) -> None:
        metrics = {"run": {"subset": None}, "reproducibility": {}}
        assert self.check({"shards": 3}, metrics, tmp_path) == []

    def test_a_manifest_with_missing_shards_and_metrics_without_the_key_is_refused(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        manifest, metrics = self.pair(runs, tmp_path)
        del metrics["reproducibility"]["missingShards"]
        assert any(
            "missingShards differs" in p for p in self.check(manifest, metrics, tmp_path / "v")
        )

    def test_a_partial_run_without_the_label_is_refused(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        manifest, metrics = self.pair(runs, tmp_path)
        metrics["run"]["subset"] = None
        assert any(
            "needs the partial label" in p for p in self.check(manifest, metrics, tmp_path / "v")
        )

    def test_a_wrong_label_is_refused(self, runs: dict[str, list[Path]], tmp_path: Path) -> None:
        manifest, metrics = self.pair(runs, tmp_path)
        metrics["run"]["subset"]["partial"] = "3 of 3 shards, 7 of 7 questions"
        assert any(
            "needs the partial label" in p for p in self.check(manifest, metrics, tmp_path / "v")
        )

    def test_the_key_and_the_label_without_missing_shards_in_the_manifest_are_refused(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        manifest, metrics = self.pair(runs, tmp_path)
        for key in ("missing_shards", "planned_questions", "missing_questions"):
            del manifest[key]
        problems = self.check(manifest, metrics, tmp_path / "v")
        assert any("missingShards differs" in p for p in problems)
        assert any("needs the partial label" in p for p in problems)

    def test_counts_that_do_not_fit_the_missing_shards_are_refused(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        manifest, metrics = self.pair(runs, tmp_path)
        bad = {**manifest, "shard_run_ids": manifest["shard_run_ids"][:1]}
        assert any("do not fit" in p for p in self.check(bad, metrics, tmp_path / "v"))
        bad = {**manifest, "missing_questions": manifest["missing_questions"] + 1}
        assert any("do not fit" in p for p in self.check(bad, metrics, tmp_path / "w"))
        bad = {**manifest, "missing_shards": [9], "shards": 3}
        metrics["reproducibility"]["missingShards"] = [9]
        assert any("do not fit" in p for p in self.check(bad, metrics, tmp_path / "x"))


class TestRunScript:
    def test_the_run_script_parses_the_option_as_a_list_of_shard_numbers(self) -> None:
        parser = run_script.build_parser("longmemeval")
        args = parser.parse_args(["--merge-shards", "6", "--without-shards", "4", "5"])
        assert args.merge_shards == 6 and args.without_shards == [4, 5]
        assert parser.parse_args([]).without_shards == ()

    def test_the_merge_command_of_the_run_script_names_the_missing_shards(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        seen: list[list[str]] = []

        def fake(command: list[str], **_: Any) -> Any:
            seen.append(command)
            return type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        for index in (1, 2, 3):
            shard = tmp_path / f"20260101-abc-raw-shard{index}of3-smoke"
            shard.mkdir()
            if index != 2:
                (shard / "DONE").write_text("done\n")
        monkeypatch.setattr(run_script.subprocess, "run", fake)
        monkeypatch.setattr(
            run_script,
            "find_run",
            lambda runs, today, commit, preset, **k: (
                f"{today}-{commit}-{preset}-shard{k['shard'][0]}of{k['shard'][1]}-smoke",
                False,
            ),
        )
        monkeypatch.setattr(run_script, "runner_environment", lambda *a, **k: {})
        preset = type("P", (), {"name": "raw"})()
        run_script.join_shards(
            tmp_path,
            tmp_path / "out",
            3,
            preset,
            None,
            None,
            run_script.Console(tmp_path / "log"),
            smoke=True,
            commit="abc",
            dirty=False,
            today="20260101",
            without=[2],
        )
        command = seen[0]
        assert command[-3:] == ["--smoke", "--without-shards", "2"]
        shard_dirs = [c for c in command if "shard" in c and c.endswith("-smoke")]
        assert len(shard_dirs) == 3 and shard_dirs[-1].endswith("shard2of3-smoke")


# --- the run.sh path, the launcher and the export of a merged run ---------------------------


@pytest.fixture(scope="module")
def launched(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The three smoke shards of the preset raw that run.sh made, with their run_env.json."""
    root = tmp_path_factory.mktemp("launched")
    for index in (1, 2, 3):
        done = shell(
            RUN_SH, "--smoke", "--yes", "--preset", "raw", "--shard", f"{index}/{COUNT}",
            "--runs-dir", str(root / "runs"), "--results-dir", str(root / "unused"),
        )  # fmt: skip
        assert done.returncode == 0, done.stdout + done.stderr
    return root / "runs"


def runs_copy(launched: Path, tmp_path: Path, *remove: int) -> Path:
    runs = tmp_path / "runs"
    shutil.copytree(launched, runs, ignore=shutil.ignore_patterns("store", ".run_qa.lock*"))
    for index in remove:
        shutil.rmtree(next(runs.glob(f"*shard{index}of{COUNT}*")))
    return runs


def join(runs: Path, tmp_path: Path, *extra: str) -> Any:
    return shell(
        RUN_SH, "--smoke", "--yes", "--preset", "raw", "--merge-shards", str(COUNT), *extra,
        "--runs-dir", str(runs), "--results-dir", str(tmp_path / "results"),
    )  # fmt: skip


class TestRunShPath:
    def test_a_named_shard_that_is_finished_is_refused_through_run_sh(
        self, launched: Path, tmp_path: Path
    ) -> None:
        runs = runs_copy(launched, tmp_path)
        done = join(runs, tmp_path, "--without-shards", "2")
        assert done.returncode == 1 and "shard 2 is finished" in done.stderr
        assert not (tmp_path / "results").exists()

    def test_a_missing_named_shard_makes_a_labelled_partial_run(
        self, launched: Path, tmp_path: Path
    ) -> None:
        runs = runs_copy(launched, tmp_path, 2)
        done = join(runs, tmp_path, "--without-shards", "2")
        assert done.returncode == 0, done.stdout + done.stderr
        label = f"2 of 3 shards, {len(kept_ids(2))} of {QUESTIONS} questions"
        assert f"partial run: {label}" in done.stdout
        (result,) = [p for p in (tmp_path / "results").iterdir() if p.is_dir()]
        results_text = (result / "RESULTS.md").read_text(encoding="utf-8")
        assert f"- Partial run: {label}." in results_text
        assert f"partial: {label}" in (tmp_path / "results" / "INDEX.md").read_text()

    def test_a_second_merge_names_the_partial_run_and_refuses_another_request(
        self, launched: Path, tmp_path: Path
    ) -> None:
        runs = runs_copy(launched, tmp_path, 2)
        assert join(runs, tmp_path, "--without-shards", "2").returncode == 0
        again = join(runs, tmp_path, "--without-shards", "2")
        assert again.returncode == 0 and "this run is finished (a partial run: 2 of 3 shards" in (
            again.stdout
        )
        for extra in ((), ("--without-shards", "3")):
            refused = join(runs, tmp_path, *extra)
            assert refused.returncode == 1
            assert "partial run without shards [2]" in refused.stderr and "--new" in refused.stderr

    def test_a_whole_run_refuses_a_request_for_a_partial_one(
        self, launched: Path, tmp_path: Path
    ) -> None:
        runs = runs_copy(launched, tmp_path)
        assert join(runs, tmp_path).returncode == 0
        refused = join(runs, tmp_path, "--without-shards", "2")
        assert refused.returncode == 1 and "a join of every shard" in refused.stderr

    def test_the_option_needs_the_merge(self, tmp_path: Path) -> None:
        done = shell(
            RUN_SH, "--smoke", "--yes", "--preset", "raw", "--without-shards", "2",
            "--runs-dir", str(tmp_path / "r"), "--results-dir", str(tmp_path / "x"),
        )  # fmt: skip
        assert done.returncode == 1 and "--without-shards needs --merge-shards" in done.stderr


class TestLauncher:
    def merge(self, runs: Path, tmp_path: Path, *markers: str, extra: tuple[str, ...] = ()) -> Any:
        logs = runs / "shard-logs"
        logs.mkdir(parents=True)
        for marker in markers:
            (logs / marker).write_text("")
        return shell(
            LAUNCHER, "--merge", "--smoke", "--preset", "raw", "--runs-dir", str(runs),
            "--results-dir", str(tmp_path / "results"), "--shards", str(COUNT), "--pause", "1",
            *extra,
        )  # fmt: skip

    def test_the_merge_does_not_wait_for_a_named_shard_and_exports_a_partial_run(
        self, launched: Path, tmp_path: Path
    ) -> None:
        runs = runs_copy(launched, tmp_path, 2)
        done = self.merge(
            runs, tmp_path, "shard-1.finished", "shard-2.failed", "shard-3.finished",
            extra=("--without-shards", "2"),
        )  # fmt: skip
        assert done.returncode == 0, done.stdout + done.stderr
        assert "partial run: 2 of 3 shards" in done.stdout

    def test_without_the_option_a_failed_shard_still_stops_the_merge(
        self, launched: Path, tmp_path: Path
    ) -> None:
        runs = runs_copy(launched, tmp_path, 2)
        done = self.merge(runs, tmp_path, "shard-1.finished", "shard-2.failed", "shard-3.finished")
        assert done.returncode == 1 and "shard 2 did not finish" in done.stderr

    def test_the_option_is_refused_without_the_merge_and_for_a_shard_outside_the_run(
        self, tmp_path: Path
    ) -> None:
        base = ["--smoke", "--preset", "raw", "--runs-dir", str(tmp_path), "--shards", "3"]
        done = shell(LAUNCHER, *base, "--without-shards", "2")
        assert done.returncode == 2 and "works with --merge only" in done.stderr
        done = shell(LAUNCHER, "--merge", *base, "--without-shards", "7")
        assert done.returncode == 2 and "names shard 7: the run has 3 shards" in done.stderr
        done = shell(LAUNCHER, "--merge", *base, "--without-shards")
        assert done.returncode == 2 and "needs the numbers" in done.stderr
        done = shell(LAUNCHER, "--merge", *base, "--without-shards", "2", "2")
        assert done.returncode == 2 and "names a shard twice" in done.stderr

    def test_the_dry_run_prints_the_merge_command_with_the_option(self, tmp_path: Path) -> None:
        done = shell(
            LAUNCHER, "--dry-run", "--merge", "--preset", "raw", "--runs-dir", str(tmp_path / "r"),
            "--shards", "6", "--without-shards", "4", "5",
        )  # fmt: skip
        assert "--merge-shards 6 --without-shards 4 5" in done.stdout

    def test_the_launcher_script_is_valid_bash(self) -> None:
        assert shell(LAUNCHER, "--help").returncode == 0


class TestModuleGuards:
    def test_a_named_shard_that_is_finished_next_to_the_given_ones_is_refused(
        self, launched: Path, tmp_path: Path
    ) -> None:
        runs = runs_copy(launched, tmp_path)
        given = [next(runs.glob(f"*shard{i}of{COUNT}*")) for i in (1, 3)]
        with pytest.raises(qa_bench.RunRefused, match="shard 2 is finished"):
            merge_shards.merge(given, tmp_path / "m", dataset=None, smoke=True, without=[2])

    def test_an_unfinished_sibling_of_a_named_shard_is_accepted(
        self, launched: Path, tmp_path: Path
    ) -> None:
        runs = runs_copy(launched, tmp_path)
        (next(runs.glob(f"*shard2of{COUNT}*")) / "DONE").unlink()
        given = [next(runs.glob(f"*shard{i}of{COUNT}*")) for i in (1, 3)]
        manifest = merge_shards.merge(given, tmp_path / "m", dataset=None, smoke=True, without=[2])
        assert manifest["missing_shards"] == [2]

    def test_a_manifest_that_is_not_an_object_is_left_to_the_load_of_the_merge(
        self, runs: dict[str, list[Path]], tmp_path: Path
    ) -> None:
        shards = copy_shards(runs["shards"], tmp_path / "in")
        shutil.rmtree(shards[1])
        (shards[0] / "manifest.json").write_text("[]", encoding="utf-8")
        for without in ([], [2]):
            with pytest.raises(qa_bench.RunRefused, match="not a shard run"):
                merge_shards.merge(
                    [shards[0], shards[2]],
                    tmp_path / "m",
                    dataset=None,
                    smoke=True,
                    without=without,
                )


class TestExportMerged:
    def merged(self, launched: Path, tmp_path: Path) -> Path:
        runs = runs_copy(launched, tmp_path, 2)
        given = sorted(runs.glob(f"*of{COUNT}-smoke*"))
        out = runs / "20261129-3354b7c-raw-partial"
        merge_shards.merge(given, out, dataset=None, smoke=True, without=[2])
        return out

    def run_export(self, merged: Path, results: Path, env: Path, *extra: str) -> Any:
        script = support.SHARED.parent / "longmemeval" / "scripts" / "export_merged.py"
        return subprocess.run(
            [sys.executable, str(script), str(merged), "--results-dir", str(results),
             "--env", str(env), "--preset", "raw", "--smoke", *extra],
            capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
        )  # fmt: skip

    def test_the_script_exports_a_partial_run_with_the_environment_of_the_given_record(
        self, launched: Path, tmp_path: Path
    ) -> None:
        collect = support.load_script("collect_env")
        record = collect.collect(support.SHARED.parents[1], "longmemeval")
        record["note"] = "the tree of the shards"
        env = tmp_path / "env.json"
        write(env, record)
        merged = self.merged(launched, tmp_path)
        done = self.run_export(merged, tmp_path / "results", env)
        assert done.returncode == 0, done.stdout + done.stderr
        final = Path(done.stdout.strip().splitlines()[-1])
        assert read(final / "environment.json")["note"] == "the tree of the shards"
        run = read(final / "run.json")
        assert "tree" in run["runner_environment"]
        assert "- Partial run: 2 of 3 shards" in (final / "RESULTS.md").read_text(encoding="utf-8")
        problems: list[str] = []
        verify.verify_run(final, problems)
        assert problems == []
        label = f"2 of 3 shards, {len(kept_ids(2))} of {QUESTIONS} questions"
        metrics = tables.valid_metrics(final)
        assert metrics is not None and tables.is_partial(metrics)
        row = tables.mode_row("raw", (final.name, metrics))
        assert f"(subset: partial: {label})" in row[2]
        assert dict(tables.index_extras(metrics))["Subset"] == f"partial: {label}"

    def test_the_script_refuses_a_run_that_no_merge_made(self, tmp_path: Path) -> None:
        whole = tmp_path / "plain"
        whole.mkdir()
        write(whole / "manifest.json", {"shards": 1})
        write(tmp_path / "env.json", {})
        done = self.run_export(whole, tmp_path / "results", tmp_path / "env.json")
        assert done.returncode == 1 and "not a merged run" in done.stderr
