"""Shards of one QA run: ``--shard I/N``, ``merge_shards`` and the launcher.

Every run here is an offline smoke run. No test reaches an endpoint or the network, and no test
sleeps in the runner: the launcher tests give the supervisors a pause of one second at most.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from tests import locomo_benchmark_support as support
from tests.settings_support import reset_settings_caches

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _qa_store,
    longmemeval_bench,
    merge_shards,
    qa_bench,
)

support.require_folder()
run = support.load_script("bench_run")
spend = support.load_script("spend_watch")
verify = support.load_script("verify_results")
export = support.load_script("export_run")
profiles = support.load_script("bench_profile")

LME = profiles.LONGMEMEVAL
LAUNCHER = LME.folder / "run_sharded.sh"
RUN_SH = LME.folder / "run.sh"
SPEC = qa_bench.SPECS["longmemeval"]
QUESTIONS = 7

# The module fixture runs the whole benchmark smoke once. It needs more than the 120 s default on a loaded runner.
pytestmark = pytest.mark.timeout(300)
_ENV_PREFIXES = ("MEMORY_", "MEMTRUNK_")
ISOLATION_KEYS = (
    "MEMTRUNK_CONFIG_DIR",
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_RERANKER_PROVIDER",
)


def plan(shard: tuple[int, int] | None = None, **options: Any) -> qa_bench.Plan:
    return qa_bench.load_plan(
        SPEC,
        smoke=True,
        dataset=None,
        include_adversarial=False,
        limit=options.get("limit"),
        seed=0,
        sample_per_type=options.get("sample_per_type"),
        shard=shard,
    )


def qa(*argv: str) -> int:
    reset_settings_caches()
    reset_memory_engine_for_testing()
    return asyncio.run(qa_bench.amain(["--benchmark", "longmemeval", "--smoke", *argv]))


@pytest.fixture
def qa_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    yield
    os.environ.clear()
    os.environ.update(saved)


def shard_runs(root: Path, count: int, *extra: str) -> list[Path]:
    outs = [root / f"shard{index}of{count}" for index in range(1, count + 1)]
    for index, out in enumerate(outs, 1):
        assert qa("--shard", f"{index}/{count}", "--out", str(out), *extra) == 0
        assert (out / "DONE").is_file()
    return outs


def _memory_env() -> dict[str, str]:
    return {name: value for name, value in os.environ.items() if name.startswith(_ENV_PREFIXES)}


@pytest.fixture(scope="module")
def env_before() -> dict[str, str]:
    return _memory_env()


@pytest.fixture(scope="module")
def runs(
    tmp_path_factory: pytest.TempPathFactory, env_before: dict[str, str]
) -> dict[str, list[Path]]:
    """Smoke runs made once for the module: the whole run, and two and three shards of it."""
    root = tmp_path_factory.mktemp("shards")
    with pytest.MonkeyPatch.context() as patch:
        # A run sets these variables itself. The patch restores only a variable that it touched,
        # so each one is recorded here, and a later test on the worker does not meet the store
        # of the last shard.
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
            limited = root / "whole-limit"
            assert qa("--limit", "5", "--out", str(limited)) == 0
            return {
                "whole": [whole],
                "whole-limit": [limited],
                "2": shard_runs(root / "two", 2),
                "3": shard_runs(root / "three", 3),
                "2-limit": shard_runs(root / "two-limit", 2, "--limit", "5"),
            }
        finally:
            reset_settings_caches()
            reset_memory_engine_for_testing()


def copy_shards(sources: list[Path], root: Path) -> list[Path]:
    """Copies without the store, so a test can damage a shard and keep the originals."""
    return [
        Path(shutil.copytree(source, root / source.name, ignore=shutil.ignore_patterns("store")))
        for source in sources
    ]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def ids(directory: Path, stage: str) -> list[str]:
    return [
        json.loads(line)["id"] for line in (directory / f"{stage}.jsonl").read_text().splitlines()
    ]


def digest(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


# --- the selection of a shard ---------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 3, 4, 7, 9])
@pytest.mark.parametrize("options", [{}, {"limit": 5}, {"sample_per_type": 1}])
def test_the_shards_are_disjoint_cover_the_plan_and_are_stable(
    count: int, options: dict[str, Any]
) -> None:
    whole = [item.id for item in plan(**options).items]
    parts = [
        [item.id for item in plan((index, count), **options).items] for index in range(1, count + 1)
    ]
    assert sorted(i for part in parts for i in part) == sorted(whole)
    assert len({i for part in parts for i in part}) == len(whole)
    assert parts == [
        [item.id for item in plan((index, count), **options).items] for index in range(1, count + 1)
    ]


def test_a_shard_holds_the_plan_positions_that_are_its_index_minus_one_modulo_the_count() -> None:
    whole = [item.id for item in plan().items]
    assert len(whole) == QUESTIONS
    for index in range(1, 4):
        assert [item.id for item in plan((index, 3)).items] == whole[index - 1 :: 3]


def test_one_shard_of_one_is_the_whole_plan() -> None:
    assert plan((1, 1)) == plan()


def test_a_shard_holds_only_the_cases_of_its_questions() -> None:
    part = plan((2, 3))
    assert [case.user_id for case in part.cases] == [item.case for item in part.items]


def test_the_selection_rule_is_the_rule_of_the_whole_plan() -> None:
    assert {plan((i, 2), limit=5).selection["rule"] for i in (1, 2)} == {"limit"}
    assert {plan((i, 3)).selection["rule"] for i in (1, 2, 3)} == {"all"}
    assert plan((1, 3)).selection["available"] == plan().selection["available"]


def test_each_shard_has_its_own_question_hash() -> None:
    hashes = {plan((i, 3)).selection["question_ids_sha256"] for i in (1, 2, 3)}
    assert len(hashes) == 3 and plan().selection["question_ids_sha256"] not in hashes


async def test_a_case_with_several_questions_cannot_be_sharded(
    qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reset_settings_caches()
    reset_memory_engine_for_testing()
    argv = ["--benchmark", "locomo", "--smoke", "--shard", "1/2", "--out", str(tmp_path / "x")]
    assert await qa_bench.amain(argv) == 1
    assert "one selected question for each case" in capsys.readouterr().err


@pytest.mark.parametrize("text", ["0/3", "4/3", "1/0", "a/3", "2", "1/2/3", "-1/3", "/3"])
def test_a_bad_shard_option_is_refused(
    text: str, qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        qa(f"--shard={text}", "--out", str(tmp_path / "x"))
    assert "use I/N" in capsys.readouterr().err


# --- the manifest and the resume key --------------------------------------------------------


def test_the_smoke_runs_leave_the_environment_as_they_found_it(
    runs: dict[str, list[Path]], env_before: dict[str, str]
) -> None:
    assert _memory_env() == env_before


def test_the_manifest_holds_shard_only_when_the_run_is_a_shard(runs: dict[str, list[Path]]) -> None:
    assert "shard" not in read(runs["whole"][0] / "manifest.json")
    assert [read(d / "manifest.json")["shard"] for d in runs["3"]] == [
        {"index": index, "count": 3} for index in (1, 2, 3)
    ]


def test_the_question_hash_differs_for_each_shard_in_the_manifest(
    runs: dict[str, list[Path]],
) -> None:
    found = {read(d / "manifest.json")["selection"]["question_ids_sha256"] for d in runs["3"]}
    assert len(found) == 3
    assert [read(d / "manifest.json")["questions"] for d in runs["3"]] == [3, 2, 2]


def test_a_shard_resumes_as_the_same_shard_only(
    qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "s"
    assert qa("--shard", "1/3", "--out", str(out)) == 0
    assert qa("--shard", "1/3", "--out", str(out), "--resume") == 0
    capsys.readouterr()
    for asked in (["--shard", "2/3"], ["--shard", "1/2"], []):
        assert qa(*asked, "--out", str(out), "--resume") == 1
        assert "the stored run is shard 1/3" in capsys.readouterr().err


def test_a_whole_run_does_not_resume_as_a_shard(
    qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "w"
    assert qa("--out", str(out)) == 0
    assert qa("--shard", "1/1", "--out", str(out), "--resume") == 1
    assert "the stored run is the whole run and this run asks for shard 1/1" in (
        capsys.readouterr().err
    )


# --- a shard is not a result ----------------------------------------------------------------


def test_export_refuses_a_shard_and_names_the_merge_tool(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    with pytest.raises(export.ExportError, match=r"shard 2/3.*merge_shards"):
        export.export(
            runs["3"][1], tmp_path / "out", "20261128-abc1234-raw-smoke",
            dataset=None, smoke=True, env={}, preset="raw", prices={}, hosts=[], profile=LME,
        )  # fmt: skip
    assert not (tmp_path / "out").exists()


def test_verify_refuses_a_directory_with_a_shard_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text('{"shard": {"index": 1, "count": 2}}', encoding="utf-8")
    problems: list[str] = []
    verify.verify_run(tmp_path, problems)
    assert len(problems) == 1 and "merge_shards" in problems[0]


# --- the merge ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "whole"),
    [("2", "whole"), ("3", "whole"), ("2-limit", "whole-limit")],
)
def test_the_merge_gives_the_summary_of_the_unsharded_run(
    key: str, whole: str, runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    before = [digest(shard) for shard in runs[key]]
    out = tmp_path / "merged"
    merged = merge_shards.merge(runs[key], out, dataset=None, smoke=True)
    assert [digest(shard) for shard in runs[key]] == before
    assert read(out / "summary.json") == read(runs[whole][0] / "summary.json")
    assert (out / "DONE").read_text() == "done\n"
    assert merged["shards"] == len(runs[key])
    assert merged["shard_run_ids"] == [shard.name for shard in runs[key]]
    unsharded = read(runs[whole][0] / "manifest.json")
    joined = read(out / "manifest.json")
    assert "shard" not in joined
    different = {k for k in unsharded.keys() | joined.keys() if unsharded.get(k) != joined.get(k)}
    assert different == {"shards", "shard_run_ids", "timing"}


@pytest.mark.parametrize("key", ["2", "3"])
def test_the_merged_rows_follow_the_plan_order(
    key: str, runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    out = tmp_path / "merged"
    merge_shards.merge(runs[key], out, dataset=None, smoke=True)
    order = [item.id for item in plan().items]
    for stage in ("recall", "read", "judge"):
        assert ids(out, stage) == order
    assert ids(out, "ingest") == [item.case for item in plan().items]


def test_the_merge_sorts_rows_that_a_shard_wrote_in_completion_order(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["3"], tmp_path / "in")
    for shard in shards:
        rows = (shard / "judge.jsonl").read_text().splitlines()
        (shard / "judge.jsonl").write_text("\n".join(reversed(rows)) + "\n")
    out = tmp_path / "merged"
    merge_shards.merge(shards, out, dataset=None, smoke=True)
    assert ids(out, "judge") == [item.id for item in plan().items]


def test_the_shards_may_be_given_in_any_order(runs: dict[str, list[Path]], tmp_path: Path) -> None:
    out = tmp_path / "merged"
    merge_shards.merge(list(reversed(runs["3"])), out, dataset=None, smoke=True)
    assert ids(out, "judge") == [item.id for item in plan().items]
    assert read(out / "manifest.json")["shard_run_ids"] == [d.name for d in runs["3"]]


def test_the_merge_places_the_helper_files_by_case(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["3"], tmp_path / "in")
    for shard in shards:
        ingest = list((_qa_store.load_rows(shard / "ingest.jsonl")).values())
        calls = [
            {"id": f"{row['store_user']}:{n}", "case": row["id"]}
            for row in reversed(ingest)
            for n in (0, 1)
        ]
        gold = [{"id": row["store_user"], "refs": {}} for row in reversed(ingest)]
        orphan = {"id": f"longmemeval-gone~{shard.name[5]}", "refs": {}}
        for name, rows in (("summarizer_calls", calls), ("gold", [orphan, *gold])):
            (shard / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "merged"
    merged = merge_shards.merge(shards, out, dataset=None, smoke=True)
    cases = [item.case for item in plan().items]
    assert [
        row["case"] for row in _qa_store.load_rows(out / "summarizer_calls.jsonl").values()
    ] == [case for case in cases for _ in (0, 1)]
    kept = ids(out, "gold")
    assert [i.split("~")[0] for i in kept[:QUESTIONS]] == cases
    assert kept[QUESTIONS:] == [f"longmemeval-gone~{n}" for n in (1, 2, 3)]
    assert merged["write_path"]["summarizerCalls"] == 2 * QUESTIONS


def test_the_merged_stage_times_sum_the_work_and_keep_the_longest_shard(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["3"], tmp_path / "in")
    for factor, shard in enumerate(shards, 1):
        stages = read(shard / "stages.json")
        stages["stages"]["ingest"]["wallSeconds"] = 10.0 * factor
        write(shard / "stages.json", stages)
    out = tmp_path / "merged"
    merge_shards.merge(shards, out, dataset=None, smoke=True)
    joined = read(out / "stages.json")["stages"]
    assert joined["ingest"]["wallSeconds"] == 60.0
    assert joined["ingest"]["elapsedWallSeconds"] == 30.0
    assert [r["shard"] for r in joined["ingest"]["runs"]] == [1, 2, 3]
    assert list(joined) == list(read(shards[0] / "stages.json")["stages"])


def test_the_merged_manifest_sums_the_token_ceilings(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["2"], tmp_path / "in")
    for shard, ceiling in zip(shards, (100, 250), strict=True):
        manifest = read(shard / "manifest.json")
        manifest["throughput"]["max_total_tokens"] = ceiling
        write(shard / "manifest.json", manifest)
    out = tmp_path / "merged"
    merge_shards.merge(shards, out, dataset=None, smoke=True)
    assert read(out / "manifest.json")["throughput"]["max_total_tokens"] == 350


def refused(shards: list[Path], tmp_path: Path, message: str, **options: Any) -> None:
    out = tmp_path / "merged"
    with pytest.raises((qa_bench.RunRefused, _qa_store.StoreError), match=message):
        merge_shards.merge(shards, out, dataset=None, smoke=options.get("smoke", True))
    assert not out.exists() or not any(out.iterdir())


def test_the_merge_refuses_a_missing_shard(runs: dict[str, list[Path]], tmp_path: Path) -> None:
    refused(runs["3"][:2], tmp_path, r"shard 3 of 3 is missing")
    refused([runs["3"][0], runs["3"][2]], tmp_path, r"shard 2 of 3 is missing")


def test_the_merge_refuses_a_shard_that_is_given_twice(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    refused([*runs["2"], runs["2"][0]], tmp_path, r"shard 1/2 is given twice")
    copies = copy_shards(runs["2"], tmp_path / "in")
    twin = Path(shutil.copytree(copies[0], tmp_path / "in" / "twin"))
    refused([copies[0], twin, copies[1]], tmp_path, r"shard 1/2 is given twice")


def test_the_merge_refuses_shards_of_two_counts(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    refused([runs["2"][0], runs["3"][1]], tmp_path, r"has 2 shards")


def test_the_merge_refuses_a_whole_run(runs: dict[str, list[Path]], tmp_path: Path) -> None:
    refused([runs["whole"][0], *runs["2"]], tmp_path, r"not a shard run")


@pytest.mark.parametrize("damage", ["DONE", "incomplete", "stage"])
def test_the_merge_refuses_an_unfinished_shard(
    damage: str, runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["2"], tmp_path / "in")
    if damage == "DONE":
        (shards[1] / "DONE").unlink()
    elif damage == "incomplete":
        write(shards[1] / "summary.json", read(shards[1] / "summary.json") | {"complete": False})
    else:
        stages = read(shards[1] / "stages.json")
        stages["stages"]["judge"]["runs"][-1]["completed"] = False
        write(shards[1] / "stages.json", stages)
    refused(shards, tmp_path, r"not finished|no completed run of the stage judge")


@pytest.mark.parametrize(
    ("block", "field", "value", "named"),
    [
        ("settings", "k", 3, "settings.k"),
        ("reader", "model", "other-reader", "reader.model"),
        ("judge", "template_sha256", "0" * 64, "judge"),
        ("versions", "memtrunk", "0.0.1", "versions.memtrunk"),
        ("memory", "retrieval", "other", "memory.retrieval"),
    ],
)
def test_the_merge_refuses_shards_with_other_settings_prompts_or_code(
    block: str, field: str, value: Any, named: str, runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["2"], tmp_path / "in")
    manifest = read(shards[1] / "manifest.json")
    manifest[block][field] = value
    write(shards[1] / "manifest.json", manifest)
    refused(shards, tmp_path, rf"differs from {shards[0].name} in '{named}")


def test_the_merge_refuses_shards_of_two_trees(runs: dict[str, list[Path]], tmp_path: Path) -> None:
    shards = copy_shards(runs["2"], tmp_path / "in")
    for shard, commit in zip(shards, ("abc1234", "def5678"), strict=True):
        write(shard / "run_env.json", {"variables": {}, "tree": {"commit": commit, "dirty": False}})
    refused(shards, tmp_path, r"differs from .* in run_env.json")


def test_the_merge_ignores_the_embedder_fingerprint_which_depends_on_the_run_directory(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["2"], tmp_path / "in")
    for shard, fingerprint in zip(shards, ("a" * 16, "b" * 16), strict=True):
        manifest = read(shard / "manifest.json")
        manifest["memory"]["embedder_url_fingerprint"] = fingerprint
        write(shard / "manifest.json", manifest)
    merge_shards.merge(shards, tmp_path / "merged", dataset=None, smoke=True)


def test_the_merge_refuses_a_question_that_is_in_two_shards(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["3"], tmp_path / "in")
    stolen = (runs["3"][0] / "judge.jsonl").read_text().splitlines()[0]
    with (shards[1] / "judge.jsonl").open("a") as handle:
        handle.write(stolen + "\n")
    refused(shards, tmp_path, r"does not hold exactly its questions")


def test_the_merge_refuses_a_shard_that_lacks_a_question(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["3"], tmp_path / "in")
    rows = (shards[0] / "read.jsonl").read_text().splitlines()
    (shards[0] / "read.jsonl").write_text("\n".join(rows[:-1]) + "\n")
    refused(shards, tmp_path, r"read.jsonl does not hold exactly its questions")


def test_the_merge_refuses_shards_that_hold_other_questions_than_the_plan_gives_them(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["2-limit"], tmp_path / "in")
    assert read(shards[0] / "manifest.json")["selection"]["rule"] == "limit"
    for shard in shards:
        manifest = read(shard / "manifest.json")
        manifest["settings"]["limit"] = None
        write(shard / "manifest.json", manifest)
    refused(shards, tmp_path, r"holds other questions than shard 1/2")


def test_the_merge_refuses_a_file_it_cannot_place(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["2"], tmp_path / "in")
    (shards[0] / "retrieval.jsonl").write_text("")
    refused(shards, tmp_path, r"retrieval.jsonl is a file that a merge cannot place")


def test_the_merge_refuses_a_target_that_holds_files(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    out = tmp_path / "merged"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(qa_bench.RunRefused, match="new or empty directory"):
        merge_shards.merge(runs["2"], out, dataset=None, smoke=True)
    assert (out / "keep.txt").read_text() == "x"


def test_the_merge_refuses_smoke_shards_without_the_smoke_flag(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    dataset = tmp_path / "data.json"
    dataset.write_text("[]")
    with pytest.raises(qa_bench.RunRefused, match="--smoke must match"):
        merge_shards.merge(runs["2"], tmp_path / "merged", dataset=dataset, smoke=False)


def test_the_merge_command_line_prints_one_line_and_exits_zero_or_one(
    runs: dict[str, list[Path]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "merged"
    assert merge_shards.main(["--out", str(out), "--smoke", "--shards", *map(str, runs["2"])]) == 0
    assert "joined 2 shards: 7 questions" in capsys.readouterr().out
    assert merge_shards.main(["--out", str(out), "--smoke", "--shards", *map(str, runs["2"])]) == 1
    assert "error: --out must be a new or empty directory" in capsys.readouterr().err


# --- run.sh and the launcher ----------------------------------------------------------------


def shell(script: Path, *arguments: str, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "MEMTRUNK_PYTHON": sys.executable,
        "MEMTRUNK_LONGMEMEVAL_POLL": "0.2",
        "MEMTRUNK_MEMORY_EXTENSIONS": "off",
    }
    return subprocess.run(
        ["bash", str(script), *arguments],
        env=env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
        check=False,
    )  # fmt: skip


def test_the_run_id_of_a_shard_has_a_tag_and_never_matches_the_whole_run(tmp_path: Path) -> None:
    import datetime

    day = datetime.date(2026, 11, 28)
    assert run.make_run_id(day, "abc1234", "llm", smoke=False, dirty=False, shard=(2, 6)) == (
        "20261128-abc1234-llm-shard2of6"
    )
    (tmp_path / "20261127-abc1234-llm-shard2of6").mkdir()
    assert run.find_run(tmp_path, "20261128", "abc1234", "llm", smoke=False, dirty=False) == (
        "20261128-abc1234-llm", False
    )  # fmt: skip
    assert run.find_run(
        tmp_path, "20261128", "abc1234", "llm", smoke=False, dirty=False, shard=(2, 6)
    ) == ("20261127-abc1234-llm-shard2of6", False)
    assert run.find_run(
        tmp_path, "20261128", "abc1234", "llm", smoke=False, dirty=False, shard=(3, 6)
    ) == ("20261128-abc1234-llm-shard3of6", False)


def test_the_runner_gets_the_shard_option_and_the_record_gets_the_tree() -> None:
    preset = run.load_preset("raw", profile=LME)
    args = run.runner_arguments(
        preset, None, Path("d.json"), smoke=False, profile=LME, shard=(2, 6)
    )
    assert args[-2:] == ["--shard", "2/6"]
    assert "--shard" not in run.runner_arguments(
        preset, None, Path("d.json"), smoke=False, profile=LME
    )
    record = run.environment_record(
        preset, None, smoke=True, tree={"commit": "abc1234", "dirty": False}
    )
    assert record["tree"] == {"commit": "abc1234", "dirty": False}
    assert "tree" not in run.environment_record(preset, None, smoke=True)


@pytest.mark.parametrize("text", ["2/6", "1/1"])
def test_run_sh_takes_a_good_shard_option(text: str) -> None:
    assert run.shard_argument(text) == tuple(int(part) for part in text.split("/"))


@pytest.mark.parametrize("text", ["0/6", "7/6", "6", "a/b", "1/"])
def test_run_sh_refuses_a_bad_shard_option(text: str) -> None:
    with pytest.raises(run.argparse.ArgumentTypeError):
        run.shard_argument(text)


def test_run_sh_refuses_a_shard_of_a_retrieval_preset(tmp_path: Path) -> None:
    done = shell(
        RUN_SH, "--smoke", "--yes", "--preset", "retrieval-gate-on", "--shard", "1/2",
        "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
    )  # fmt: skip
    assert done.returncode == 1 and "splits the questions of a QA preset" in done.stderr


def test_run_sh_refuses_a_smoke_shard_without_a_runs_directory() -> None:
    done = shell(RUN_SH, "--smoke", "--yes", "--preset", "raw", "--shard", "1/2")
    assert done.returncode == 1 and "need --runs-dir" in done.stderr


def test_run_sh_does_not_start_to_join_shards_that_are_missing(tmp_path: Path) -> None:
    done = shell(
        RUN_SH, "--smoke", "--yes", "--preset", "raw", "--merge-shards", "2",
        "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
    )  # fmt: skip
    assert done.returncode == 1 and "are not finished" in done.stderr


def test_the_launcher_has_a_valid_bash_syntax() -> None:
    assert subprocess.run(["bash", "-n", str(LAUNCHER)], check=False).returncode == 0


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck is not installed")
def test_the_launcher_passes_shellcheck() -> None:
    done = subprocess.run(
        ["shellcheck", "-x", str(LAUNCHER)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout


def test_the_launcher_dry_run_prints_the_commands_and_starts_nothing(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    done = shell(
        LAUNCHER, "--dry-run", "--auto-merge", "--config", "c.toml", "--preset", "llm",
        "--runs-dir", str(runs), "--shards", "3", "--allow-dirty",
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    for index in (1, 2, 3):
        assert any(f"--supervise {index} " in line for line in lines)
        assert any(
            f"--preset llm --runs-dir {runs} --config c.toml --allow-dirty --yes "
            f"--stop-file {runs}/shard-logs/STOP --shard {index}/3" in line
            for line in lines
        )
    assert any("--merge " in line and "merge.log" in line for line in lines)
    assert not runs.exists()
    merge = shell(
        LAUNCHER, "--dry-run", "--merge", "--config", "c.toml", "--preset", "llm",
        "--runs-dir", str(runs), "--shards", "3",
    )  # fmt: skip
    assert "--merge-shards 3" in merge.stdout and not runs.exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--runs-dir", "r", "--shards", "3"], "--preset NAME is required"),
        (["--preset", "llm", "--shards", "3"], "--runs-dir DIR is required"),
        (["--preset", "llm", "--runs-dir", "r"], "--shards N is required"),
        (["--preset", "llm", "--runs-dir", "r", "--shards", "1"], "2 or more"),
        (["--preset", "llm", "--runs-dir", "r", "--shards", "x"], "2 or more"),
        (["--preset", "llm", "--runs-dir", "r", "--shards"], "needs a value"),
    ],
)
def test_the_launcher_refuses_missing_or_bad_arguments(arguments: list[str], message: str) -> None:
    done = shell(LAUNCHER, "--dry-run", *arguments)
    assert done.returncode == 2 and message in done.stderr


@pytest.mark.timeout(240)
def test_the_launcher_runs_shards_joins_them_and_exports_a_verified_result(
    tmp_path: Path,
) -> None:
    runs, results = tmp_path / "runs", tmp_path / "results"
    common = [
        "--smoke", "--preset", "raw", "--runs-dir", str(runs), "--results-dir", str(results),
        "--shards", "2", "--pause", "1", "--tries", "2",
    ]  # fmt: skip
    started = shell(LAUNCHER, *common)
    assert started.returncode == 0, started.stdout + started.stderr
    done = shell(LAUNCHER, "--merge", *common)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "verified: verify_results.py found no mismatch" in done.stdout
    logs = runs / "shard-logs"
    assert sorted(p.name for p in logs.glob("*.finished")) == [
        "shard-1.finished",
        "shard-2.finished",
    ]
    shard_dirs = sorted(p.name for p in runs.glob("*-shard*"))
    assert len(shard_dirs) == 2
    assert all(name.removesuffix("-dirty").endswith("-smoke") for name in shard_dirs)
    (merged,) = (
        p for p in runs.iterdir() if p.is_dir() and "shard" not in p.name and p.name != "shard-logs"
    )
    manifest = read(merged / "manifest.json")
    assert manifest["shards"] == 2 and manifest["shard_run_ids"] == shard_dirs
    (result,) = (p for p in results.iterdir() if p.is_dir())
    metrics = read(result / "metrics.json")
    assert metrics["run"]["runId"] == result.name
    assert (result / "manifest.json").is_file() and "shard" not in read(result / "manifest.json")


def test_the_launcher_needs_yes_before_it_starts_a_paid_run(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    done = shell(LAUNCHER, "--preset", "llm", "--runs-dir", str(runs), "--shards", "6")
    assert done.returncode == 2 and "--yes is required: this starts 6 paid runs" in done.stderr
    assert not runs.exists()


def test_the_launcher_refuses_to_start_while_a_supervisor_runs(tmp_path: Path) -> None:
    logs = tmp_path / "runs" / "shard-logs"
    logs.mkdir(parents=True)
    (logs / "shard-1.pid").write_text(f"{os.getpid()}\n")
    done = shell(
        LAUNCHER, "--smoke", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
        "--shards", "2",
    )  # fmt: skip
    assert done.returncode == 2 and "the supervisor of shard 1 is running" in done.stderr


def test_the_stop_file_blocks_a_start(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / "shard-logs").mkdir(parents=True)
    (runs / "shard-logs" / "STOP").write_text("")
    done = shell(
        LAUNCHER, "--smoke", "--preset", "raw", "--runs-dir", str(runs), "--shards", "2",
    )  # fmt: skip
    assert done.returncode == 2 and "STOP exists" in done.stderr


def test_the_merge_mode_reports_a_shard_that_did_not_finish(tmp_path: Path) -> None:
    logs = tmp_path / "runs" / "shard-logs"
    logs.mkdir(parents=True)
    (logs / "shard-1.finished").write_text("")
    (logs / "shard-2.failed").write_text("")
    done = shell(
        LAUNCHER, "--merge", "--smoke", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
        "--shards", "2", "--pause", "1",
    )  # fmt: skip
    assert done.returncode == 1 and "shard 2 did not finish" in done.stderr


def test_the_merge_mode_reports_a_shard_that_was_stopped(tmp_path: Path) -> None:
    logs = tmp_path / "runs" / "shard-logs"
    logs.mkdir(parents=True)
    (logs / "shard-1.finished").write_text("")
    (logs / "shard-2.stopped").write_text("")
    done = shell(
        LAUNCHER, "--merge", "--smoke", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
        "--shards", "2", "--pause", "1",
    )  # fmt: skip
    assert done.returncode == 1 and "shard 2 did not finish" in done.stderr


def test_the_merge_mode_reports_a_supervisor_that_is_gone(tmp_path: Path) -> None:
    logs = tmp_path / "runs" / "shard-logs"
    logs.mkdir(parents=True)
    (logs / "shard-1.finished").write_text("")
    done = shell(
        LAUNCHER, "--merge", "--smoke", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
        "--shards", "2", "--pause", "1",
    )  # fmt: skip
    assert done.returncode == 1 and "supervisor of shard 2 is not running" in done.stderr


def test_the_merge_mode_counts_a_supervisor_that_finishes_after_the_marker_check(
    tmp_path: Path,
) -> None:
    """The ``cat`` shim ends shard 2 when the launcher reads its pid file, then names a dead pid."""
    logs = tmp_path / "runs" / "shard-logs"
    logs.mkdir(parents=True)
    (logs / "shard-1.finished").write_text("")
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    real_cat = shutil.which("cat")
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "cat").write_text(
        f'#!/bin/sh\ncase "$1" in\n'
        f'  *shard-2.pid) : >"{logs}/shard-2.finished"; echo {gone.pid} ;;\n'
        f'  *) exec {real_cat} "$@" ;;\nesac\n'
    )
    (shim / "cat").chmod(0o755)
    env = {**os.environ, "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"}
    done = subprocess.run(
        ["bash", str(LAUNCHER), "--merge", "--smoke", "--preset", "raw", "--runs-dir",
         str(tmp_path / "runs"), "--shards", "2", "--pause", "1"],
        env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
        check=False,
    )  # fmt: skip
    assert (logs / "shard-2.finished").is_file(), "the shim must have run"
    assert "not running" not in done.stderr and "did not finish" not in done.stderr, done.stderr


# --- the merge checks the dataset and the embedder fingerprint ------------------------------


def real_dataset(tmp_path: Path, drop: int = 0) -> tuple[Path, str]:
    path = tmp_path / "lme.json"
    path.write_text(json.dumps(longmemeval_bench.smoke_entries()[drop:]), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def as_real_run(shards: list[Path], path: Path, sha: str) -> None:
    """Make the manifests say that the shards read a dataset file, as a real run does."""
    for shard in shards:
        manifest = read(shard / "manifest.json")
        manifest["settings"]["smoke"] = False
        manifest["dataset"] = {"name": path.name, "sha256": sha}
        write(shard / "manifest.json", manifest)


def test_the_merge_rebuilds_the_plan_from_the_dataset_file_of_a_real_run(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    path, sha = real_dataset(tmp_path)
    shards = copy_shards(runs["3"], tmp_path / "in")
    as_real_run(shards, path, sha)
    out = tmp_path / "merged"
    merge_shards.merge(shards, out, dataset=path, smoke=False)
    assert read(out / "manifest.json")["dataset"] == {"name": "lme.json", "sha256": sha}
    assert ids(out, "judge") == [item.id for item in plan().items]
    assert read(out / "summary.json")["smoke"] is False


def test_the_merge_refuses_a_dataset_file_with_another_hash(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    path, sha = real_dataset(tmp_path)
    shards = copy_shards(runs["3"], tmp_path / "in")
    as_real_run(shards, path, "0" * 64)
    refused_real(shards, tmp_path, path, r"was made with another dataset than --dataset")


def test_the_merge_refuses_shards_that_name_two_dataset_hashes(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    path, sha = real_dataset(tmp_path)
    shards = copy_shards(runs["3"], tmp_path / "in")
    as_real_run(shards, path, sha)
    manifest = read(shards[1] / "manifest.json")
    manifest["dataset"]["sha256"] = "f" * 64
    write(shards[1] / "manifest.json", manifest)
    refused_real(shards, tmp_path, path, r"differs from .* in 'dataset")


def test_the_merge_refuses_a_dataset_file_that_gives_other_questions(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    path, sha = real_dataset(tmp_path, drop=1)
    shards = copy_shards(runs["3"], tmp_path / "in")
    as_real_run(shards, path, sha)
    refused_real(shards, tmp_path, path, r"holds other questions than shard")


def refused_real(shards: list[Path], tmp_path: Path, dataset: Path, message: str) -> None:
    out = tmp_path / "merged"
    with pytest.raises(qa_bench.RunRefused, match=message):
        merge_shards.merge(shards, out, dataset=dataset, smoke=False)
    assert not out.exists()


def test_the_merge_refuses_shards_when_only_one_names_an_embedder_url(
    runs: dict[str, list[Path]], tmp_path: Path
) -> None:
    shards = copy_shards(runs["2"], tmp_path / "in")
    manifest = read(shards[1] / "manifest.json")
    manifest["memory"]["embedder_url_fingerprint"] = "a" * 16
    write(shards[1] / "manifest.json", manifest)
    refused(shards, tmp_path, r"differs from .* in 'memory")


# --- a finished run of this commit and preset is no join ------------------------------------


def test_run_sh_refuses_to_join_shards_into_a_run_that_no_merge_made(tmp_path: Path) -> None:
    where = ["--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results")]
    whole = shell(RUN_SH, "--smoke", "--yes", "--preset", "raw", *where)
    assert whole.returncode == 0, whole.stdout + whole.stderr
    done = shell(RUN_SH, "--smoke", "--yes", "--preset", "raw", "--merge-shards", "2", *where)
    assert done.returncode == 1
    assert "is not the join of 2 shards" in done.stderr and "--new" in done.stderr


# --- the stop command -----------------------------------------------------------------------


def test_the_stop_dry_run_writes_the_stop_file_before_it_stops_the_chains(tmp_path: Path) -> None:
    done = shell(
        LAUNCHER, "--stop", "--dry-run", "--preset", "llm", "--shards", "6",
        "--runs-dir", str(tmp_path / "runs"),
    )  # fmt: skip
    lines = done.stdout.splitlines()
    assert done.returncode == 0 and len(lines) == 2
    assert lines[0].startswith("write ") and lines[0].endswith("/shard-logs/STOP")
    assert lines[1].endswith(
        "--preset llm --runs-dir " + str(tmp_path / "runs") + " --stop-shards 6"
    )
    assert not (tmp_path / "runs").exists()


def test_the_stop_command_makes_the_stop_file_and_reports_that_no_chain_runs(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    done = shell(LAUNCHER, "--stop", "--preset", "raw", "--shards", "2", "--runs-dir", str(runs))
    assert done.returncode == 0, done.stderr
    assert (runs / "shard-logs" / "STOP").is_file()
    assert "no running chain found" in done.stdout
    assert "no shard restarts while" in done.stdout


def test_a_supervisor_does_not_start_a_shard_while_the_stop_file_exists(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "STOP").write_text("stop\n")
    done = shell(
        LAUNCHER, "--supervise", "1", "--smoke", "--preset", "raw",
        "--runs-dir", str(tmp_path / "runs"), "--shards", "2", "--logs-dir", str(logs),
    )  # fmt: skip
    assert done.returncode == 1 and "the STOP file exists, no more starts" in done.stdout
    assert (logs / "shard-1.stopped").is_file() and not (tmp_path / "runs").exists()


def supervise(tmp_path: Path, logs: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return shell(
        LAUNCHER, "--supervise", "1", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
        "--shards", "2", "--logs-dir", str(logs), "--data-dir", str(tmp_path / "data"),
        "--tries", "1", "--cost-ceiling-usd", "5", *extra,
    )  # fmt: skip


def test_a_supervisor_starts_a_paid_shard_while_the_watcher_heartbeat_is_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_LONGMEMEVAL_URL", "file:///nonexistent")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "watch.heartbeat").write_text("now\n")
    done = supervise(tmp_path, logs)
    assert "shard 1: start 1 of 1" in done.stdout
    assert not (logs / "STOP").exists() and not (logs / "shard-1.stopped").exists()


def test_a_supervisor_does_not_start_a_paid_shard_when_the_watcher_is_gone(
    tmp_path: Path,
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    done = supervise(tmp_path, logs)
    assert done.returncode == 1
    assert "the spend watcher is not running, no more starts" in done.stdout
    assert "start 1" not in done.stdout
    assert (logs / "STOP").is_file() and (logs / "shard-1.stopped").is_file()
    assert "spend watcher" in (logs / "STOP").read_text()
    assert not (tmp_path / "runs").exists()


def test_a_supervisor_does_not_restart_a_shard_when_the_heartbeat_is_stale(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    beat = logs / "watch.heartbeat"
    beat.write_text("old\n")
    old = time.time() - 3600
    os.utime(beat, (old, old))
    done = supervise(tmp_path, logs, "--watch-interval", "10")
    assert done.returncode == 1 and "the spend watcher is not running" in done.stdout
    assert (logs / "STOP").is_file() and "start 1" not in done.stdout


def test_a_smoke_shard_needs_no_watcher(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    done = supervise(tmp_path, logs, "--smoke")
    assert "the spend watcher is not running" not in done.stdout
    assert not (logs / "STOP").exists()


def stub_launcher(tmp_path: Path) -> Path:
    """A copy of the launcher next to a run.sh that spends nothing and a fetch script that fetches nothing."""
    here = tmp_path / "bin"
    (here / "scripts").mkdir(parents=True)
    launcher = here / "run_sharded.sh"
    launcher.write_text(LAUNCHER.read_text())
    (here / "scripts" / "fetch_dataset.sh").write_text("exit 0\n")
    (here / "run.sh").write_text(
        """
case " $* " in *" --watch-once "*) exit 0 ;; esac
case " $* " in
  *" --watch-spend "*)  # The loop also ends when pytest removes this script before STOP is seen.
    [ "${FAKE_WATCHER:-good}" = never ] && exit 0
    while [ -e "$0" ] && [ ! -e "$LOGS/STOP" ]; do date >"$LOGS/watch.heartbeat"; sleep 1; done
    ;;
esac
exit 0
"""
    )
    return launcher


def start_stub(tmp_path: Path, launcher: Path, watcher: str) -> subprocess.CompletedProcess[str]:
    logs = tmp_path / "logs"
    return subprocess.run(
        ["bash", str(launcher), "--preset", "llm", "--runs-dir", str(tmp_path / "runs"),
         "--shards", "2", "--logs-dir", str(logs), "--yes", "--cost-ceiling-usd", "5"],
        env={**os.environ, "FAKE_WATCHER": watcher, "LOGS": str(logs), "SHARD_WATCH_START_WAIT": "4"},
        capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False,
    )  # fmt: skip


def test_the_launcher_starts_the_watcher_first_and_waits_for_its_heartbeat(
    tmp_path: Path,
) -> None:
    launcher = stub_launcher(tmp_path)
    logs = tmp_path / "logs"
    try:
        done = start_stub(tmp_path, launcher, "good")
        assert done.returncode == 0, done.stderr
        assert "started 2 shards" in done.stdout
        assert (logs / "watch.heartbeat").is_file()
        for _ in range(60):
            if all((logs / f"shard-{i}.finished").is_file() for i in (1, 2)):
                break
            time.sleep(0.5)
        assert all((logs / f"shard-{i}.finished").is_file() for i in (1, 2))
    finally:
        (logs / "STOP").write_text("stop\n")


def exit_launcher(tmp_path: Path, codes: dict[int, int]) -> tuple[Path, Path]:
    """A copy of the launcher next to a run.sh that logs each call and exits with the code of its shard."""
    here = tmp_path / "bin"
    here.mkdir()
    launcher = here / "run_sharded.sh"
    launcher.write_text(LAUNCHER.read_text())
    starts = tmp_path / "starts.log"
    cases = "".join(f'  *" --shard {i}/2"*) exit {code} ;;\n' for i, code in codes.items())
    (here / "run.sh").write_text(f'echo "$*" >>"{starts}"\ncase " $* " in\n{cases}esac\nexit 0\n')
    return launcher, starts


def supervise_stub(tmp_path: Path, launcher: Path, index: int, tries: int = 3) -> Any:
    return shell(
        launcher, "--supervise", str(index), "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
        "--shards", "2", "--logs-dir", str(tmp_path / "logs"), "--tries", str(tries), "--pause", "0",
    )  # fmt: skip


def shard_starts(starts: Path, index: int) -> int:
    lines = starts.read_text().splitlines() if starts.exists() else []
    return sum(f"--shard {index}/2" in line for line in lines)


def test_a_shard_that_the_reuse_guard_refused_starts_once_and_ends_the_supervisor_with_20(
    tmp_path: Path,
) -> None:
    launcher, starts = exit_launcher(tmp_path, {1: 20})
    done = supervise_stub(tmp_path, launcher, 1)
    logs = tmp_path / "logs"
    assert done.returncode == 20, done.stderr
    assert shard_starts(starts, 1) == 1
    assert "shard 1: refused by the reuse guard: no retry" in done.stdout
    assert "failed after" not in done.stdout and "start 2" not in done.stdout
    assert (logs / "shard-1.refused").is_file()
    assert not (logs / "shard-1.failed").exists() and not (logs / "shard-1.finished").exists()
    assert not (logs / "shard-1.stopped").exists()


@pytest.mark.parametrize("code", [1, 2, 3, 19, 21, 130])
def test_a_shard_that_fails_with_any_other_status_still_gets_every_try(
    tmp_path: Path, code: int
) -> None:
    launcher, starts = exit_launcher(tmp_path, {1: code})
    done = supervise_stub(tmp_path, launcher, 1)
    logs = tmp_path / "logs"
    assert done.returncode == 1, done.stderr
    assert shard_starts(starts, 1) == 3
    assert "shard 1: failed after 3 starts" in done.stdout and "refused" not in done.stdout
    assert (logs / "shard-1.failed").is_file() and not (logs / "shard-1.refused").exists()


def merge_stub(tmp_path: Path, launcher: Path) -> Any:
    return shell(
        launcher, "--merge", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
        "--shards", "2", "--logs-dir", str(tmp_path / "logs"), "--pause", "1",
    )  # fmt: skip


def test_the_merge_form_exits_with_20_when_one_shard_was_refused_and_the_other_finished(
    tmp_path: Path,
) -> None:
    launcher, starts = exit_launcher(tmp_path, {1: 20, 2: 0})
    assert supervise_stub(tmp_path, launcher, 1).returncode == 20
    assert supervise_stub(tmp_path, launcher, 2).returncode == 0
    done = merge_stub(tmp_path, launcher)
    assert done.returncode == 20, done.stderr
    assert "shard 1 was refused by the reuse guard" in done.stderr
    assert "shard 2" not in done.stderr and "did not finish" not in done.stderr
    assert "--merge-shards" not in starts.read_text()


def test_the_merge_form_keeps_status_1_when_a_shard_failed_and_another_was_refused(
    tmp_path: Path,
) -> None:
    launcher, _ = exit_launcher(tmp_path, {1: 20, 2: 1})
    assert supervise_stub(tmp_path, launcher, 1).returncode == 20
    assert supervise_stub(tmp_path, launcher, 2, tries=1).returncode == 1
    done = merge_stub(tmp_path, launcher)
    assert done.returncode == 1 and "shard 2 did not finish" in done.stderr


def test_the_merge_form_waits_for_a_running_shard_before_it_reports_the_refusal(
    tmp_path: Path,
) -> None:
    launcher, _ = exit_launcher(tmp_path, {1: 20})
    assert supervise_stub(tmp_path, launcher, 1).returncode == 20
    logs = tmp_path / "logs"
    (logs / "shard-2.pid").write_text(f"{os.getpid()}\n")
    waiting = subprocess.Popen(
        ["bash", str(launcher), "--merge", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
         "--shards", "2", "--logs-dir", str(logs), "--pause", "1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            waiting.communicate(timeout=3)
        (logs / "shard-2.finished").write_text("")
        _, error = waiting.communicate(timeout=30)
    finally:
        waiting.kill()
        waiting.wait()
    assert waiting.returncode == 20 and "shard 1 was refused by the reuse guard" in error


def test_a_new_start_removes_the_refused_marker_of_an_earlier_start(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "shard-1.refused").write_text("")
    done = start_smoke_stub(tmp_path, dict(os.environ))
    try:
        assert done.returncode == 0, done.stderr
        for _ in range(120):
            if (logs / "shard-1.finished").is_file():
                break
            time.sleep(0.25)
        assert (logs / "shard-1.finished").is_file()
        assert not (logs / "shard-1.refused").exists()
    finally:
        (logs / "STOP").write_text("stop\n")


def late_supervisors(tmp_path: Path, behaviour: str, only: str = "") -> dict[str, str]:
    """An environment whose ``bash`` delays or drops a supervisor start, like a loaded host.

    ``only`` is the shard index and a space, for example ``"1 "``. It limits the shim to that shard.
    """
    real_bash = shutil.which("bash")
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "bash").write_text(
        f'#!/bin/sh\ncase " $* " in *" --supervise {only}"*) {behaviour} ;; esac\nexec {real_bash} "$@"\n'
    )
    (shim / "bash").chmod(0o755)
    return {**os.environ, "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"}


def start_smoke_stub(
    tmp_path: Path, env: dict[str, str], **extra_env: str
) -> subprocess.CompletedProcess[str]:
    launcher = stub_launcher(tmp_path)
    return subprocess.run(
        [shutil.which("bash") or "bash", str(launcher), "--smoke", "--preset", "raw",
         "--runs-dir", str(tmp_path / "runs"), "--shards", "2", "--logs-dir", str(tmp_path / "logs")],
        env={**env, **extra_env}, capture_output=True, text=True, timeout=120,
        stdin=subprocess.DEVNULL, check=False,
    )  # fmt: skip


def test_the_launcher_returns_only_after_every_supervisor_wrote_its_pid_file(
    tmp_path: Path,
) -> None:
    done = start_smoke_stub(tmp_path, late_supervisors(tmp_path, "sleep 2"))
    assert done.returncode == 0, done.stderr
    assert "started 2 shards" in done.stdout
    for index in (1, 2):
        assert (tmp_path / "logs" / f"shard-{index}.pid").stat().st_size > 0


def test_the_launcher_does_not_take_a_pid_file_of_an_earlier_start_for_a_new_supervisor(
    tmp_path: Path,
) -> None:
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "shard-1.pid").write_text(f"{gone.pid}\n")
    done = start_smoke_stub(tmp_path, late_supervisors(tmp_path, "sleep 2", only="1 "))
    assert done.returncode == 0, done.stderr
    assert (logs / "shard-1.pid").read_text().strip() not in {"", str(gone.pid)}


def test_the_launcher_stops_the_start_when_a_supervisor_never_writes_a_pid_file(
    tmp_path: Path,
) -> None:
    done = start_smoke_stub(
        tmp_path, late_supervisors(tmp_path, "exit 0"), SHARD_SUPERVISOR_START_WAIT="2"
    )
    logs = tmp_path / "logs"
    assert done.returncode == 2 and "started" not in done.stdout
    assert f"the supervisor of shard 1 did not start: see {logs}/shard-1.log" in done.stderr
    assert "the supervisor of shard 1 did not start" in (logs / "STOP").read_text()


def test_the_launcher_starts_no_shard_when_the_watcher_writes_no_heartbeat(tmp_path: Path) -> None:
    launcher = stub_launcher(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "watch.heartbeat").write_text("old run\n")
    done = start_stub(tmp_path, launcher, "never")
    assert done.returncode == 2 and "the spend watcher did not start" in done.stderr
    assert (logs / "STOP").is_file() and not (logs / "watch.heartbeat").exists()
    assert not list(logs.glob("shard-*.pid")) and "started" not in done.stdout


def test_the_watcher_writes_a_heartbeat_each_time_it_looks(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    beat = tmp_path / "watch.heartbeat"
    seen: list[bool] = []

    def sleep(seconds: float) -> None:
        seen.append(beat.is_file())
        assert len(seen) <= 3, "the watcher kept waiting"
        if len(seen) == 2:
            stop.write_text("stop\n")

    code, _ = watch(two_shards(tmp_path), 99.0, stop, interval=60.0, sleep=sleep)
    assert code == 0 and seen and all(seen)


def test_the_once_mode_of_the_watcher_leaves_no_heartbeat(tmp_path: Path) -> None:
    watch(two_shards(tmp_path), 99.0, tmp_path / "STOP", once=True)
    assert not (tmp_path / "watch.heartbeat").exists()


def two_launches(root: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Shard directories of two launches in one runs directory, each with a live-looking chain."""
    names = [
        "20261128-abc1234-llm-shard1of2",
        "20261128-abc1234-llm-shard2of2",
        "20261128-def5678-llm-shard1of2",
        "20261128-abc1234-llm-shard1of3-dirty",
        "20261128-abc1234-raw-shard1of2",
        "20261128-fff9999-llm",
    ]
    for name in names:
        (root / name).mkdir()
    monkeypatch.setattr(run, "lock_holder", lambda directory: 4242)
    monkeypatch.setattr(run, "belongs_to_run", lambda holder, directory: False)
    return names


def test_a_launch_names_only_its_own_shard_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = two_launches(tmp_path, monkeypatch)
    assert [d.name for d in run.launch_dirs(tmp_path, "abc1234", "llm", 2)] == names[:2]
    assert [d.name for d in run.launch_dirs(tmp_path, "def5678", "llm", 2)] == [names[2]]
    assert [d.name for d in run.launch_dirs(tmp_path, "abc1234", "llm", 3)] == [names[3]]
    assert run.launch_dirs(tmp_path / "missing", "abc1234", "llm", 2) == []


def test_stop_chain_touches_only_the_directories_that_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = two_launches(tmp_path, monkeypatch)
    said = Said()
    run.stop_chain(tmp_path, None, said, only=run.launch_dirs(tmp_path, "abc1234", "llm", 2))
    text = "\n".join(said.lines)
    assert names[0] in text and names[1] in text
    assert not any(other in text for other in names[2:])
    said.lines.clear()
    run.stop_chain(tmp_path, None, said)
    assert all(name in "\n".join(said.lines) for name in names)


def test_run_sh_stop_shards_needs_a_shard_count_and_names_no_other_launch(tmp_path: Path) -> None:
    for name in ("20261128-def5678-raw-shard1of2", "20261128-def5678-raw-shard2of2"):
        (tmp_path / name).mkdir()
    done = shell(RUN_SH, "--preset", "raw", "--runs-dir", str(tmp_path), "--stop-shards", "2")
    assert done.returncode == 1 and "no running chain found" in done.stdout
    assert (
        shell(
            RUN_SH, "--preset", "raw", "--runs-dir", str(tmp_path), "--stop-shards", "x"
        ).returncode
        == 2
    )


# --- the spend of running shards ------------------------------------------------------------

PRICES = {"reader": (1.0, 2.0), "judge": (0.5, 1.0)}


def lines_of(*rows: dict[str, Any]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def spending_shard(directory: Path, scale: int = 1) -> Path:
    """A run directory in the middle of a run: finished rows and a half-written last line."""
    directory.mkdir(parents=True)
    million = 1_000_000 * scale
    answer = {"prompt_tokens": million, "completion_tokens": million // 2}
    (directory / "read.jsonl").write_text(
        lines_of({"id": "a", **answer}) + '{"id": "b", "prompt_tokens": 99999999999'
    )
    (directory / "judge.jsonl").write_text(
        lines_of({"id": "a", "prompt_tokens": 2 * million, "completion_tokens": 0})
    )
    (directory / "summarizer_calls.jsonl").write_text(
        lines_of(
            *(
                {"id": f"x:{n}", "prompt_tokens": million, "completion_tokens": million}
                for n in (0, 1)
            )
        )
    )
    (directory / "errors.jsonl").write_text(
        lines_of({"id": "read:a:1", "stage": "read", "item": "a", "tokens": million})
    )
    return directory


def test_a_half_written_last_line_is_not_read(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(lines_of({"id": 1}, {"id": 2}) + '{"id": 3, "pro')
    assert [row["id"] for row in spend.read_rows(path)] == [1, 2]
    path.write_text(lines_of({"id": 1}) + "not json\n" + lines_of({"id": 2}))
    assert [row["id"] for row in spend.read_rows(path)] == [1, 2]
    assert spend.read_rows(tmp_path / "missing.jsonl") == []


def test_the_spend_of_a_run_prices_the_reader_the_judge_the_summarizer_and_the_errors(
    tmp_path: Path,
) -> None:
    # reader 1 + 0.5 x 2 = 2.0, judge 2 x 0.5 = 1.0, summarizer 2 x (1 + 2) = 6.0 at the reader
    # price, error 1 million tokens at the higher reader price 2.0 = 2.0
    assert spend.spend_usd(spending_shard(tmp_path / "s"), PRICES) == pytest.approx(11.0)
    priced = {**PRICES, "summarizer": (3.0, 3.0)}
    assert spend.spend_usd(tmp_path / "s", priced) == pytest.approx(2.0 + 1.0 + 12.0 + 2.0)


def test_the_spend_leaves_out_the_calls_of_the_cases_a_run_loaded(tmp_path: Path) -> None:
    shard = spending_shard(tmp_path / "s")
    million = 10**6
    (shard / "summarizer_calls.jsonl").write_text(
        lines_of(
            *(
                {"id": f"{case}:0", "case": case, "prompt_tokens": million, "completion_tokens": million}
                for case in ("old", "new")
            )
        )
    )
    assert spend.spend_usd(shard, PRICES) == pytest.approx(11.0)
    (shard / "manifest.json").write_text(json.dumps({"reuse": {"reused": [{"case": "old"}]}}))
    # the summarizer rows fall from 2 x 3.0 to 3.0
    assert spend.spend_usd(shard, PRICES) == pytest.approx(8.0)


def test_the_spend_agrees_with_the_cost_section_of_the_metrics(tmp_path: Path) -> None:
    metrics_build = support.load_script("metrics_build")
    calls = [{"prompt_tokens": 10**6, "completion_tokens": 10**6}] * 2
    section = metrics_build.cost_section(
        {"usage": {
            "reader": {"prompt_tokens": 10**6, "completion_tokens": 5 * 10**5},
            "judge": {"prompt_tokens": 2 * 10**6, "completion_tokens": 0},
        }},
        calls, PRICES, write_path_problem=None,
    )  # fmt: skip
    shard = spending_shard(tmp_path / "s")
    (shard / "errors.jsonl").write_text("")
    assert spend.spend_usd(shard, PRICES) == pytest.approx(section["totalUsd"]["value"])


def test_the_spend_needs_a_reader_and_a_judge_price(tmp_path: Path) -> None:
    assert spend.missing_prices({"reader": (1.0, 2.0)}) == ["judge"]
    assert spend.missing_prices({}) == ["reader", "judge"]
    with pytest.raises(ValueError, match="no price for judge"):
        spend.spend_usd(spending_shard(tmp_path / "s"), {"reader": (1.0, 2.0)})


class Said:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, text: str = "") -> None:
        self.lines.append(text)


def bounded(limit: int = 3) -> Callable[[float], None]:
    """A sleep that fails the test when a loop that should end keeps waiting."""
    calls: list[float] = []

    def sleep(seconds: float) -> None:
        calls.append(seconds)
        assert len(calls) <= limit, "the watcher kept waiting: it did not stop or finish"

    return sleep


def watch(
    dirs: list[Path],
    ceiling: float,
    stop: Path,
    *,
    once: bool = False,
    interval: float = 0.0,
    sleep: Callable[[float], None] | None = None,
    **options: Any,
) -> tuple[int, Said]:
    said = Said()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run.time, "sleep", sleep or bounded())
        code = run.watch_spend(
            lambda: dirs, PRICES, ceiling, stop, stop.parent, said,
            interval=interval, once=once, **options,
        )  # fmt: skip
    return code, said


def recorder(seen: list[dict[str, Any]], stop: Path) -> Callable[..., int]:
    def stop_chain(runs_dir: Path, run_id: str | None, console: Any, *, only: Any = None) -> int:
        seen.append({"stop_file": stop.exists(), "only": only})
        return 0

    return stop_chain


def two_shards(tmp_path: Path, launch: str = "abc1234") -> list[Path]:
    return [spending_shard(tmp_path / f"20261128-{launch}-llm-shard{i}of2") for i in (1, 2)]


def test_the_watcher_writes_the_stop_file_first_and_stops_its_own_shards_when_the_spend_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = two_shards(tmp_path)
    other = two_shards(tmp_path, "def5678")
    stop = tmp_path / "logs" / "STOP"
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(run, "stop_chain", recorder(seen, stop))
    code, said = watch(dirs, 21.5, stop)
    assert code == 3
    assert seen == [{"stop_file": True, "only": dirs}] and not set(other) & set(seen[0]["only"])
    assert "spend 22.0000 USD of 21.5 USD in 2 shards" in said.lines[0]
    assert any("the spend passed the ceiling" in line for line in said.lines)
    assert "21.5" in stop.read_text()


@pytest.mark.parametrize(("ceiling", "stops"), [(21.99, True), (22.0, False), (22.01, False)])
def test_the_watcher_stops_only_when_the_spend_is_above_the_ceiling(
    ceiling: float, stops: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = two_shards(tmp_path)
    for path in dirs:
        (path / "DONE").write_text("done\n")
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(run, "stop_chain", recorder(seen, tmp_path / "STOP"))
    code, _ = watch(dirs, ceiling, tmp_path / "STOP")
    assert (code, bool(seen)) == ((3, True) if stops else (0, False))


def test_the_watcher_logs_a_small_ceiling_with_its_digits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "stop_chain", recorder([], tmp_path / "STOP"))
    code, said = watch(two_shards(tmp_path), 0.0000001, tmp_path / "STOP")
    assert code == 3 and "of 0.0000001 USD" in said.lines[0]
    assert "0.0000001" in (tmp_path / "STOP").read_text()
    assert run.usd_text(150.0) == "150" and run.usd_text(21.5) == "21.5"


def test_the_watcher_repeats_the_stop_until_no_supervisor_of_the_launch_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = two_shards(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    for index in (1, 2):
        (logs / f"shard-{index}.pid").write_text(f"{os.getpid()}\n")
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(run, "stop_chain", recorder(seen, logs / "STOP"))
    sleeps: list[float] = []

    def settle(seconds: float) -> None:
        sleeps.append(seconds)
        assert len(sleeps) <= 5, "the watcher kept waiting: it did not stop"
        if len(sleeps) == 2:
            (logs / "shard-1.pid").unlink()
            (logs / "shard-2.pid").write_text("999999999\n")

    code, _ = watch(dirs, 1.0, logs / "STOP", sleep=settle, settle_wait=2.0)
    assert code == 3 and sleeps == [2.0, 2.0] and len(seen) == 3
    assert all(call["only"] == dirs for call in seen)


def test_the_watcher_gives_up_the_repeats_after_a_bounded_number_of_tries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "shard-1.pid").write_text(f"{os.getpid()}\n")
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(run, "stop_chain", recorder(seen, logs / "STOP"))
    code, _ = watch(two_shards(tmp_path), 1.0, logs / "STOP", sleep=bounded(4), settle_tries=4)
    assert code == 3 and len(seen) == 5


def test_the_watcher_leaves_shards_alone_below_the_ceiling_and_ends_when_they_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = two_shards(tmp_path)
    stop = tmp_path / "logs" / "STOP"
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(run, "stop_chain", recorder(seen, stop))
    sleeps: list[float] = []

    def finish(seconds: float) -> None:
        sleeps.append(seconds)
        assert len(sleeps) <= 3, "the watcher kept waiting: it did not finish"
        for path in dirs:
            (path / "DONE").write_text("done\n")

    code, said = watch(dirs, 23.0, stop, interval=60.0, sleep=finish)
    assert code == 0 and sleeps == [60.0] and not seen and not stop.exists()
    assert len(said.lines) == 3 and "every shard is finished" in said.lines[-1]


def test_the_launch_time_look_changes_nothing_and_reports_a_spend_above_the_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = two_shards(tmp_path)
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(run, "stop_chain", recorder(seen, tmp_path / "STOP"))
    code, said = watch(dirs, 5.0, tmp_path / "STOP", once=True)
    assert code == 4 and not seen and not (tmp_path / "STOP").exists()
    assert "above the ceiling" in said.lines[-1]
    assert watch(dirs, 99.0, tmp_path / "STOP", once=True)[0] == 0


def test_the_watcher_ends_when_the_stop_file_exists(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    stop.write_text("stop\n")
    code, said = watch(two_shards(tmp_path), 99.0, stop)
    assert code == 0 and "the STOP file exists" in said.lines[-1]


def test_the_watcher_ignores_shards_that_have_no_directory_yet(tmp_path: Path) -> None:
    code, said = watch(
        [tmp_path / "20261128-abc1234-llm-shard1of2"], 5.0, tmp_path / "STOP", once=True
    )
    assert code == 0 and "0.0000 USD of 5 USD in 0 shards" in said.lines[0]


def test_the_watcher_refuses_to_start_without_prices_above_zero(tmp_path: Path) -> None:
    for prices in ({}, {"reader": (0.0, 0.0), "judge": (0.5, 1.0)}):
        with pytest.raises(run.RunFailed, match="needs a price above zero for"):
            run.watch_spend(
                list, prices, 5.0, tmp_path / "STOP", tmp_path, Said(), interval=0, once=True
            )


def test_a_price_of_zero_in_both_directions_counts_as_no_price() -> None:
    assert spend.missing_prices({"reader": (0.0, 0.0), "judge": (0.0, 1.0)}) == ["reader"]
    assert spend.missing_prices({"reader": (1.0, 0.0), "judge": (0.0, 0.5)}) == []


# --- a chain does not start while the STOP file exists --------------------------------------


def test_a_chain_does_not_start_while_the_stop_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = tmp_path / "STOP"
    stop.write_text("stop\n")
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: pytest.fail("the chain was started"))
    preset = run.load_preset("raw", profile=LME)
    with pytest.raises(run.RunFailed, match="the STOP file exists"):
        run.start_chain(
            tmp_path / "run", preset, None, None, Said(), smoke=True, max_tokens=None,
            profile=LME, shard=(1, 2), stop_file=stop,
        )  # fmt: skip


def test_a_stop_file_that_appears_between_the_check_and_the_start_still_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file appears after the first check, in the window before the chain starts."""
    stop = tmp_path / "logs" / "STOP"
    stop.parent.mkdir()
    real_run = run.subprocess.run

    def refuse_chain(command: list[str], **options: Any) -> Any:
        assert "run_qa.sh" not in str(command), "the chain was started"
        return real_run(command, **options)

    def appears(directory: Path) -> None:
        stop.write_text("the spend passed 1 USD\n")

    monkeypatch.setattr(run, "lock_holder", appears)
    monkeypatch.setattr(run.subprocess, "run", refuse_chain)
    args = run.build_parser("longmemeval").parse_args(
        [
            "--smoke", "--yes", "--preset", "raw", "--shard", "1/2", "--stop-file", str(stop),
            "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
        ]
    )  # fmt: skip
    args.benchmark = "longmemeval"
    with pytest.raises(run.RunFailed, match="the STOP file exists"):
        run.run(args)
    (shard_dir,) = (tmp_path / "runs").iterdir()
    assert not (shard_dir / "DONE").exists() and not (shard_dir / "manifest.json").exists()


def test_run_sh_does_not_start_a_shard_while_the_stop_file_exists(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    stop.write_text("stop\n")
    done = shell(
        RUN_SH, "--smoke", "--yes", "--preset", "raw", "--shard", "1/2", "--stop-file", str(stop),
        "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
    )  # fmt: skip
    assert done.returncode == 1 and "the STOP file exists" in done.stderr
    assert not list((tmp_path / "runs").glob("*/DONE"))


def test_run_sh_watch_spend_needs_a_shard_count_and_a_stop_file(tmp_path: Path) -> None:
    done = shell(
        RUN_SH, "--smoke", "--preset", "raw", "--watch-spend", "5", "--watch-once",
        "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
    )  # fmt: skip
    assert done.returncode == 1 and "needs --shard-count and --stop-file" in done.stderr


# --- the launcher states and bounds the spend -----------------------------------------------


def test_the_launcher_refuses_a_paid_start_without_a_cost_ceiling(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    done = shell(LAUNCHER, "--yes", "--preset", "llm", "--runs-dir", str(runs), "--shards", "6")
    assert done.returncode == 2 and "--cost-ceiling-usd X is required" in done.stderr
    assert not runs.exists()


@pytest.mark.parametrize("value", ["abc", "1.2.3", ".", "-5", "1e3"])
def test_the_launcher_refuses_a_cost_ceiling_that_is_no_number(tmp_path: Path, value: str) -> None:
    done = shell(
        LAUNCHER, "--dry-run", "--preset", "llm", "--runs-dir", str(tmp_path), "--shards", "3",
        "--cost-ceiling-usd", value,
    )  # fmt: skip
    assert done.returncode == 2 and "number of USD" in done.stderr


def test_the_launcher_states_the_total_ceiling_and_that_the_ingest_is_not_counted(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    done = shell(
        LAUNCHER, "--dry-run", "--preset", "llm", "--runs-dir", str(runs), "--shards", "3",
        "--max-total-tokens", "1000", "--cost-ceiling-usd", "50", "--config", "c.toml",
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "3 x 1000 = 3000 tokens at most for the reader and the judge" in done.stdout
    assert "does not count the summarizer calls of the ingest" in done.stdout
    assert "spend limit on the key" in done.stdout
    assert f"--watch-spend 50 --shard-count 3 --stop-file {runs}/shard-logs/STOP" in done.stdout
    assert f"{runs}/shard-logs/watch.log" in done.stdout
    bare = shell(LAUNCHER, "--dry-run", "--preset", "llm", "--runs-dir", str(runs), "--shards", "3")
    assert "no --max-total-tokens: the reader and judge tokens have no ceiling" in bare.stdout
    assert "--watch-spend" not in bare.stdout and "watch.log" not in bare.stdout


def test_the_launcher_does_not_start_when_the_watcher_cannot_price_the_spend(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    done = shell(
        LAUNCHER, "--smoke", "--preset", "raw", "--runs-dir", str(runs),
        "--results-dir", str(tmp_path / "results"), "--shards", "2", "--cost-ceiling-usd", "5",
    )  # fmt: skip
    assert done.returncode == 2 and "spend watcher cannot start" in done.stderr
    assert not list((runs / "shard-logs").glob("*.pid"))


PRICED_CONFIG = """
[reader]
protocol = "anthropic"
base_url = "https://api.example.invalid/v1"
key_file = "reader.key"
model = "reader-model"
auth_style = "x-api-key"
max_tokens = 4096
price_in = 1.0
price_out = 2.0

[judge]
model = "judge-model"
max_tokens = 4096
price_in = 0.5
price_out = 1.0
"""


def test_the_launcher_does_not_start_when_the_shards_that_exist_already_cost_too_much(
    tmp_path: Path,
) -> None:
    import datetime

    commit, dirty = run.git_info()
    runs = tmp_path / "runs"
    for index in (1, 2):
        name = run.make_run_id(
            datetime.datetime.now(datetime.UTC).date(), commit, "raw", smoke=True, dirty=dirty,
            shard=(index, 2),
        )  # fmt: skip
        spending_shard(runs / name)
    other = spending_shard(runs / "20261128-def5678-raw-shard1of2")
    config = tmp_path / "llms.toml"
    config.write_text(PRICED_CONFIG)
    before = digest(other)
    common = [
        "--smoke", "--preset", "raw", "--runs-dir", str(runs), "--shards", "2",
        "--config", str(config), "--results-dir", str(tmp_path / "results"),
    ]  # fmt: skip
    done = shell(LAUNCHER, *common, "--cost-ceiling-usd", "5")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "already cost more than --cost-ceiling-usd 5" in done.stderr
    assert not (runs / "shard-logs" / "STOP").exists()
    assert not list((runs / "shard-logs").glob("*.pid")) and digest(other) == before


def test_the_launcher_refuses_new(tmp_path: Path) -> None:
    done = shell(
        LAUNCHER, "--dry-run", "--new", "--preset", "llm", "--runs-dir", str(tmp_path),
        "--shards", "2",
    )  # fmt: skip
    assert done.returncode == 2 and "--new is not supported" in done.stderr


# --- the start form checks every shard before it starts anything ----------------------------


def check_launcher(tmp_path: Path, codes: dict[int, int]) -> tuple[Path, Path]:
    """A copy of the launcher next to a run.sh that logs each call and answers each reuse check.

    A shard that is in ``codes`` exits with its code for ``--reuse-check`` and prints a refusal
    when the code is 20. Every other call exits with 0.
    """
    here = tmp_path / "bin"
    (here / "scripts").mkdir(parents=True)
    launcher = here / "run_sharded.sh"
    launcher.write_text(LAUNCHER.read_text())
    (here / "scripts" / "fetch_dataset.sh").write_text("exit 0\n")
    calls = tmp_path / "calls.log"
    arms = "".join(
        f'    *" --shard {i}/3 "*) echo "REFUSED: fake store of shard {i}" >&2; exit {code} ;;\n'
        for i, code in codes.items()
    )
    (here / "run.sh").write_text(
        f'echo "$*" >>"{calls}"\n'
        f'case " $* " in *" --reuse-check "*)\n  case " $* " in\n{arms}  esac ;;\nesac\nexit 0\n'
    )
    return launcher, calls


def start_checked(tmp_path: Path, launcher: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(launcher), "--smoke", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
         "--shards", "3", "--logs-dir", str(tmp_path / "logs")],
        capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False,
    )  # fmt: skip


def call_lines(calls: Path) -> list[str]:
    return calls.read_text().splitlines() if calls.exists() else []


def nothing_started(tmp_path: Path, calls: Path) -> bool:
    logs = tmp_path / "logs"
    only_checks = all("--reuse-check" in line for line in call_lines(calls))
    return only_checks and not list(logs.glob("*")) and not (tmp_path / "runs").exists()


def test_the_start_form_stops_with_20_and_starts_nothing_when_every_shard_would_be_refused(
    tmp_path: Path,
) -> None:
    launcher, calls = check_launcher(tmp_path, {1: 20, 2: 20, 3: 20})
    done = start_checked(tmp_path, launcher)
    assert done.returncode == 20, done.stderr
    assert done.stderr.count("REFUSED: fake store of shard 1") == 1
    assert "fake store of shard 2" not in done.stderr and "fake store of shard 3" not in done.stderr
    assert "3 of 3 shards would be refused by the reuse guard: nothing was started" in done.stderr
    assert "--reuse never or --reuse partial, or change the request" in done.stderr
    assert "started" not in done.stdout.replace("nothing was started", "")
    assert len(call_lines(calls)) == 3 and nothing_started(tmp_path, calls)


def test_one_refused_shard_of_three_stops_the_whole_start(tmp_path: Path) -> None:
    launcher, calls = check_launcher(tmp_path, {2: 20})
    done = start_checked(tmp_path, launcher)
    assert done.returncode == 20, done.stderr
    assert done.stderr.count("REFUSED: fake store of shard 2") == 1
    assert "1 of 3 shards would be refused by the reuse guard: nothing was started" in done.stderr
    assert len(call_lines(calls)) == 3 and nothing_started(tmp_path, calls)


def test_the_start_form_checks_the_shards_in_order_then_detaches_when_every_check_passes(
    tmp_path: Path,
) -> None:
    launcher, calls = check_launcher(tmp_path, {})
    done = start_checked(tmp_path, launcher)
    logs = tmp_path / "logs"
    try:
        assert done.returncode == 0, done.stderr
        assert "started 3 shards" in done.stdout
        checks = [line for line in call_lines(calls) if "--reuse-check" in line]
        assert [line.split("--shard ")[1].split()[0] for line in checks] == ["1/3", "2/3", "3/3"]
        assert call_lines(calls)[:3] == checks
        for _ in range(120):
            if all((logs / f"shard-{i}.finished").is_file() for i in (1, 2, 3)):
                break
            time.sleep(0.25)
        assert all((logs / f"shard-{i}.finished").is_file() for i in (1, 2, 3))
        assert sum("--reuse-check" not in line for line in call_lines(calls)) == 3
    finally:
        (logs / "STOP").write_text("stop\n")


def test_a_reuse_check_that_fails_in_another_way_ends_the_start_with_1(tmp_path: Path) -> None:
    launcher, calls = check_launcher(tmp_path, {2: 3})
    done = start_checked(tmp_path, launcher)
    assert done.returncode == 1, done.stderr
    assert "the reuse check of shard 2 failed with status 3: nothing was started" in done.stderr
    assert nothing_started(tmp_path, calls)


def test_the_dry_run_names_the_reuse_check_of_every_shard_and_runs_none(tmp_path: Path) -> None:
    launcher, calls = check_launcher(tmp_path, {1: 20})
    done = shell(
        launcher, "--dry-run", "--smoke", "--preset", "raw", "--runs-dir", str(tmp_path / "runs"),
        "--shards", "3",
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    for index in (1, 2, 3):
        assert f"--shard {index}/3 --reuse-check" in done.stdout
    assert not calls.exists()


MARKER_TEXT = "".join(f"marker line {i}\n" for i in range(1, 10))


def marker_launcher(tmp_path: Path, codes: dict[int, int], *, marker_for: set[int]) -> Path:
    """A copy of the launcher next to a run.sh that, for the shards in ``marker_for``, leaves a
    REUSE_REFUSED file in the run directory of its shard, as the runner does."""
    here = tmp_path / "bin"
    here.mkdir()
    launcher = here / "run_sharded.sh"
    launcher.write_text(LAUNCHER.read_text())
    runs = tmp_path / "runs"
    arms = "".join(
        f'  *" --shard {i}/2"*)\n'
        + (
            f'    mkdir -p "{runs}/20261128-abc1234-raw-shard{i}of2"\n'
            f"    printf '%s' '{MARKER_TEXT}' >\"{runs}/20261128-abc1234-raw-shard{i}of2/REUSE_REFUSED\"\n"
            if i in marker_for
            else ""
        )
        + f"    exit {code} ;;\n"
        for i, code in codes.items()
    )
    (here / "run.sh").write_text(f'case " $* " in\n{arms}esac\nexit 0\n')
    return launcher


def test_the_supervisor_prints_the_first_lines_of_the_refusal_of_its_shard(
    tmp_path: Path,
) -> None:
    launcher = marker_launcher(tmp_path, {1: 20}, marker_for={1})
    done = supervise_stub(tmp_path, launcher, 1)
    assert done.returncode == 20, done.stderr
    lines = done.stdout.splitlines()
    assert "refused by the reuse guard: no retry" in lines[-7]
    assert lines[-6:] == [f"marker line {i}" for i in range(1, 7)]
    assert done.stdout.count("marker line 1") == 1 and "marker line 7" not in done.stdout


def test_the_supervisor_prints_no_refusal_file_that_an_earlier_start_left(tmp_path: Path) -> None:
    launcher = marker_launcher(tmp_path, {1: 20}, marker_for=set())
    old = tmp_path / "runs" / "20261128-abc1234-raw-shard1of2"
    old.mkdir(parents=True)
    (old / "REUSE_REFUSED").write_text(MARKER_TEXT)
    past = time.time() - 3600
    os.utime(old / "REUSE_REFUSED", (past, past))
    done = supervise_stub(tmp_path, launcher, 1)
    assert done.returncode == 20 and "marker line" not in done.stdout


def test_the_merge_form_names_the_reason_of_each_refused_shard_and_counts_them(
    tmp_path: Path,
) -> None:
    launcher = marker_launcher(tmp_path, {1: 20, 2: 20}, marker_for={1, 2})
    assert supervise_stub(tmp_path, launcher, 1).returncode == 20
    assert supervise_stub(tmp_path, launcher, 2).returncode == 20
    done = merge_stub(tmp_path, launcher)
    assert done.returncode == 20, done.stderr
    assert "shard 1 was refused by the reuse guard" in done.stderr
    assert "shard 2 was refused by the reuse guard" in done.stderr
    assert done.stderr.count("  marker line 1") == 2 and "marker line 7" not in done.stderr
    assert "2 of 2 shards refused" in done.stderr


def test_the_merge_form_counts_one_refused_shard_of_two(tmp_path: Path) -> None:
    launcher = marker_launcher(tmp_path, {1: 20, 2: 0}, marker_for={1})
    assert supervise_stub(tmp_path, launcher, 1).returncode == 20
    assert supervise_stub(tmp_path, launcher, 2).returncode == 0
    done = merge_stub(tmp_path, launcher)
    assert done.returncode == 20 and "  marker line 1" in done.stderr
    assert "1 of 2 shards refused" in done.stderr


def test_the_watcher_ends_when_every_shard_is_finished_or_refused(tmp_path: Path) -> None:
    dirs = two_shards(tmp_path)
    (dirs[0] / "DONE").write_text("done\n")
    (dirs[1] / "REUSE_REFUSED").write_text("refused\n")
    code, said = watch(dirs, 99.0, tmp_path / "STOP", interval=60.0)
    assert code == 0 and "refused by the reuse guard" in said.lines[-1]


def test_the_watcher_ends_when_every_shard_is_refused(tmp_path: Path) -> None:
    dirs = two_shards(tmp_path)
    for path in dirs:
        (path / "REUSE_REFUSED").write_text("refused\n")
    code, said = watch(dirs, 99.0, tmp_path / "STOP", interval=60.0)
    assert code == 0 and "refused by the reuse guard" in said.lines[-1]


def test_the_watcher_goes_on_while_a_shard_is_neither_finished_nor_refused(
    tmp_path: Path,
) -> None:
    dirs = two_shards(tmp_path)
    (dirs[0] / "REUSE_REFUSED").write_text("refused\n")
    with pytest.raises(AssertionError, match="the watcher kept waiting"):
        watch(dirs, 99.0, tmp_path / "STOP", interval=60.0)


@pytest.mark.parametrize("folder", ["longmemeval", "locomo"])
def test_the_reuse_check_option_passes_through_run_sh_and_makes_no_file(
    tmp_path: Path, folder: str
) -> None:
    script = profiles.LONGMEMEVAL.folder.parent / folder / "run.sh"
    done = shell(
        script, "--smoke", "--yes", "--preset", "raw" if folder == "longmemeval" else "d2v3-llm",
        "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
        "--reuse-check",
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert done.stdout == "" and not (tmp_path / "runs").exists()
    assert not (tmp_path / "results").exists()
