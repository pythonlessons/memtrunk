"""``--from-run`` with ``--shard``: a copy of one shard of a run is shard I of N of its own run.

Every run here is an offline smoke run. No test reaches an endpoint or the network.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from tests.selection_stub import needs_numpy
from tests.settings_support import reset_settings_caches
from tests.test_public_qa_selection import gate
from tests.test_public_qa_shards import (
    ISOLATION_KEYS,
    ids,
    plan,
    qa,
    qa_env,
    read,
    shard_runs,
)

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import merge_shards, qa_bench  # noqa: E402

__all__ = ["gate", "qa_env"]
pytestmark = pytest.mark.timeout(300)
STAGES = "recall,read,judge,report"
OPTIONS = ("--max-chars", "8000")


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[Path]]:
    """The two finished shards of one smoke run, made once for the module."""
    root = tmp_path_factory.mktemp("shard-sources")
    with pytest.MonkeyPatch.context() as patch:
        for name in ISOLATION_KEYS:
            patch.setenv(name, "")
            patch.delenv(name)
        for name in [n for n in os.environ if n.startswith(("MEMTRUNK_QA_", "MEMORY_"))]:
            patch.delenv(name)
        patch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
        patch.setenv("MEMORY_RERANKER_PROVIDER", "none")
        try:
            yield shard_runs(root, 2, *OPTIONS)
        finally:
            reset_settings_caches()
            reset_memory_engine_for_testing()


def twin(source: Path, target: Path, shard: str, *extra: str) -> int:
    return qa("--shard", shard, "--from-run", str(source), "--out", str(target), *OPTIONS, *extra)


def finish(target: Path, shard: str, *extra: str) -> int:
    return qa(
        "--shard", shard, "--out", str(target), *OPTIONS, *extra, "--resume", "--stages", STAGES
    )


def test_a_copy_of_shard_one_is_shard_one_of_its_own_run(
    sources: list[Path], qa_env: None, tmp_path: Path
) -> None:
    assert twin(sources[0], tmp_path / "t1", "1/2", "--k", "3") == 0
    stored, copied = (read(d / "manifest.json") for d in (sources[0], tmp_path / "t1"))
    assert copied["shard"] == stored["shard"] == {"index": 1, "count": 2}
    assert copied["questions"] == stored["questions"]
    assert copied["selection"] == stored["selection"]
    assert copied["settings"]["k"] == 3 != stored["settings"]["k"]
    assert copied["from_run"]["runId"] == sources[0].name
    assert ids(tmp_path / "t1", "ingest") == ids(sources[0], "ingest")


def test_the_copy_of_a_shard_resumes_as_that_shard_only(
    sources: list[Path], qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert twin(sources[1], tmp_path / "t2", "2/2", "--k", "3") == 0
    capsys.readouterr()
    assert finish(tmp_path / "t2", "1/2", "--k", "3") == 1
    assert "the stored run is shard 2/2 and this run asks for shard 1/2" in capsys.readouterr().err
    assert finish(tmp_path / "t2", "2/2", "--k", "3") == 0
    assert (tmp_path / "t2" / "DONE").is_file()
    assert ids(tmp_path / "t2", "judge") == ids(sources[1], "judge")


def test_the_twin_shards_join_into_one_run_with_the_questions_of_the_plan(
    sources: list[Path], qa_env: None, tmp_path: Path
) -> None:
    twins = [tmp_path / "t1", tmp_path / "t2"]
    for index, (source, target) in enumerate(zip(sources, twins, strict=True), 1):
        assert twin(source, target, f"{index}/2", "--k", "3") == 0
        assert finish(target, f"{index}/2", "--k", "3") == 0
    out = tmp_path / "merged"
    merged = merge_shards.merge(twins, out, dataset=None, smoke=True)
    assert merged["shards"] == 2
    assert merged["shard_run_ids"] == [t.name for t in twins]
    assert merged["settings"]["k"] == 3
    assert "shard" not in merged
    assert "from_run" not in merged
    assert merged["from_run_shards"] == [read(t / "manifest.json")["from_run"] for t in twins]
    assert ids(out, "judge") == [item.id for item in plan().items]
    assert (out / "DONE").is_file()


def test_the_merge_accepts_twins_that_name_other_sources(
    sources: list[Path], qa_env: None, tmp_path: Path
) -> None:
    """The run id and the hash of the source differ by design between the twin shards."""
    twins = [tmp_path / "t1", tmp_path / "t2"]
    for index, (source, target) in enumerate(zip(sources, twins, strict=True), 1):
        assert twin(source, target, f"{index}/2") == 0
        assert finish(target, f"{index}/2") == 0
    first, second = (read(t / "manifest.json")["from_run"] for t in twins)
    assert first["runId"] != second["runId"]
    assert first["manifestSha256"] != second["manifestSha256"]
    merge_shards.merge(twins, tmp_path / "merged", dataset=None, smoke=True)


def test_the_merge_refuses_a_twin_shard_and_a_shard_that_is_no_twin(
    sources: list[Path], qa_env: None, tmp_path: Path
) -> None:
    target = tmp_path / "t1"
    assert twin(sources[0], target, "1/2") == 0
    assert finish(target, "1/2") == 0
    with pytest.raises(qa_bench.RunRefused, match=r"differs from .* in 'from_run'"):
        merge_shards.merge([target, sources[1]], tmp_path / "merged", dataset=None, smoke=True)


@pytest.mark.parametrize(
    ("shard", "stored"),
    [("2/2", "shard 1/2"), ("1/3", "shard 1/2"), ("1/1", "shard 1/2")],
)
def test_a_copy_asks_for_the_shard_of_its_source_and_no_other(
    shard: str,
    stored: str,
    sources: list[Path],
    qa_env: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert twin(sources[0], tmp_path / "t", shard) == 1
    err = capsys.readouterr().err
    assert f"--from-run: the stored run is {stored} and this run asks for shard {shard}" in err
    assert not (tmp_path / "t").exists()


def test_a_copy_of_a_shard_without_the_shard_option_is_refused(
    sources: list[Path], qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert qa("--from-run", str(sources[0]), "--out", str(tmp_path / "t"), *OPTIONS) == 1
    err = capsys.readouterr().err
    assert "the stored run is shard 1/2 and this run asks for the whole run" in err
    assert not (tmp_path / "t").exists()


def test_a_copy_of_a_run_that_is_no_shard_takes_no_shard_option(
    qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert qa("--out", str(tmp_path / "whole"), *OPTIONS) == 0
    capsys.readouterr()
    assert twin(tmp_path / "whole", tmp_path / "t", "1/2") == 1
    err = capsys.readouterr().err
    assert "the stored run is the whole run and this run asks for shard 1/2" in err
    assert not (tmp_path / "t").exists()


def test_a_copy_of_a_shard_that_selects_other_questions_is_refused(
    sources: list[Path], qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert twin(sources[0], tmp_path / "t", "1/2", "--limit", "5") == 1
    err = capsys.readouterr().err
    assert "differs from the source run" in err
    assert not (tmp_path / "t").exists()


def test_a_shard_copy_may_differ_in_the_allowed_settings_only(
    sources: list[Path], qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert twin(sources[0], tmp_path / "t", "1/2", "--max-chars", "999") == 0
    capsys.readouterr()
    assert twin(sources[0], tmp_path / "u", "1/2", "--ingest", "hook") == 1
    assert "--ingest" in capsys.readouterr().err


def test_a_copy_of_a_run_that_is_no_shard_still_works_as_before(
    qa_env: None, tmp_path: Path
) -> None:
    whole, target = tmp_path / "whole", tmp_path / "t"
    assert qa("--out", str(whole), *OPTIONS) == 0
    assert qa("--from-run", str(whole), "--out", str(target), *OPTIONS, "--k", "3") == 0
    copied = read(target / "manifest.json")
    assert "shard" not in copied
    assert copied["questions"] == len(plan().items)
    argv = ("--out", str(target), *OPTIONS, "--k", "3", "--resume", "--stages", STAGES)
    assert qa(*argv) == 0


def test_a_shard_is_still_refused_with_a_grid(
    qa_env: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        qa("--shard", "1/2", "--grid", "--out", str(tmp_path / "g"))
    assert "--shard cannot combine with --grid" in capsys.readouterr().err


@needs_numpy
def test_the_twin_shards_with_another_packer_mode_join_into_one_run(
    gate: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("MEMORY_PACKER_MODE", raising=False)
    gated = ("--selection", "on")
    density = ("--packer-mode", "density")
    sources = shard_runs(tmp_path / "source", 2, *OPTIONS, *gated, "--packer-mode", "score")
    twins = [tmp_path / "t1", tmp_path / "t2"]
    for index, (source, target) in enumerate(zip(sources, twins, strict=True), 1):
        assert twin(source, target, f"{index}/2", *gated, "--only-gate-differs", *density) == 0
        assert finish(target, f"{index}/2", *gated, *density) == 0
    assert {read(t / "manifest.json")["settings"]["packerMode"] for t in twins} == {"density"}
    merged = merge_shards.merge(twins, tmp_path / "merged", dataset=None, smoke=True)
    assert merged["settings"]["packerMode"] == "density"
    assert merged["shards"] == 2
