"""The embedding cache in the public QA runner: the file, the manifest block, the stage entries and
the merge of shards.

No test loads a model or reaches the network. The counters of the cache come from a fake, and every
run is an offline smoke run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import pwd
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from memtrunk_memory.shared.platform.engine import reset_memory_engine_for_testing
from tests import locomo_benchmark_support as support
from tests.qa_stub import reset_process_state
from tests.settings_support import reset_settings_caches
from tests.test_public_qa_runner import _qa, _smoke_args
from tests.test_public_qa_shards import copy_shards, read, shard_runs, write

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _qa_arms,
    _qa_embedding_cache,
    _qa_stages,
    _qa_store,
    merge_shards,
    qa_bench,
)

support.require_folder()
run_script = support.load_script("bench_run")

pytestmark = pytest.mark.timeout(300)
VARIABLE = _qa_embedding_cache.VARIABLE
KEY = _qa_embedding_cache.KEY
ZERO = dict.fromkeys(_qa_embedding_cache.COUNTERS, 0)
_ENV_PREFIXES = ("MEMTRUNK_QA_", "MEMORY_", "MEMTRUNK_BENCH_")


class FakeStats:
    """The process counters of the cache. A test adds to them, as the embedder would."""

    def __init__(self) -> None:
        self.counts = dict(ZERO)

    def stats(self) -> dict[str, int]:
        return dict(self.counts)

    def reset(self) -> None:
        self.counts = dict(ZERO)

    def add(self, **counts: int) -> None:
        for name, value in counts.items():
            self.counts[name] += value


def _isolate(patch: pytest.MonkeyPatch, home: Path) -> None:
    for name in [n for n in os.environ if n.startswith(_ENV_PREFIXES)]:
        patch.delenv(name)
    patch.setenv("HOME", str(home))
    patch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    patch.setenv("MEMORY_RERANKER_PROVIDER", "none")


@pytest.fixture(autouse=True)
def _clean_process() -> Iterator[None]:
    reset_process_state()
    yield
    reset_process_state()


@pytest.fixture
def bench_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """A clean environment with a home directory in tmp_path. Yields that home."""
    saved = dict(os.environ)
    home = tmp_path / "home"
    _isolate(monkeypatch, home)
    yield home
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeStats:
    stats = FakeStats()
    for module in (_qa_embedding_cache, _qa_stages, _common):
        monkeypatch.setattr(module, "embedding_cache_stats", stats.stats)
    monkeypatch.setattr(_qa_embedding_cache, "reset_embedding_cache_stats", stats.reset)
    return stats


def _default_file(home: Path) -> str:
    return str(home / ".memtrunk" / "bench-cache" / "embeddings.sqlite3")


def test_the_default_file_is_in_the_home_cache_directory(bench_env: Path) -> None:
    assert _qa_embedding_cache.configured_path(None) == _default_file(bench_env)


def test_the_cache_directory_variable_moves_the_default_file(
    bench_env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MEMTRUNK_BENCH_CACHE", str(tmp_path / "elsewhere"))
    assert _qa_embedding_cache.configured_path(None) == str(
        tmp_path / "elsewhere" / "embeddings.sqlite3"
    )
    monkeypatch.setenv("MEMTRUNK_BENCH_CACHE", "~/bench")
    assert _qa_embedding_cache.configured_path(None) == str(
        bench_env / "bench" / "embeddings.sqlite3"
    )
    monkeypatch.setenv("MEMTRUNK_BENCH_CACHE", "")
    assert _qa_embedding_cache.configured_path(None) == _default_file(bench_env)


def test_the_flag_wins_over_the_exported_variable_and_the_variable_wins_over_the_default(
    bench_env: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exported, chosen = str(tmp_path / "exported.sqlite3"), str(tmp_path / "chosen.sqlite3")
    monkeypatch.setenv(VARIABLE, exported)
    assert _qa_embedding_cache.configured_path(chosen) == chosen
    assert _qa_embedding_cache.configured_path(None) == exported
    assert _qa_embedding_cache.configured_path("off") == ""
    monkeypatch.delenv(VARIABLE)
    assert _qa_embedding_cache.configured_path(None) == _default_file(bench_env)


def test_a_flag_path_is_expanded_and_made_absolute(bench_env: Path) -> None:
    assert _qa_embedding_cache.configured_path("~/own.sqlite3") == str(bench_env / "own.sqlite3")
    assert Path(_qa_embedding_cache.configured_path("own.sqlite3")).is_absolute()


def test_the_flag_takes_a_path_or_off_and_refuses_an_empty_value() -> None:
    parser = qa_bench._parser()
    base = ["--benchmark", "locomo", "--smoke", "--out", "x"]
    assert parser.parse_args(base).embedding_cache is None
    assert parser.parse_args([*base, "--embedding-cache", "off"]).embedding_cache == "off"
    assert parser.parse_args([*base, "--embedding-cache", "/a/b"]).embedding_cache == "/a/b"
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--embedding-cache", ""])
    with pytest.raises(argparse.ArgumentTypeError):
        _qa_embedding_cache.flag_value("")


@pytest.mark.parametrize(
    ("provider", "flag", "enabled", "path_set"),
    [
        ("local", None, True, True),
        ("local", "/x/c.sqlite3", True, True),
        ("local", "off", False, False),
        ("fake", None, False, True),
        ("remote", "/x/c.sqlite3", False, True),
        ("none", None, False, True),
        ("fake", "off", False, False),
    ],
)
def test_the_block_says_enabled_only_for_the_local_provider(
    bench_env: Path, provider: str, flag: str | None, enabled: bool, path_set: bool
) -> None:
    block = _qa_embedding_cache.record(flag, provider)
    assert block == {
        "enabled": enabled,
        "provider": provider,
        "pathSet": path_set,
        "mode": "single-text",
        **ZERO,
    }


def test_the_block_never_holds_a_path(bench_env: Path, tmp_path: Path) -> None:
    block = _qa_embedding_cache.record(str(tmp_path / "secret-name.sqlite3"), "local")
    text = json.dumps(block)
    assert "secret-name" not in text and str(tmp_path) not in text and str(bench_env) not in text


def _session(
    tmp_path: Path, manifest: dict[str, Any], flag: str | None, *, inside: Any = None
) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    with (
        _qa_store.RunDir(tmp_path / "run") as run,
        _qa_embedding_cache.session(run, manifest, flag),
    ):
        seen["variable"] = os.environ.get(VARIABLE)
        if inside:
            inside()
    return seen


def test_the_session_sets_the_file_for_the_local_provider(
    bench_env: Path, fake: FakeStats, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.delenv(VARIABLE, raising=False)
    chosen = str(tmp_path / "chosen.sqlite3")
    manifest: dict[str, Any] = {KEY: _qa_embedding_cache.record(chosen, "local")}
    seen = _session(tmp_path, manifest, chosen, inside=lambda: fake.add(hits=3, misses=1, stored=1))
    assert seen["variable"] == chosen
    assert manifest[KEY] == {
        "enabled": True,
        "provider": "local",
        "pathSet": True,
        "mode": "single-text",
        "hits": 3,
        "misses": 1,
        "errors": 0,
        "stored": 1,
    }
    assert read(tmp_path / "run" / "manifest.json") == manifest


def test_the_session_uses_the_default_file_without_a_flag(
    bench_env: Path, fake: FakeStats, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.delenv(VARIABLE, raising=False)
    assert _session(tmp_path, {}, None)["variable"] == _default_file(bench_env)


@pytest.mark.parametrize("provider", ["fake", "remote", "none"])
def test_the_session_sets_nothing_for_another_provider(
    bench_env: Path,
    fake: FakeStats,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", provider)
    monkeypatch.delenv(VARIABLE, raising=False)
    manifest: dict[str, Any] = {}
    assert _session(tmp_path, manifest, None)["variable"] is None
    assert _session(tmp_path, manifest, str(tmp_path / "c.sqlite3"))["variable"] is None
    assert manifest[KEY]["enabled"] is False and manifest[KEY]["provider"] == provider


def test_an_exported_variable_is_kept_and_the_flag_overrides_it(
    bench_env: Path, fake: FakeStats, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv(VARIABLE, str(tmp_path / "exported.sqlite3"))
    assert _session(tmp_path, {}, None)["variable"] == str(tmp_path / "exported.sqlite3")
    assert _session(tmp_path, {}, str(tmp_path / "flag.sqlite3"))["variable"] == str(
        tmp_path / "flag.sqlite3"
    )


def test_off_removes_an_exported_variable_for_the_run(
    bench_env: Path, fake: FakeStats, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv(VARIABLE, str(tmp_path / "exported.sqlite3"))
    manifest: dict[str, Any] = {}
    assert _session(tmp_path, manifest, "off")["variable"] is None
    assert manifest[KEY]["enabled"] is False and manifest[KEY]["pathSet"] is False


def test_a_resumed_run_adds_to_the_counters_of_the_stored_manifest(
    bench_env: Path, fake: FakeStats, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    stored = {
        "enabled": True,
        "provider": "local",
        "pathSet": True,
        "mode": "single-text",
        "hits": 5,
        "misses": 7,
        "errors": 0,
        "stored": 2,
    }
    manifest: dict[str, Any] = {KEY: dict(stored)}
    _session(tmp_path, manifest, "off", inside=lambda: fake.add(hits=3, misses=1, stored=1))
    assert manifest[KEY] == stored | {
        "provider": "fake",
        "hits": 8,
        "misses": 8,
        "errors": 0,
        "stored": 3,
    }


def test_a_stored_manifest_without_the_block_starts_at_zero(
    bench_env: Path, fake: FakeStats, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    manifest: dict[str, Any] = {"schema": 1}
    _session(tmp_path, manifest, str(tmp_path / "c.sqlite3"), inside=lambda: fake.add(misses=4))
    assert (manifest[KEY]["hits"], manifest[KEY]["misses"]) == (0, 4)


def test_the_session_forgets_counts_of_an_earlier_session(
    bench_env: Path, fake: FakeStats, tmp_path: Path
) -> None:
    fake.add(hits=9, misses=9)
    manifest: dict[str, Any] = {}
    _session(tmp_path, manifest, None)
    assert {name: manifest[KEY][name] for name in ZERO} == ZERO


def test_the_session_writes_the_manifest_when_the_stage_fails(
    bench_env: Path, fake: FakeStats, tmp_path: Path
) -> None:
    manifest: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match="boom"):

        def stage() -> None:
            fake.add(hits=2)
            _fail()

        _session(tmp_path, manifest, None, inside=stage)
    assert read(tmp_path / "run" / "manifest.json")[KEY]["hits"] == 2


def _fail() -> None:
    raise RuntimeError("boom")


def test_a_stage_entry_holds_the_counters_of_its_own_stage(tmp_path: Path, fake: FakeStats) -> None:
    with _qa_store.RunDir(tmp_path) as run:
        recorder = _qa_stages.Recorder(run, enabled=True)
        fake.add(hits=100)
        with recorder.stage("ingest"):
            fake.add(hits=2, misses=5, stored=5)
            opened = read(tmp_path / "stages.json")["stages"]["ingest"]["runs"][-1]
        with recorder.stage("read"):
            pass
        recorder.nested("consolidate", 1.0, within="ingest")
    stages = read(tmp_path / "stages.json")["stages"]
    assert stages["ingest"]["runs"][0]["embeddingCache"] == {
        "hits": 2,
        "misses": 5,
        "errors": 0,
        "stored": 5,
    }
    assert stages["read"]["runs"][0]["embeddingCache"] == ZERO
    assert "embeddingCache" not in opened and opened["completed"] is False
    assert "embeddingCache" not in stages["consolidate"]["runs"][0]


def test_a_stage_that_fails_still_records_its_counters(tmp_path: Path, fake: FakeStats) -> None:
    with _qa_store.RunDir(tmp_path) as run:
        recorder = _qa_stages.Recorder(run, enabled=True)
        with pytest.raises(RuntimeError, match="boom"), recorder.stage("recall"):
            fake.add(errors=1)
            _fail()
    entry = read(tmp_path / "stages.json")["stages"]["recall"]["runs"][0]
    assert entry["completed"] is False and entry["embeddingCache"]["errors"] == 1


def test_an_ingest_row_holds_the_counters_of_its_own_case(fake: FakeStats) -> None:
    fake.add(hits=50)
    timer = _common.IngestTimer()
    fake.add(hits=1, misses=3)
    assert _common.ingest_timings(timer, 1.0, "none")["embeddingCache"] == {
        "hits": 1,
        "misses": 3,
        "errors": 0,
        "stored": 0,
    }


def test_the_manifest_block_does_not_stop_a_resume_or_a_copy() -> None:
    assert KEY in qa_bench._VOLATILE and KEY in _qa_arms.TWIN_IGNORED
    old = {KEY: {"enabled": True, "hits": 9}, "k": 10}
    new = {KEY: {"enabled": False, "hits": 0}, "k": 10}
    assert qa_bench._arm_differences(old, new) is None
    assert _qa_arms.twin_differences(old, new) == []


@pytest.fixture
def stub_counts(monkeypatch: pytest.MonkeyPatch, fake: FakeStats) -> FakeStats:
    """Make each ingest stage count 4 hits and 2 misses, as a run with a warm cache would."""
    original = qa_bench._ingest

    async def counting(*args: Any, **kwargs: Any) -> Any:
        fake.add(hits=4, misses=2)
        return await original(*args, **kwargs)

    monkeypatch.setattr(qa_bench, "_ingest", counting)
    return fake


async def test_a_smoke_run_records_the_block_and_no_path(
    bench_env: Path, stub_counts: FakeStats, tmp_path: Path
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    manifest = read(out / "manifest.json")
    assert manifest[KEY] == {
        "enabled": False,
        "provider": "none",
        "pathSet": True,
        "mode": "single-text",
        "hits": 4,
        "misses": 2,
        "errors": 0,
        "stored": 0,
    }
    assert "embeddings.sqlite3" not in (out / "manifest.json").read_text(encoding="utf-8")
    assert not (bench_env / ".memtrunk").exists()
    for stage, entries in read(out / "stages.json")["stages"].items():
        for entry in entries["runs"]:
            if "nestedIn" not in entry:
                assert set(entry["embeddingCache"]) == set(ZERO), stage
    assert read(out / "stages.json")["stages"]["ingest"]["runs"][0]["embeddingCache"] == {
        "hits": 4,
        "misses": 2,
        "errors": 0,
        "stored": 0,
    }


async def test_off_records_that_no_file_was_chosen(bench_env: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--embedding-cache", "off")) == 0
    block = read(out / "manifest.json")[KEY]
    assert (block["enabled"], block["pathSet"]) == (False, False)


async def test_a_resume_adds_to_the_counters_and_ignores_a_changed_flag(
    bench_env: Path, stub_counts: FakeStats, tmp_path: Path
) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--stages", "ingest")) == 0
    first = read(out / "manifest.json")[KEY]
    assert (first["hits"], first["misses"]) == (4, 2)
    resumed = _smoke_args(
        out, "locomo", "--embedding-cache", "off", "--resume", "--stages", "ingest"
    )
    assert await _qa(*resumed) == 0
    second = read(out / "manifest.json")[KEY]
    assert (second["hits"], second["misses"]) == (8, 4)
    assert second["pathSet"] is True and second["enabled"] is False
    runs = read(out / "stages.json")["stages"]["ingest"]["runs"]
    assert [r["embeddingCache"]["hits"] for r in runs] == [4, 4]


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[Path]]:
    """The two finished shards of one smoke run, made once for the module."""
    root = tmp_path_factory.mktemp("cache-shards")
    with pytest.MonkeyPatch.context() as patch:
        _isolate(patch, root / "home")
        try:
            yield shard_runs(root, 2)
        finally:
            reset_settings_caches()
            reset_memory_engine_for_testing()


def test_the_merge_sums_the_counters_of_the_shards(sources: list[Path], tmp_path: Path) -> None:
    shards = copy_shards(sources, tmp_path / "in")
    blocks = [
        {
            "enabled": True,
            "provider": "local",
            "pathSet": True,
            "mode": "single-text",
            "hits": 3,
            "misses": 2,
            "errors": 0,
            "stored": 2,
        },
        {
            "enabled": False,
            "provider": "local",
            "pathSet": False,
            "mode": "single-text",
            "hits": 10,
            "misses": 1,
            "errors": 1,
            "stored": 0,
        },
    ]
    for shard, block in zip(shards, blocks, strict=True):
        manifest = read(shard / "manifest.json")
        manifest[KEY] = block
        write(shard / "manifest.json", manifest)
    joined = merge_shards.merge(shards, tmp_path / "merged", dataset=None, smoke=True)
    assert joined[KEY] == {
        "enabled": True,
        "provider": "local",
        "pathSet": True,
        "mode": "single-text",
        "hits": 13,
        "misses": 3,
        "errors": 1,
        "stored": 2,
    }
    assert read(tmp_path / "merged" / "manifest.json")[KEY] == joined[KEY]


def test_the_merge_counts_a_shard_without_the_block_as_zero(
    sources: list[Path], tmp_path: Path
) -> None:
    shards = copy_shards(sources, tmp_path / "in")
    manifest = read(shards[0] / "manifest.json")
    manifest[KEY] = dict(manifest[KEY]) | {"enabled": True, "hits": 6}
    write(shards[0] / "manifest.json", manifest)
    old = read(shards[1] / "manifest.json")
    del old[KEY]
    write(shards[1] / "manifest.json", old)
    joined = merge_shards.merge(shards, tmp_path / "merged", dataset=None, smoke=True)
    assert (joined[KEY]["enabled"], joined[KEY]["hits"], joined[KEY]["misses"]) == (True, 6, 0)


def test_the_merge_accepts_old_shards_that_have_no_block(
    sources: list[Path], tmp_path: Path
) -> None:
    shards = copy_shards(sources, tmp_path / "in")
    for shard in shards:
        manifest = read(shard / "manifest.json")
        del manifest[KEY]
        write(shard / "manifest.json", manifest)
    joined = merge_shards.merge(shards, tmp_path / "merged", dataset=None, smoke=True)
    assert KEY not in joined and KEY not in read(tmp_path / "merged" / "manifest.json")


def test_the_cache_variable_passes_the_preset_runner_and_its_path_stays_hidden(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = str(tmp_path / "cache-file-name.sqlite3")
    monkeypatch.setenv(VARIABLE, secret)
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "1")
    preset = run_script.load_preset("d2v3-llm")
    assert run_script.runner_environment(preset, None, smoke=False)[VARIABLE] == secret
    assert VARIABLE not in run_script.ignored_variables(preset, None, smoke=False)
    record = run_script.environment_record(preset, None, smoke=False)
    assert record["variables"][VARIABLE] == "<set>"
    assert "cache-file-name" not in json.dumps(record)


def test_a_home_directory_that_is_unknown_turns_the_default_off_with_one_warning(
    bench_env: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def no_entry(uid: int) -> Any:
        raise KeyError(uid)

    monkeypatch.delenv("HOME")
    monkeypatch.setattr(pwd, "getpwuid", no_entry)
    _qa_embedding_cache._warn_no_home.cache_clear()
    with caplog.at_level(logging.WARNING, logger=_qa_embedding_cache.logger.name):
        assert _qa_embedding_cache.configured_path(None) == ""
        block = _qa_embedding_cache.record(None, "local")
    assert (block["enabled"], block["pathSet"]) == (False, False)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "MEMTRUNK_BENCH_CACHE" in warnings[0]
    assert "/" not in warnings[0].replace("--embedding-cache PATH", "")
    monkeypatch.setenv(VARIABLE, "/exported/c.sqlite3")
    assert _qa_embedding_cache.configured_path(None) == "/exported/c.sqlite3"


def _preset_runner_options(*argv: str) -> argparse.Namespace:
    return run_script.build_parser().parse_args(["--preset", "d2v3-llm", *argv])


def test_the_preset_runner_takes_off_an_absolute_path_or_a_home_path_for_the_cache() -> None:
    assert _preset_runner_options().embedding_cache is None
    for value in ("off", "/a/b.sqlite3", "~/b.sqlite3"):
        assert _preset_runner_options("--embedding-cache", value).embedding_cache == value
    for value in ("relative.sqlite3", ""):
        with pytest.raises(SystemExit):
            _preset_runner_options("--embedding-cache", value)


def test_the_default_forwards_nothing_and_the_option_reaches_the_qa_command_line() -> None:
    preset = run_script.load_preset("d2v3-llm")
    default = dataclasses.replace(
        preset, forwarded=run_script.forwarded_arguments(_preset_runner_options())
    )
    off = dataclasses.replace(
        preset,
        forwarded=run_script.forwarded_arguments(
            _preset_runner_options("--embedding-cache", "off")
        ),
    )
    assert default.forwarded == () and off.forwarded == ("--embedding-cache", "off")
    assert "--embedding-cache" not in run_script.runner_arguments(default, None, None, smoke=True)
    arguments = run_script.runner_arguments(off, None, None, smoke=True)
    assert arguments[-2:] == ["--embedding-cache", "off"]
    assert arguments.count("--embedding-cache") == 1


def test_the_chain_of_the_preset_runner_starts_qa_bench_with_the_forwarded_option(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="started", stderr="")

    monkeypatch.setattr(run_script.subprocess, "run", fake_run)
    for argv, expected in ((("--embedding-cache", "off"), True), ((), False)):
        preset = dataclasses.replace(
            run_script.load_preset("d2v3-llm"),
            forwarded=run_script.forwarded_arguments(_preset_runner_options(*argv)),
        )
        run_script.start_chain(
            tmp_path / "run", preset, None, None, run_script.Console(), smoke=True, max_tokens=None
        )
        assert ("--embedding-cache" in seen[-1]) is expected
    assert seen[0][seen[0].index("--embedding-cache") + 1] == "off"


def test_the_environment_record_lists_the_option_without_a_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    preset = run_script.load_preset("d2v3-llm")
    path = str(tmp_path / "private-name.sqlite3")
    for value, shown in (("off", "off"), (path, "<set>")):
        forwarded = run_script.forwarded_arguments(
            _preset_runner_options("--embedding-cache", value)
        )
        record = run_script.environment_record(
            dataclasses.replace(preset, forwarded=forwarded), None, smoke=True
        )
        assert record["forwarded_options"] == {"--embedding-cache": shown}
        assert "private-name" not in json.dumps(record)
    assert "forwarded_options" not in run_script.environment_record(preset, None, smoke=True)


def test_a_retrieval_preset_refuses_the_cache_option(capsys: pytest.CaptureFixture[str]) -> None:
    code = run_script.main(
        ["--benchmark", "longmemeval", "--smoke", "--preset", "retrieval-gate-on",
         "--embedding-cache", "off"],
        default_benchmark="longmemeval",
    )  # fmt: skip
    assert code == 1
    assert "option of the QA presets" in capsys.readouterr().err
