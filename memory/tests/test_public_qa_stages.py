"""The stages file of the public QA runner: its probes, its recorder and its place in a run.

A probe never raises. A value that a host cannot give is ``None`` with a reason. No test starts a
real process or sleeps.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_stages, _qa_store  # noqa: E402
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.test_public_qa_runner import _qa, _smoke_args  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_process() -> Iterator[None]:
    reset_process_state()
    yield
    reset_process_state()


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


def _usage(raw: int) -> Any:
    return lambda _who: SimpleNamespace(ru_maxrss=raw)


@pytest.mark.parametrize(("platform", "expected"), [("darwin", 5000), ("linux", 5000 * 1024)])
def test_the_peak_rss_is_normalised_to_bytes(
    platform: str, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(_qa_stages.resource, "getrusage", _usage(5000))
    assert _qa_stages.peak_rss_bytes() == {"value": expected, "nullReason": None}


def test_a_peak_rss_probe_that_fails_is_null_with_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_who: int) -> Any:
        raise OSError("no")

    monkeypatch.setattr(_qa_stages.resource, "getrusage", fail)
    assert _qa_stages.peak_rss_bytes() == {"value": None, "nullReason": "OSError"}


def test_the_load_average_is_three_numbers_or_null_with_a_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "getloadavg", lambda: (0.5, 0.25, 0.125))
    assert _qa_stages.load_average() == {"value": [0.5, 0.25, 0.125], "nullReason": None}

    def fail() -> Any:
        raise OSError

    monkeypatch.setattr(os, "getloadavg", fail)
    assert _qa_stages.load_average() == {"value": None, "nullReason": "OSError"}


def _ran(stdout: str) -> Any:
    return lambda argv, **_: subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")


def test_the_cpu_model_on_macos_comes_from_sysctl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    seen: list[list[str]] = []

    def run(argv: list[str], **_: Any) -> Any:
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="Apple M9 Test\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert _qa_stages.cpu_model() == {"value": "Apple M9 Test", "nullReason": None}
    assert seen == [["sysctl", "-n", "machdep.cpu.brand_string"]]


def test_the_cpu_model_on_linux_is_the_model_name_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nmodel name\t: Test Core 9000\n", encoding="utf-8")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(_qa_stages, "_CPUINFO", info)
    assert _qa_stages.cpu_model() == {"value": "Test Core 9000", "nullReason": None}
    info.write_text("processor\t: 0\n", encoding="utf-8")
    assert _qa_stages.cpu_model()["value"] is None and _qa_stages.cpu_model()["nullReason"]
    monkeypatch.setattr(_qa_stages, "_CPUINFO", tmp_path / "missing")
    assert _qa_stages.cpu_model() == {"value": None, "nullReason": "FileNotFoundError"}


def test_the_cpu_model_is_null_with_a_reason_when_a_probe_is_missing_or_the_platform_is_new(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(argv: list[str], **_: Any) -> Any:
        raise FileNotFoundError

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", missing)
    assert _qa_stages.cpu_model() == {"value": None, "nullReason": "FileNotFoundError"}
    monkeypatch.setattr(sys, "platform", "plan9")
    result = _qa_stages.cpu_model()
    assert result["value"] is None and "plan9" in result["nullReason"]


def test_the_runners_count_leaves_out_this_process_and_stores_no_command_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mine = os.getpid()
    listing = (
        f"{mine} python -m memtrunk_benchmarks.qa_bench --out a\n"
        "4242 python -m memtrunk_benchmarks.qa_bench --out b\n"
        "4343 python /x/qa_bench.py --out c\n"
        "4444 vim notes.txt\n"
    )
    monkeypatch.setattr(subprocess, "run", _ran(listing))
    assert _qa_stages.concurrent_runners() == {"value": 2, "nullReason": None}

    def fail(argv: list[str], **_: Any) -> Any:
        raise subprocess.TimeoutExpired(argv, 5)

    monkeypatch.setattr(subprocess, "run", fail)
    assert _qa_stages.concurrent_runners() == {"value": None, "nullReason": "TimeoutExpired"}


def test_the_environment_survives_every_probe_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_qa_stages, "_CPUINFO", tmp_path / "missing")

    def fail(*_: Any, **__: Any) -> Any:
        raise OSError

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(os, "getloadavg", fail)
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    monkeypatch.setattr(_qa_stages.resource, "getrusage", fail)
    environment = _qa_stages.environment()
    assert environment["cpuCount"] == {"value": None, "nullReason": "the host gives no count"}
    assert environment["cpuModel"]["value"] is None and environment["cpuModel"]["nullReason"]
    assert environment["os"] and environment["python"]
    assert {"memtrunk-memory", "httpx"} <= set(environment["packages"])


def test_a_stage_adds_one_run_entry_and_a_resume_adds_another(tmp_path: Path) -> None:
    with _qa_store.RunDir(tmp_path) as run:
        recorder = _qa_stages.Recorder(run, enabled=True)
        with recorder.stage("ingest"):
            pass
        recorder.nested("consolidate", 1.5, within="ingest")
    with _qa_store.RunDir(tmp_path) as run:
        again = _qa_stages.Recorder(run, enabled=True)
        with again.stage("ingest"):
            pass
        with again.stage("recall"):
            pass
    data = json.loads((tmp_path / "stages.json").read_text(encoding="utf-8"))
    assert data["schema"] == 1 and set(data["environment"]) >= {"cpuCount", "cpuModel", "os"}
    assert list(data["stages"]) == ["ingest", "consolidate", "recall"]
    ingest = data["stages"]["ingest"]
    assert len(ingest["runs"]) == 2 and ingest["wallSeconds"] >= 0.0
    first = ingest["runs"][0]
    assert set(first) == {
        "startUtc",
        "endUtc",
        "wallSeconds",
        "loadAverageStart",
        "loadAverageEnd",
        "peakRssBytes",
        "concurrentRunners",
        "completed",
        "embeddingCache",
    }
    assert first["startUtc"].endswith("Z") and first["completed"] is True
    nested = data["stages"]["consolidate"]
    assert nested["wallSeconds"] == 1.5 and nested["runs"][0]["nestedIn"] == "ingest"
    assert nested["runs"][0]["startUtc"] is None


def test_a_stage_that_raises_is_recorded_as_not_completed_and_the_error_passes(
    tmp_path: Path,
) -> None:
    with _qa_store.RunDir(tmp_path) as run:
        recorder = _qa_stages.Recorder(run, enabled=True)
        with pytest.raises(RuntimeError, match="boom"), recorder.stage("read"):
            raise RuntimeError("boom")
    data = json.loads((tmp_path / "stages.json").read_text(encoding="utf-8"))
    assert data["stages"]["read"]["runs"][0]["completed"] is False


def test_a_failed_write_never_replaces_the_error_of_the_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_disk(self: Any, name: str, value: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(_qa_store.RunDir, "write_json", full_disk)
    with _qa_store.RunDir(tmp_path) as run:
        recorder = _qa_stages.Recorder(run, enabled=True)
        with pytest.raises(RuntimeError, match="boom"), recorder.stage("read"):
            raise RuntimeError("boom")
        with recorder.stage("judge"):
            pass


def test_a_disabled_recorder_writes_nothing(tmp_path: Path) -> None:
    with _qa_store.RunDir(tmp_path) as run:
        recorder = _qa_stages.Recorder(run, enabled=False)
        with recorder.stage("ingest"):
            pass
        recorder.nested("consolidate", 1.0, within="ingest")
    assert not (tmp_path / "stages.json").exists()


async def test_a_smoke_run_writes_the_stages_file(tmp_path: Path, qa_env: None) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo")) == 0
    data = json.loads((out / "stages.json").read_text(encoding="utf-8"))
    assert list(data["stages"]) == ["ingest", "consolidate", "recall", "read", "judge", "report"]
    assert all(entry["wallSeconds"] >= 0.0 and entry["runs"] for entry in data["stages"].values())
    ingest = data["stages"]["ingest"]["runs"][0]
    assert ingest["peakRssBytes"]["value"] > 0 and ingest["completed"] is True


async def test_no_timings_writes_no_stages_file(tmp_path: Path, qa_env: None) -> None:
    out = tmp_path / "run"
    assert await _qa(*_smoke_args(out, "locomo", "--no-timings")) == 0
    assert not (out / "stages.json").exists()
