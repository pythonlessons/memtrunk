"""``run_qa.sh`` passes the refusal of the reuse guard through: exit code 20 and ``REUSE_REFUSED``.

The script runs the real runner once in the foreground with ``--reuse-preflight``, so these tests
use real stores. A test builds them with the runner on a dataset file and a stub endpoint, and edits
one manifest so that it is a near match. The stages of the chain are a stub that logs its calls and
spends nothing. No test reaches an endpoint or the network.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

import memtrunk_benchmarks  # noqa: E402
from memtrunk_benchmarks import longmemeval_bench  # noqa: E402
from tests import locomo_benchmark_support as support  # noqa: E402

support.require_folder()
bench_run = support.load_script("bench_run")

pytestmark = pytest.mark.timeout(300)

RUN_QA = Path(memtrunk_benchmarks.__file__).parent / "run_qa.sh"
REFUSED_EXIT = 20
STAGES = ["ingest", "recall", "read", "judge", "report"]
STUB_PYTHON = """#!/usr/bin/env bash
echo "$*" >> "${QA_STUB_LOG}"
case "$*" in
  *"--reuse-preflight"*) exec "${QA_REAL_PYTHON}" "${QA_PATCHED}" "${@:3}" ;;
  *"--stages ingest"*) exit "${QA_STUB_INGEST_EXIT:-0}" ;;
esac
"""
PATCHED_RUNNER = """import runpy
import sys

from memtrunk_benchmarks import _common

_common.pinned_encoder = lambda provider: {"name": "test-encoder", "onnx_sha256": "ab" * 32}
sys.argv = ["qa_bench", *sys.argv[1:]]
runpy.run_module("memtrunk_benchmarks.qa_bench", run_name="__main__")
"""
BASE_ENV = {
    "MEMTRUNK_QA_BASE_URL": "http://127.0.0.1:9/v1",
    "MEMTRUNK_QA_API_KEY": "sk-test-FAKE-0123456789abcdef",
    "MEMTRUNK_QA_READER_MODEL": "reader",
    "MEMTRUNK_QA_JUDGE_MODEL": "judge",
    "MEMORY_EMBEDDING_PROVIDER": "none",
    "MEMORY_RERANKER_PROVIDER": "none",
}


def environment(tmp_path: Path, **extra: str) -> dict[str, str]:
    stub = tmp_path / "stub-python"
    stub.write_text(STUB_PYTHON, encoding="utf-8")
    stub.chmod(0o755)
    patched = tmp_path / "patched_qa_bench.py"
    patched.write_text(PATCHED_RUNNER, encoding="utf-8")
    kept = {
        k: v for k, v in os.environ.items() if not k.startswith(("MEMTRUNK_QA_", "MEMORY_", "QA_"))
    }
    stubbed = {
        "MEMTRUNK_QA_PYTHON": str(stub),
        "QA_REAL_PYTHON": sys.executable,
        "QA_PATCHED": str(patched),
        "QA_STUB_LOG": str(tmp_path / "stub.log"),
    }
    return kept | BASE_ENV | stubbed | extra


def build(args: list[str], env: Mapping[str, str]) -> None:
    done = subprocess.run(
        [sys.executable, env["QA_PATCHED"], *args],
        env=dict(env),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert done.returncode == 0, done.stderr


def finish_store(store: Path, *, consolidation: str | None) -> None:
    """Mark a built store as finished, give its rows a build time, and change its write mode."""
    rows = [json.loads(line) for line in (store / "ingest.jsonl").read_text().splitlines()]
    rows = [{**row, "ingestWallS": 1200.0, "summarizer_calls": 12} for row in rows]
    (store / "ingest.jsonl").write_text("".join(f"{json.dumps(row)}\n" for row in rows))
    (store / "DONE").write_text("done\n", encoding="utf-8")
    if consolidation:
        manifest = json.loads((store / "manifest.json").read_text())
        manifest["memory"]["consolidation"] = consolidation
        (store / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A dataset file, a stores directory that matches a raw request, and one that near-matches."""
    root = tmp_path_factory.mktemp("reuse-launcher")
    data = root / "longmemeval.json"
    data.write_text(json.dumps(longmemeval_bench.smoke_entries()), encoding="utf-8")
    env = environment(root)
    base = ["--benchmark", "longmemeval", "--dataset", str(data), "--stages", "ingest", "--yes"]
    for name, mode in (("match", None), ("near", "on")):
        out = root / name / "full"
        build([*base, "--out", str(out), "--stores-dir", str(root / "void")], env)
        finish_store(out, consolidation=mode)
    decided = root / "decided"
    build(
        [*base, "--out", str(decided), "--stores-dir", str(root / "near"), "--reuse", "never"], env
    )
    return {
        "data": data,
        "match": root / "match",
        "near": root / "near",
        "decided": decided,
    }


def request(world: dict[str, Path], stores: str = "near", *extra: str) -> list[str]:
    return [
        "--benchmark", "longmemeval", "--dataset", str(world["data"]),
        "--stores-dir", str(world[stores]), "--yes", *extra,
    ]  # fmt: skip


def start(
    tmp_path: Path, run_dir: Path, args: list[str], **extra: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(RUN_QA), str(run_dir), *args],
        env=environment(tmp_path, **extra),
        capture_output=True,
        text=True,
        timeout=240,
        stdin=subprocess.DEVNULL,
    )


def calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "stub.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def stage_calls(tmp_path: Path) -> list[str]:
    return [
        line.split("--stages ")[1].split()[0]
        for line in calls(tmp_path)
        if "--reuse-preflight" not in line
    ]


def preflight_calls(tmp_path: Path) -> list[str]:
    return [line for line in calls(tmp_path) if "--reuse-preflight" in line]


def wait_for_done(run_dir: Path) -> None:
    deadline = time.monotonic() + 120
    while not (run_dir / "DONE").is_file():
        assert time.monotonic() < deadline, "the chain did not finish"
        time.sleep(0.05)


def test_a_request_that_must_refuse_exits_20_at_once_and_starts_nothing(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"

    result = start(tmp_path, run_dir, request(world))

    assert result.returncode == REFUSED_EXIT == 20, result.stderr
    assert "REFUSED: --reuse auto does not build cases" in result.stderr
    final = result.stderr.strip().splitlines()[-1]
    assert final.startswith("== refused by the reuse guard:")
    assert all(way in final for way in ("--reuse never", "--reuse partial", "change the request"))
    assert result.stdout == "" and "started" not in result.stderr
    assert sorted(path.name for path in run_dir.iterdir()) == ["REUSE_REFUSED"]
    assert (run_dir / "REUSE_REFUSED").read_text(encoding="utf-8") == result.stderr
    assert stage_calls(tmp_path) == [] and len(preflight_calls(tmp_path)) == 1


def test_the_preflight_call_has_the_arguments_of_an_ingest_start(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"

    start(tmp_path, run_dir, request(world))

    (line,) = preflight_calls(tmp_path)
    assert line.startswith("-m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset ")
    assert line.endswith(f"--stages ingest --out {run_dir} --resume --reuse-preflight")


@pytest.mark.parametrize("mode", ["never", "partial"])
def test_a_request_with_a_way_out_starts_the_chain(
    tmp_path: Path, world: dict[str, Path], mode: str
) -> None:
    run_dir = tmp_path / "run"

    result = start(tmp_path, run_dir, request(world, "near", "--reuse", mode))
    assert result.returncode == 0, result.stderr
    assert "started in a new session" in result.stdout
    wait_for_done(run_dir)

    assert stage_calls(tmp_path) == STAGES and not (run_dir / "REUSE_REFUSED").exists()


def test_a_request_that_a_store_matches_starts_the_chain(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"

    result = start(tmp_path, run_dir, request(world, "match"))
    assert result.returncode == 0, result.stderr
    wait_for_done(run_dir)

    assert stage_calls(tmp_path) == STAGES and not (run_dir / "REUSE_REFUSED").exists()


def test_a_resume_of_a_decided_run_passes_the_preflight(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"
    shutil.copytree(world["decided"], run_dir)

    result = start(tmp_path, run_dir, request(world))
    assert result.returncode == 0, result.stderr
    wait_for_done(run_dir)

    assert stage_calls(tmp_path) == STAGES and not (run_dir / "REUSE_REFUSED").exists()


def test_a_smoke_start_passes_the_preflight(tmp_path: Path, world: dict[str, Path]) -> None:
    run_dir = tmp_path / "run"

    result = start(tmp_path, run_dir, ["--benchmark", "longmemeval", "--smoke"])
    assert result.returncode == 0, result.stderr
    wait_for_done(run_dir)

    assert stage_calls(tmp_path) == STAGES and len(preflight_calls(tmp_path)) == 1


def test_a_start_that_passes_removes_the_marker_of_an_earlier_refusal(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"
    assert start(tmp_path, run_dir, request(world)).returncode == REFUSED_EXIT
    assert (run_dir / "REUSE_REFUSED").is_file()

    result = start(tmp_path, run_dir, request(world, "near", "--reuse", "never"))

    assert result.returncode == 0, result.stderr
    assert not (run_dir / "REUSE_REFUSED").exists()
    wait_for_done(run_dir)


def test_a_loop_that_ignores_the_exit_code_leaves_one_marker_and_spends_nothing(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"
    loop = 'for _ in 1 2 3; do bash "$@" >/dev/null 2>&1; echo "code=$?"; done'
    result = subprocess.run(
        ["bash", "-c", loop, "loop", str(RUN_QA), str(run_dir), *request(world)],
        env=environment(tmp_path),
        capture_output=True,
        text=True,
        timeout=240,
        stdin=subprocess.DEVNULL,
    )
    assert result.stdout.split() == ["code=20"] * 3
    assert sorted(path.name for path in run_dir.iterdir()) == ["REUSE_REFUSED"]
    assert stage_calls(tmp_path) == [] and len(preflight_calls(tmp_path)) == 3


def test_a_preflight_that_fails_with_another_status_passes_that_status_on(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"

    result = start(tmp_path, run_dir, request(world, "near", "--reuse", "bogus"))

    assert result.returncode == 2 and "invalid choice" in result.stderr
    assert stage_calls(tmp_path) == [] and "started" not in result.stdout
    assert not (run_dir / "REUSE_REFUSED").exists() and not (run_dir / "run_qa.log").exists()


def test_a_detached_chain_does_not_run_the_preflight_again(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"

    result = start(tmp_path, run_dir, request(world), MEMTRUNK_QA_DETACHED="1")

    assert result.returncode == 0, result.stderr
    assert (run_dir / "DONE").is_file() and not (run_dir / "REUSE_REFUSED").exists()
    assert preflight_calls(tmp_path) == [] and stage_calls(tmp_path) == STAGES


def test_a_retrieval_module_start_needs_no_preflight(
    tmp_path: Path, world: dict[str, Path]
) -> None:
    run_dir = tmp_path / "run"

    result = start(tmp_path, run_dir, request(world), MEMTRUNK_QA_MODULE="some.retrieval_bench")

    assert result.returncode == 0, result.stderr
    wait_for_done(run_dir)
    assert preflight_calls(tmp_path) == [] and not (run_dir / "REUSE_REFUSED").exists()


def test_a_stage_that_exits_with_20_writes_the_marker_and_ends_the_chain_with_20(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"

    result = start(
        tmp_path, run_dir, ["--benchmark", "longmemeval"], MEMTRUNK_QA_DETACHED="1",
        QA_STUB_INGEST_EXIT="20",
    )  # fmt: skip

    assert result.returncode == REFUSED_EXIT, result.stderr
    assert "stage ingest refused by the reuse guard" in result.stdout
    assert "--reuse never" in result.stdout and "--reuse partial" in result.stdout
    text = (run_dir / "REUSE_REFUSED").read_text(encoding="utf-8")
    assert "stage ingest was refused by the reuse guard" in text and "--reuse never" in text
    assert stage_calls(tmp_path) == ["ingest"] and not (run_dir / "DONE").exists()
    assert not (run_dir / ".run_qa.lock").exists()
    assert not any(path.name.endswith(".tmp") for path in run_dir.iterdir())


@pytest.mark.parametrize("code", ["1", "2", "3", "19", "21"])
def test_a_stage_that_exits_with_another_status_still_ends_the_chain_with_1(
    tmp_path: Path, code: str
) -> None:
    run_dir = tmp_path / "run"

    result = start(
        tmp_path, run_dir, ["--benchmark", "longmemeval"], MEMTRUNK_QA_DETACHED="1",
        QA_STUB_INGEST_EXIT=code,
    )  # fmt: skip

    assert result.returncode == 1 and "stage ingest failed" in result.stdout
    assert not (run_dir / "REUSE_REFUSED").exists() and stage_calls(tmp_path) == ["ingest"]


def test_the_usage_text_of_the_script_names_the_refusal() -> None:
    head: Any = RUN_QA.read_text(encoding="utf-8").split("set -euo pipefail")[0]
    assert "--reuse-preflight" in head and "status 20" in head and "REUSE_REFUSED" in head


CHECK_CONFIG = """
[reader]
protocol = "anthropic"
base_url = "https://api.example.invalid/v1"
key_file = "{key}"
model = "reader-model"
auth_style = "x-api-key"
max_tokens = 4096

[judge]
model = "judge-model"
max_tokens = 4096
"""


def check_reuse_of_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    world: dict[str, Path],
    stores: str,
    *extra: str,
) -> int:
    for key, value in environment(tmp_path).items():
        monkeypatch.setenv(key, value)
    patched = tmp_path / "patched_qa_bench.py"
    monkeypatch.setattr(
        bench_run,
        "python_module",
        lambda module, *arguments: [sys.executable, str(patched), *arguments],
    )
    monkeypatch.setattr(bench_run, "git_info", lambda *args, **kwargs: ("abc1234", False))
    key = tmp_path / "reader.key"
    key.write_text("not-a-real-key\n", encoding="utf-8")
    key.chmod(0o600)
    config = tmp_path / "llms.toml"
    config.write_text(CHECK_CONFIG.format(key=key), encoding="utf-8")
    return bench_run.main(
        [
            "--benchmark", "longmemeval", "--preset", "raw", "--dataset", str(world["data"]),
            "--config", str(config),
            "--stores-dir", str(world[stores]), "--runs-dir", str(tmp_path / "runs"),
            "--results-dir", str(tmp_path / "results"), "--yes", "--reuse-check", *extra,
        ],
        default_benchmark="longmemeval",
    )  # fmt: skip


def test_the_reuse_check_of_the_shared_runner_refuses_a_near_store_and_writes_nothing(
    tmp_path: Path, world: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    code = check_reuse_of_runner(monkeypatch, tmp_path, world, "near")
    assert code == REFUSED_EXIT
    assert not (tmp_path / "runs").exists() and not (tmp_path / "results").exists()
    assert not list(tmp_path.glob("**/REUSE_REFUSED"))


@pytest.mark.parametrize("mode", ["never", "partial"])
def test_the_reuse_check_of_the_shared_runner_passes_a_request_with_a_way_out(
    tmp_path: Path, world: dict[str, Path], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    code = check_reuse_of_runner(monkeypatch, tmp_path, world, "near", "--reuse", mode)
    assert code == 0
    assert not (tmp_path / "runs").exists() and not (tmp_path / "results").exists()
