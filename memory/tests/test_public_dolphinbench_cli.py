"""The command line, the detached script and the repair commands of the DolphinBench runner.

No test spends money. The script runs with a fake interpreter, the commands run on fake run
directories, and ``run`` never reaches a real launch: the launcher is replaced. The tests that
need a DolphinBench clone skip when ``DOLPHINBENCH_ROOT`` is unset.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import json
import math
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.settings_support import reset_settings_caches
from tests.test_public_dolphinbench_report import ledger_row, make_run

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

import memtrunk_benchmarks  # noqa: E402
from memtrunk_benchmarks.dolphinbench import __main__ as cli  # noqa: E402
from memtrunk_benchmarks.dolphinbench import (  # noqa: E402
    adapter,
    ledger,
    partial,
    partial_run,
    report,
    rundir,
    runs,
    smoke,
)

PACKAGE = Path(memtrunk_benchmarks.__path__[0]) / "dolphinbench"
SCRIPT = PACKAGE / "run_dolphinbench.sh"
KEY = "sk-ant-MARKER-77b1c0de9a4f3e25"
AZURE_KEY = "azure-MARKER-0d4f6a81b2c93e57"
AZURE_ENDPOINT = "https://azure-MARKER.example.invalid"
FILE_SECRET = "file-MARKER-6b3e1f9d02a84c75"
BASE_URL = "http://127.0.0.1:9"
SECRETS = (KEY, AZURE_KEY, AZURE_ENDPOINT, FILE_SECRET)
FAKE_PYTHON = """#!/usr/bin/env bash
case "$*" in
  *check-env*) [ -n "${FAKEPY_REAL:-}" ] && exec "${FAKEPY_REAL}" "$@" ;;
esac
echo "$*" >> "${FAKEPY_LOG}"
echo "pgid=$(ps -o pgid= -p $$ | tr -d ' ') cwd=$(pwd) budget=${MEMTRUNK_DOLPHINBENCH_BUDGET_USD:-}" \
  "filesecret=${FILE_SECRET:+yes} pp=${PYTHONPATH:-}" >> "${FAKEPY_SEEN}"
case "$*" in
  *"${FAKEPY_BLOCK:-@@none@@}"*) touch "${FAKEPY_STARTED}"; exec sleep 60 ;;
esac
case "$*" in
  *"${FAKEPY_FAIL_ON:-@@none@@}"*) echo "boom"; exit 3 ;;
esac
exit 0
"""
MODULE_NAMES = ("__main__", "runs", "report", "rundir", "smoke", "partial_run", "host_probe")
HOST_MODULES = {
    "harness.submission",
    "harness.runner",
    "examples.mcp_connection",
    "examples.offline_adapter",
}


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("MEMTRUNK_DOLPHINBENCH_") or name.startswith("AZURE_OPENAI_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(report, "tree_info", lambda: ("abc1234", False))


def bare_config(base: Path) -> rundir.RunConfig:
    clone, run_dir = base / "clone", base / "run"
    clone.mkdir()
    sources = {"morgan": {"sessions": 2, "tests": 1}}
    (clone / "manifest.json").write_text(json.dumps({"sources": sources}), encoding="utf-8")
    run_dir.mkdir()
    options = {"model": "claude-haiku-5-5", "memory_mode": "hooks", "arm": "memtrunk"}
    config = run_dir / "run.yaml"
    config.write_text(rundir.render_config(clone, run_dir / "output", options), encoding="utf-8")
    return rundir.load_config(config)


@dataclasses.dataclass
class Chain:
    config: rundir.RunConfig
    base: Path
    env: dict[str, str]

    @property
    def stages(self) -> list[str]:
        log = self.base / "fakepy.log"
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    @property
    def seen(self) -> list[dict[str, str]]:
        path = self.base / "fakepy.seen"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        return [
            dict(item.split("=", 1) for item in line.split(" ") if "=" in item) for line in lines
        ]

    def argv(self, grading: str = "partial", *extra: str) -> list[str]:
        out, config = self.config.output, self.config
        return [
            "bash",
            str(SCRIPT),
            *["--output", str(out), "--config", str(config.path), "--clone", str(config.clone)],
            *["--grading", grading, *extra],
        ]

    def start(
        self, grading: str = "partial", *extra: str, **env: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.argv(grading, *extra),
            env=self.env | env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def text(self, name: str) -> str:
        path = self.config.output / name
        return path.read_text(encoding="utf-8") if path.exists() else ""


@pytest.fixture
def chain(tmp_path: Path) -> Chain:
    shim = tmp_path / "fakepy"
    shim.write_text(FAKE_PYTHON, encoding="utf-8")
    shim.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MEMTRUNK_DOLPHINBENCH_")}
    env |= {
        "MEMTRUNK_DOLPHINBENCH_PYTHON": str(shim),
        "MEMTRUNK_DOLPHINBENCH_BUDGET_USD": "2.5",
        "MEMTRUNK_DOLPHINBENCH_API_KEY": KEY,
        "AZURE_OPENAI_API_KEY": AZURE_KEY,
        "FAKEPY_LOG": str(tmp_path / "fakepy.log"),
        "FAKEPY_SEEN": str(tmp_path / "fakepy.seen"),
        "FAKEPY_STARTED": str(tmp_path / "fakepy.started"),
        "MEMTRUNK_DOLPHINBENCH_FOREGROUND": "1",
    }
    return Chain(bare_config(tmp_path), tmp_path, env)


def env_file(base: Path, content: str = f"FILE_SECRET={FILE_SECRET}\n", mode: int = 0o600) -> Path:
    path = base / "secrets.env"
    path.write_text(content, encoding="utf-8")
    path.chmod(mode)
    return path


def wait_for(condition: Callable[[], bool], seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition did not hold in time"
        time.sleep(0.05)


def test_the_chain_runs_the_partial_stages_in_order_and_ends_with_done(chain: Chain) -> None:
    result = chain.start("partial", "--env-file", str(env_file(chain.base)))
    assert result.returncode == 0, result.stdout + result.stderr
    out = chain.config.output
    clone, config = chain.config.clone, chain.config.path
    assert chain.stages == [
        f"-m memtrunk_benchmarks.dolphinbench check-env --grading partial --record {out}/env.json",
        f"-m harness.runner ingest --config {config} --confirm-paid-calls",
        f"-m memtrunk_benchmarks.dolphinbench.partial_run {config}",
    ]
    assert sorted(p.name for p in out.iterdir() if p.name.startswith(".stage-")) == [
        ".stage-evaluate-partial.done",
        ".stage-ingest.done",
    ]
    assert (out / "DONE").exists() and not (out / ".run.lock").exists()
    state = json.loads(chain.text("state.json"))
    assert state["status"] == "done" and state["grading"] == "partial"
    assert state["budget_usd"] == 2.5 and state["schema"] == 1
    assert "== done" in chain.text("run.log") and "stage evaluate" in chain.text("run.log")
    for seen in chain.seen:
        assert Path(seen["cwd"]).resolve() == out.resolve()
        assert seen["budget"] == "2.5" and seen["filesecret"] == "yes"
        assert seen["pp"].split(os.pathsep)[0] == str(clone)


def test_the_judged_chain_uses_the_official_stages_and_its_own_markers(chain: Chain) -> None:
    out, config = chain.config.output, chain.config.path
    out.mkdir()
    (out / ".stage-evaluate-partial.done").touch()
    result = chain.start("judged")
    assert result.returncode == 0, result.stdout + result.stderr
    assert chain.stages[1:] == [
        f"-m harness.runner ingest --config {config} --confirm-paid-calls",
        f"-m harness.runner evaluate --config {config} --confirm-paid-calls",
        f"-m harness.runner package --config {config}",
    ]
    assert (out / ".stage-evaluate-judged.done").exists() and (out / ".stage-package.done").exists()
    assert json.loads(chain.text("state.json"))["grading"] == "judged"


def test_no_secret_reaches_the_log_the_state_or_an_argument_vector(chain: Chain) -> None:
    result = chain.start("judged", "--env-file", str(env_file(chain.base)))
    assert result.returncode == 0
    assert FILE_SECRET not in " ".join(
        chain.argv("judged", "--env-file", str(env_file(chain.base)))
    )
    blobs = [chain.text("run.log"), chain.text("state.json"), "\n".join(chain.stages)]
    for blob in [*blobs, result.stdout, result.stderr, (chain.base / "fakepy.seen").read_text()]:
        assert not any(secret in blob for secret in SECRETS)
    assert all(seen["filesecret"] == "yes" for seen in chain.seen)


def test_a_stage_with_a_marker_is_skipped(chain: Chain) -> None:
    chain.config.output.mkdir()
    (chain.config.output / ".stage-ingest.done").touch()
    assert chain.start().returncode == 0
    assert not any("harness.runner ingest" in line for line in chain.stages)
    assert "stage ingest skipped" in chain.text("run.log")
    assert any("partial_run" in line for line in chain.stages)


def test_a_failing_stage_stops_the_chain_and_a_second_start_resumes_it(chain: Chain) -> None:
    result = chain.start(FAKEPY_FAIL_ON="harness.runner ingest")
    out = chain.config.output
    assert result.returncode == 1
    assert "stage ingest failed: run the same command again to resume" in chain.text("run.log")
    assert not any("partial_run" in line for line in chain.stages)
    state = json.loads(chain.text("state.json"))
    assert (state["status"], state["stage"]) == ("failed", "ingest")
    assert not (out / "DONE").exists() and not (out / ".run.lock").exists()
    assert not (out / ".stage-ingest.done").exists()
    assert chain.start().returncode == 0 and (out / "DONE").exists()
    assert json.loads(chain.text("state.json"))["status"] == "done"


def test_a_failed_check_of_the_environment_stops_the_chain_before_any_paid_stage(
    chain: Chain,
) -> None:
    result = chain.start(FAKEPY_FAIL_ON="check-env")
    assert result.returncode == 1
    assert chain.stages == [chain.stages[0]] and "check-env" in chain.stages[0]
    assert json.loads(chain.text("state.json"))["stage"] == "preflight"


def test_a_start_detaches_into_its_own_session_and_the_chain_finishes(chain: Chain) -> None:
    env = {k: v for k, v in chain.env.items() if k != "MEMTRUNK_DOLPHINBENCH_FOREGROUND"}
    result = subprocess.run(
        chain.argv(), env=env, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0 and "started in a new session" in result.stdout
    wait_for(lambda: (chain.config.output / "DONE").exists())
    pgids = {seen["pgid"] for seen in chain.seen}
    assert len(pgids) == 1 and pgids != {str(os.getpgid(0))}
    assert int(json.loads(chain.text("state.json"))["pid"]) == int(pgids.pop())
    assert "== done" in chain.text("run.log")


def test_a_second_start_is_refused_while_a_live_chain_holds_the_lock(chain: Chain) -> None:
    out = chain.config.output
    out.mkdir()
    holder = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=-1)
    (out / ".run.lock").symlink_to(str(holder.pid))
    env = {k: v for k, v in chain.env.items() if k != "MEMTRUNK_DOLPHINBENCH_FOREGROUND"}
    try:
        result = subprocess.run(
            chain.argv(), env=env, capture_output=True, text=True, timeout=60, check=False
        )
    finally:
        holder.communicate(timeout=30)
    assert result.returncode == 1 and "holds this run directory" in result.stderr
    assert f"process {holder.pid}" in result.stderr and "started" not in result.stdout
    assert chain.stages == [] and not (out / "run.log").exists()
    assert os.readlink(out / ".run.lock") == str(holder.pid)


def test_a_chain_that_loses_the_lock_race_does_not_run_any_stage(chain: Chain) -> None:
    out = chain.config.output
    out.mkdir()
    holder = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=-1)
    (out / ".run.lock").symlink_to(str(holder.pid))
    try:
        result = chain.start()
    finally:
        holder.communicate(timeout=30)
    assert result.returncode == 1 and chain.stages == []


def test_a_stale_lock_is_taken_over(chain: Chain) -> None:
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    chain.config.output.mkdir()
    (chain.config.output / ".run.lock").symlink_to(str(finished.pid))
    assert chain.start().returncode == 0
    assert (chain.config.output / "DONE").exists()


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o400, 0o666])
def test_an_env_file_with_a_mode_other_than_0600_is_refused(chain: Chain, mode: int) -> None:
    result = chain.start("partial", "--env-file", str(env_file(chain.base, mode=mode)))
    assert result.returncode == 2 and "mode 0600" in result.stderr
    assert chain.stages == [] and not chain.config.output.exists()
    assert FILE_SECRET not in result.stdout + result.stderr


def test_a_syntax_error_in_the_env_file_never_echoes_its_content(chain: Chain) -> None:
    broken = env_file(chain.base, f"GOOD=1\nBAD LINE {FILE_SECRET} ( \n")
    result = chain.start("partial", "--env-file", str(broken))
    assert result.returncode == 1
    log = chain.text("run.log")
    assert (
        "env file cannot be read" in log and FILE_SECRET not in log + result.stdout + result.stderr
    )
    assert chain.stages == []


@pytest.mark.parametrize("budget", ["", "abc", "0", "0.0", "-1", "05", ".5", "1e3"])
def test_the_script_refuses_a_missing_or_invalid_ceiling(chain: Chain, budget: str) -> None:
    result = chain.start(MEMTRUNK_DOLPHINBENCH_BUDGET_USD=budget)
    assert result.returncode == 2 and "MEMTRUNK_DOLPHINBENCH_BUDGET_USD" in result.stderr
    assert chain.stages == [] and not chain.config.output.exists()


def test_the_script_refuses_unknown_arguments_and_a_wrong_grading(chain: Chain) -> None:
    bad = subprocess.run(
        ["bash", str(SCRIPT), "--bogus", "x"],
        env=chain.env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2 and "usage:" in bad.stderr
    assert chain.start("both").returncode == 2 and chain.stages == []


def test_a_stop_sends_sigterm_to_the_chain_and_a_start_resumes(chain: Chain) -> None:
    block = {"FAKEPY_BLOCK": "harness.runner ingest"}
    process = subprocess.Popen(
        chain.argv(), env=chain.env | block, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        wait_for(lambda: (chain.base / "fakepy.started").exists())
        assert runs.lock_holder(chain.config.output) == process.pid
        result = runs.stop(chain.config, wait=30.0, poll=0.05)
        assert result["stopped"] is True and result["holder"] == process.pid
        assert process.wait(timeout=30) == 143
    finally:
        process.kill()
        process.wait()
    state = json.loads(chain.text("state.json"))
    assert (state["status"], state["stage"]) == ("stopped", "ingest")
    assert "stopped by a signal during stage ingest" in chain.text("run.log")
    assert not (chain.config.output / "DONE").exists()
    assert not (chain.config.output / ".run.lock").exists()
    assert chain.start().returncode == 0 and (chain.config.output / "DONE").exists()


def test_a_stop_that_leaves_a_marker_says_to_reconcile_before_the_next_start(
    chain: Chain,
) -> None:
    block = {"FAKEPY_BLOCK": "harness.runner ingest"}
    process = subprocess.Popen(
        chain.argv(), env=chain.env | block, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        wait_for(lambda: (chain.base / "fakepy.started").exists())
        marker = chain.config.output / "ingestion" / "morgan" / "000001.inflight"
        marker.parent.mkdir(parents=True)
        marker.write_text("{}", encoding="utf-8")
        result = runs.stop(chain.config, wait=30.0, poll=0.05)
    finally:
        process.kill()
        process.wait()
    assert result["stopped"] is True
    assert "1 interaction(s) cut off" in result["message"]
    assert "reconcile --clear-interrupted" in result["message"]
    assert "Run the same command again to resume" not in result["message"]


def test_stop_without_a_chain_says_so_and_never_uses_sigkill(
    chain: Chain, capsys: pytest.CaptureFixture[str]
) -> None:
    assert runs.stop(chain.config)["holder"] is None
    assert cli.main(["stop", "--config", str(chain.config.path)]) == 0
    assert "no chain holds this run directory" in capsys.readouterr().out
    tree = ast.parse((PACKAGE / "runs.py").read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Attribute) and n.attr == "SIGKILL" for n in ast.walk(tree))
    assert "kill -9" not in SCRIPT.read_text(encoding="utf-8")


def test_stop_reports_a_chain_that_does_not_end_in_time(chain: Chain) -> None:
    chain.config.output.mkdir()
    ignoring = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, sys; signal.signal(15, lambda *a: None); sys.stdin.read()",
        ],
        stdin=-1,
    )
    (chain.config.output / ".run.lock").symlink_to(str(ignoring.pid))
    try:
        time.sleep(0.5)
        result = runs.stop(chain.config, wait=0.3, poll=0.05)
        assert result["stopped"] is False and "SIGKILL is never sent" in result["message"]
        assert ignoring.poll() is None
    finally:
        ignoring.kill()
        ignoring.wait()


def test_the_script_is_valid_bash_and_never_turns_tracing_on() -> None:
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0
    text = SCRIPT.read_text(encoding="utf-8")
    assert "set +x" in text and "set -x" not in text and "bash -c" not in text


@dataclasses.dataclass
class Launch:
    calls: list[tuple[list[str], dict[str, str]]]


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch) -> Launch:
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake(arguments: Sequence[str], env: Mapping[str, str]) -> int:
        calls.append((list(arguments), dict(env)))
        return 0

    monkeypatch.setattr(runs, "_launch", fake)
    return Launch(calls)


@pytest.fixture
def ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_BASE_URL", BASE_URL)
    monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_API_KEY", KEY)


def run_args(config: rundir.RunConfig, *extra: str) -> list[str]:
    return ["run", "--config", str(config.path), *extra]


@pytest.mark.parametrize(
    "extra",
    [
        ["--yes"],
        ["--yes", "--budget-usd", "0"],
        ["--yes", "--budget-usd", "-3"],
        ["--yes", "--budget-usd", "nan"],
        ["--yes", "--budget-usd", "inf"],
        ["--budget-usd", "5"],
        [],
    ],
)
def test_run_refuses_without_a_ceiling_or_without_yes_and_starts_nothing(
    tmp_path: Path,
    launch: Launch,
    ready: None,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
) -> None:
    config = bare_config(tmp_path)
    assert cli.main(run_args(config, *extra)) == 2
    assert launch.calls == [] and not config.output.exists()
    assert "error:" in capsys.readouterr().err


def test_run_starts_the_script_with_the_ceiling_in_the_environment_only(
    tmp_path: Path, launch: Launch, ready: None, capsys: pytest.CaptureFixture[str]
) -> None:
    config = bare_config(tmp_path)
    assert cli.main(run_args(config, "--budget-usd", "5", "--yes")) == 0
    [(arguments, env)] = launch.calls
    assert arguments == [
        *["--output", str(config.output), "--config", str(config.path)],
        *["--clone", str(config.clone), "--grading", "partial"],
    ]
    assert env["MEMTRUNK_DOLPHINBENCH_BUDGET_USD"] == "5"
    assert env["MEMTRUNK_DOLPHINBENCH_PYTHON"] == sys.executable
    assert "MEMTRUNK_DOLPHINBENCH_FOREGROUND" not in env
    assert not any(secret in " ".join(arguments) for secret in SECRETS)
    printed = capsys.readouterr().out
    assert "grading mode: partial" in printed and "PARTIAL RESULT" in printed
    assert KEY not in printed and BASE_URL not in printed


def test_run_resolves_judged_from_the_two_azure_names(
    tmp_path: Path, launch: Launch, ready: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = bare_config(tmp_path)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", AZURE_ENDPOINT)
    assert runs.resolve_grading("auto", os.environ) == "partial"
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", AZURE_KEY)
    assert cli.main(run_args(config, "--budget-usd", "0.5", "--yes", "--foreground")) == 0
    arguments, env = launch.calls[0]
    assert arguments[-1] == "judged" and env["MEMTRUNK_DOLPHINBENCH_BUDGET_USD"] == "0.5"
    assert env["MEMTRUNK_DOLPHINBENCH_FOREGROUND"] == "1"
    assert cli.main(run_args(config, "--budget-usd", "1", "--yes", "--grading", "partial")) == 0
    assert launch.calls[1][0][-1] == "partial"


def test_judged_grading_needs_both_azure_names(
    tmp_path: Path, launch: Launch, ready: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = bare_config(tmp_path)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", AZURE_KEY)
    assert cli.main(run_args(config, "--budget-usd", "5", "--yes", "--grading", "judged")) == 2
    assert launch.calls == []


def test_run_refuses_an_environment_that_is_not_ready(
    tmp_path: Path, launch: Launch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = bare_config(tmp_path)
    assert cli.main(run_args(config, "--budget-usd", "5", "--yes")) == 2
    error = capsys.readouterr().err
    assert "MEMTRUNK_DOLPHINBENCH_BASE_URL" in error and "MEMTRUNK_DOLPHINBENCH_API_KEY" in error
    assert launch.calls == []


def test_run_with_an_env_file_needs_a_grading_and_mode_0600_and_never_reads_it(
    tmp_path: Path, launch: Launch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = bare_config(tmp_path)
    file = env_file(tmp_path)
    base = run_args(config, "--budget-usd", "5", "--yes", "--env-file", str(file))
    assert cli.main(base) == 2 and launch.calls == []
    assert "give --grading" in capsys.readouterr().err
    file.chmod(0o644)
    assert cli.main([*base, "--grading", "partial"]) == 2 and launch.calls == []
    file.chmod(0o600)
    assert cli.main([*base, "--grading", "partial"]) == 0
    arguments, _ = launch.calls[0]
    assert arguments[-2:] == ["--env-file", str(file)]
    assert FILE_SECRET not in capsys.readouterr().out + " ".join(arguments)


def test_the_ceiling_text_is_a_plain_decimal_that_the_script_accepts() -> None:
    assert runs._budget_text(5.0) == "5" and runs._budget_text(250.0) == "250"
    assert runs._budget_text(0.5) == "0.5" and runs._budget_text(1e-05) == "0.00001"
    for bad in (None, 0.0, -1.0, math.nan, math.inf):
        with pytest.raises(rundir.RunError):
            runs._budget_text(bad)


def test_init_writes_run_yaml_with_exactly_the_four_keys_and_refuses_to_replace_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("init opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    clone = bare_config(tmp_path).clone
    run_dir = tmp_path / "new" / "deep"
    path = runs.init(clone, run_dir, model="claude-haiku-5-5", memory_mode="raw", arm="memtrunk")
    parsed = rundir.parse_config(path.read_text(encoding="utf-8"))
    assert list(parsed) == ["release", "output", "adapter", "options"]
    assert parsed["release"] == str(clone) and parsed["output"] == str(run_dir.resolve() / "output")
    assert parsed["adapter"] == "memtrunk_benchmarks.dolphinbench.adapter:MemTrunkHarness"
    assert parsed["options"] == {
        "model": "claude-haiku-5-5",
        "memory_mode": "raw",
        "arm": "memtrunk",
    }
    assert rundir.load_config(path).options == parsed["options"]
    before = path.read_text(encoding="utf-8")
    with pytest.raises(rundir.RunError, match="will not replace"):
        runs.init(clone, run_dir, model="claude-haiku-5-5", memory_mode="hooks", arm="memtrunk")
    assert path.read_text(encoding="utf-8") == before


def test_init_refuses_bad_options_and_a_folder_that_is_not_a_clone(tmp_path: Path) -> None:
    clone = bare_config(tmp_path).clone
    good = {"model": "claude-haiku-5-5", "memory_mode": "hooks", "arm": "memtrunk"}
    for bad, text in (
        ({"arm": "control"}, "control arm is not implemented"),
        ({"model": "gpt-x"}, "price table"),
        ({"memory_mode": "magic"}, "memory_mode"),
    ):
        with pytest.raises(rundir.RunError, match=text):
            runs.init(clone, tmp_path / "x", **good | bad)
    assert not (tmp_path / "x").exists()
    with pytest.raises(rundir.RunError, match="not a DolphinBench clone"):
        runs.init(tmp_path, tmp_path / "y", **good)


def test_the_cli_init_prints_the_next_command_and_rejects_an_unknown_arm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clone = bare_config(tmp_path).clone
    assert cli.main(["init", "--dolphinbench", str(clone), "--run-dir", str(tmp_path / "r")]) == 0
    assert "next: python -m memtrunk_benchmarks.dolphinbench check" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stopped:
        cli.main(
            [
                "init",
                "--dolphinbench",
                str(clone),
                "--run-dir",
                str(tmp_path / "s"),
                "--arm",
                "control",
            ]
        )
    assert stopped.value.code == 2


def test_the_config_reader_takes_the_flat_form_and_rejects_everything_else(tmp_path: Path) -> None:
    text = '# note\nrelease: ../clone\noutput: out\nadapter: m:C\noptions:\n  model: "claude-haiku-5-5"\n  max_turns: 7\n'
    assert rundir.parse_config(text) == {
        "release": "../clone",
        "output": "out",
        "adapter": "m:C",
        "options": {"model": "claude-haiku-5-5", "max_turns": 7},
    }
    assert rundir.parse_config("options: {}\n") == {"options": {}}
    for bad in ("not a pair\n", "  indented: 1\n", "a b: 1\n"):
        with pytest.raises(rundir.RunError):
            rundir.parse_config(bad)
    path = tmp_path / "run.yaml"
    path.write_text("release: x\n", encoding="utf-8")
    with pytest.raises(rundir.RunError, match="exactly these keys"):
        rundir.load_config(path)
    path.write_text("release: 1\noutput: o\nadapter: a\noptions: {}\n", encoding="utf-8")
    with pytest.raises(rundir.RunError, match="must be strings"):
        rundir.load_config(path)
    with pytest.raises(rundir.RunError, match="cannot be read"):
        rundir.load_config(tmp_path / "missing.yaml")


def test_check_env_reports_names_and_never_a_value(tmp_path: Path) -> None:
    env = {"MEMTRUNK_DOLPHINBENCH_BASE_URL": BASE_URL, "MEMTRUNK_DOLPHINBENCH_API_KEY": KEY}
    record = tmp_path / "env.json"
    problems, names = runs.check_env(
        "partial", env | {"MEMTRUNK_DOLPHINBENCH_BUDGET_USD": "3"}, record=record
    )
    assert problems == [] and names["MEMTRUNK_DOLPHINBENCH_API_KEY"] is True
    assert names["AZURE_OPENAI_API_KEY"] is False
    saved = json.loads(record.read_text(encoding="utf-8"))
    assert saved["names"] == names and saved["grading"] == "partial"
    assert KEY not in record.read_text(encoding="utf-8") and BASE_URL not in record.read_text()
    problems, _ = runs.check_env("judged", env, record=None)
    assert any("AZURE_OPENAI_ENDPOINT" in p for p in problems)
    assert any("BUDGET_USD" in p for p in problems)
    assert not any(KEY in p for p in problems)


def test_check_env_refuses_a_key_file_with_a_wide_mode(tmp_path: Path) -> None:
    key_file = tmp_path / "key"
    key_file.write_text(KEY, encoding="utf-8")
    key_file.chmod(0o644)
    env = {
        "MEMTRUNK_DOLPHINBENCH_BASE_URL": BASE_URL,
        "MEMTRUNK_DOLPHINBENCH_API_KEY_FILE": str(key_file),
    }
    problems, names = runs.check_env("partial", env | {"MEMTRUNK_DOLPHINBENCH_BUDGET_USD": "1"})
    assert problems and not any(KEY in p for p in problems)
    key_file.chmod(0o600)
    assert runs.check_env("partial", env | {"MEMTRUNK_DOLPHINBENCH_BUDGET_USD": "1"})[0] == []
    assert names["MEMTRUNK_DOLPHINBENCH_API_KEY_FILE"] is True


def test_the_cli_check_env_exits_1_with_problems_on_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["check-env", "--grading", "partial"]) == 1
    captured = capsys.readouterr()
    assert "problem:" in captured.err and "MEMTRUNK_DOLPHINBENCH_BASE_URL: no" in captured.out
    monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_BASE_URL", BASE_URL)
    monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_API_KEY", KEY)
    monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_BUDGET_USD", "1")
    assert cli.main(["check-env", "--grading", "partial"]) == 0
    assert KEY not in capsys.readouterr().out


PREPARED = {"model_calls": 0, "reference": "MemTrunk with claude-haiku-5-5"}
PROBE = {
    "model_calls": 0,
    "personas": {
        "morgan": {
            "tool_count": 2,
            "tool_bytes": 3_000,
            "sessions": 10,
            "tests": 2,
            "session_chars": 1_000,
            "test_chars": 100,
            "test_tool_bytes": [3_000, 3_000],
        },
        "alex": {
            "tool_count": 1,
            "tool_bytes": 2_000,
            "sessions": 10,
            "tests": 2,
            "session_chars": 1_000,
            "test_chars": 100,
            "test_tool_bytes": [2_000, 2_000],
        },
    },
}


@pytest.fixture
def offline_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runs, "prepare", lambda config: PREPARED)
    monkeypatch.setattr(report, "probe_release", lambda clone, *, cwd: PROBE)


def test_check_reports_the_grading_mode_the_names_and_the_sizes(
    tmp_path: Path,
    offline_host: None,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = bare_config(tmp_path)
    assert cli.main(["check", "--config", str(config.path)]) == 0
    text = capsys.readouterr().out
    assert "prepare: ok, model_calls 0" in text and "grading mode: partial" in text
    assert "PARTIAL RESULT" in text and "AZURE_OPENAI_API_KEY: no" in text
    assert "morgan: 2 tools, 3,000 bytes" in text and "ESTIMATE ingestion.json" in text
    assert "ready to run: no" in text
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", AZURE_ENDPOINT)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", AZURE_KEY)
    data = runs.check(config)
    assert data["grading"] == "judged" and "judge will grade" in data["grading_sentence"]
    judged = runs.format_check(data)
    assert "grading mode: judged" in judged and "AZURE_OPENAI_API_KEY: yes" in judged
    assert not any(secret in judged for secret in SECRETS)


def test_check_removes_the_run_json_that_it_made_and_keeps_an_existing_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = bare_config(tmp_path)

    def prepare(config: rundir.RunConfig) -> dict[str, Any]:
        config.output.mkdir(exist_ok=True)
        config.file("run.json").write_text("{}", encoding="utf-8")
        return PREPARED

    monkeypatch.setattr(runs, "prepare", prepare)
    monkeypatch.setattr(report, "probe_release", lambda clone, *, cwd: PROBE)
    runs.check(config)
    assert not config.file("run.json").exists()
    config.file("run.json").write_text('{"kept": true}', encoding="utf-8")
    runs.check(config)
    assert config.file("run.json").read_text(encoding="utf-8") == "{}"


def test_check_warns_when_the_package_projection_passes_400_mib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "prepare", lambda config: PREPARED)
    big = json.loads(json.dumps(PROBE))
    big["personas"]["alex"] |= {"sessions": 400_000, "tool_bytes": 20_000}
    monkeypatch.setattr(report, "probe_release", lambda clone, *, cwd: big)
    data = runs.check(bare_config(tmp_path))
    assert data["warnings"] and "ingestion.json" in data["warnings"][0]
    assert "WARNING" in runs.format_check(data)


def test_check_stops_when_prepare_does_not_report_zero_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Done:
        returncode, stdout, stderr = 0, json.dumps({"model_calls": 3}), ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(rundir.RunError, match="model_calls 0"):
        runs.prepare(bare_config(tmp_path))


def add_markers(config: rundir.RunConfig) -> None:
    for relative in ("ingestion/morgan/000099.inflight", "tests/alex/001.inflight"):
        marker = config.output / relative
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()


def make_store(config: rundir.RunConfig, persona: str, sessions: Sequence[str]) -> None:
    store = config.output / "memtrunk" / "stores" / persona / "benchmark.db"
    store.parent.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(store)) as database:
        database.execute("CREATE TABLE memory_capture_turn (id INTEGER, sessionId TEXT)")
        database.executemany(
            "INSERT INTO memory_capture_turn VALUES (1, ?)", [(s,) for s in sessions]
        )
        database.commit()


def worst_case(model: str, prompt: int) -> int:
    return ledger.worst_case_nano(model, prompt, runs.MAX_TOKENS)


def test_clear_interrupted_adds_one_worst_case_row_for_each_marker_and_removes_it(
    tmp_path: Path,
) -> None:
    config = make_run(tmp_path)
    add_markers(config)
    marker = config.output / "ingestion/riley/000001.inflight"
    marker.parent.mkdir(parents=True)
    marker.touch()
    before = ledger.read_rows(config.ledger)
    listed = runs.reconcile(config)
    assert [(f["phase"], f["persona"], f["interaction"]) for f in listed] == [
        ("ingestion", "morgan", "000099"),
        ("ingestion", "riley", "000001"),
        ("tests", "alex", "001"),
    ]
    assert all(not item["cleared"] for item in listed) and len(
        ledger.read_rows(config.ledger)
    ) == len(before)
    cleared = runs.reconcile(config, clear_interrupted=True)
    assert [item["cleared"] for item in cleared] == [True, True, True]
    assert not list(config.output.glob("*/*/*.inflight"))
    added = ledger.read_rows(config.ledger)[len(before) :]
    assert [(r["persona"], r["interaction"]) for r in added] == [
        ("morgan", "000099"),
        ("riley", "000001"),
        ("alex", "001"),
    ]
    for row in added:
        assert (row["basis"], row["error"], row["role"], row["status"]) == (
            "worst_case",
            "interrupted",
            "agent",
            None,
        )
        assert row["model"] == "claude-haiku-5-5"
    assert [r["attempt"] for r in added] == [1, 1, 2]
    long_tier = worst_case("claude-haiku-5-5", 100_001)
    assert [r["cost_nano"] for r in added] == [long_tier] * 3
    assert cleared[0]["added_usd"] == pytest.approx(long_tier / 1e9)
    assert long_tier / 1e9 == pytest.approx(0.0727, abs=0.0001)
    assert runs.reconcile(config, clear_interrupted=True) == []
    assert len(ledger.read_rows(config.ledger)) == len(before) + 3


def test_every_cleared_marker_costs_at_least_a_full_long_tier_call_whatever_the_ledger_holds(
    tmp_path: Path,
) -> None:
    config = make_run(tmp_path)
    rows = ledger.read_rows(config.ledger)
    big = ledger_row("ingestion", "morgan", "000001", 1) | {
        "input": 9_000,
        "cache_read": 80_000,
        "cache_write": 10_000,
    }
    assert big["input"] + big["cache_read"] + big["cache_write"] == 99_000
    config.ledger.write_text("".join(json.dumps(r) + "\n" for r in [*rows, big]), encoding="utf-8")
    marker = config.output / "ingestion/morgan/000050.inflight"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    runs.reconcile(config, clear_interrupted=True)
    cost = ledger.read_rows(config.ledger)[-1]["cost_nano"]
    model, full_reply = "claude-haiku-5-5", runs.MAX_TOKENS
    for call in (
        ledger.Buckets(input=100_001, output=full_reply),
        ledger.Buckets(input=0, cache_read=100_001, output=full_reply),
        ledger.Buckets(input=0, cache_write=100_001, output=full_reply),
    ):
        assert cost >= ledger.cost_nano(model, call)
    assert cost == worst_case(model, 100_001)
    assert cost > worst_case(model, 99_000) * 4


def live_process() -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=-1)


LEDGER_HOLDER = (
    "import fcntl, sys\n"
    "stream = open(sys.argv[1], 'a')\n"
    "fcntl.flock(stream, fcntl.LOCK_EX)\n"
    "print('ready', flush=True)\n"
    "sys.stdin.read()\n"
)


@contextlib.contextmanager
def ledger_held(path: Path) -> Any:
    holder = subprocess.Popen(
        [sys.executable, "-c", LEDGER_HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "ready"
        yield holder
    finally:
        holder.communicate(timeout=30)


def test_clear_interrupted_refuses_while_a_chain_is_live_and_changes_nothing(
    tmp_path: Path,
) -> None:
    config = make_run(tmp_path)
    add_markers(config)
    before = config.ledger.read_bytes()
    chain_process = live_process()
    (config.output / ".run.lock").symlink_to(str(chain_process.pid))
    try:
        with pytest.raises(rundir.RunError, match="a chain is running"):
            runs.reconcile(config, clear_interrupted=True)
    finally:
        chain_process.communicate(timeout=30)
    assert len(list(config.output.glob("*/*/*.inflight"))) == 2
    assert config.ledger.read_bytes() == before


def test_clear_interrupted_refuses_while_another_process_holds_the_ledger(
    tmp_path: Path,
) -> None:
    config = make_run(tmp_path)
    add_markers(config)
    before = config.ledger.read_bytes()
    with ledger_held(config.ledger), pytest.raises(rundir.RunError, match="holds the ledger"):
        runs.reconcile(config, clear_interrupted=True)
    assert len(list(config.output.glob("*/*/*.inflight"))) == 2
    assert config.ledger.read_bytes() == before
    assert len(runs.reconcile(config)) == 2


def test_the_interrupted_rows_count_in_the_adapter_total(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    add_markers(config)
    harness = adapter.MemTrunkHarness({}, config.output, host=smoke.HOST)
    try:
        ingestion, tests = harness.total_cost_usd("ingestion"), harness.total_cost_usd("tests")
        runs.reconcile(config, clear_interrupted=True)
        extra = worst_case("claude-haiku-5-5", 100_001) / 1e9
        assert harness.total_cost_usd("ingestion") == pytest.approx(ingestion + extra)
        assert harness.total_cost_usd("tests") == pytest.approx(tests + extra)
    finally:
        harness.close()


def test_append_worst_case_locks_fsyncs_counts_attempts_and_refuses_a_damaged_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ledger.jsonl"
    ids = ledger.CallIds("tests", "morgan", "007")
    synced: list[int] = []
    real_fsync = os.fsync
    monkeypatch.setattr(
        os, "fsync", lambda descriptor: (synced.append(descriptor), real_fsync(descriptor))
    )
    first = ledger.append_worst_case(
        path, ids, model="claude-haiku-5-5", prompt_tokens=50, max_tokens=10
    )
    second = ledger.append_worst_case(
        path, ids, model="claude-haiku-5-5", prompt_tokens=50, max_tokens=10
    )
    assert (first["attempt"], second["attempt"]) == (1, 2) and len(synced) == 2
    assert first["cost_nano"] == ledger.worst_case_nano("claude-haiku-5-5", 50, 10)
    with ledger.Ledger(path, ceiling_usd=1.0) as book:
        assert book.total_cost_usd("tests") == pytest.approx(2 * first["cost_nano"] / 1e9)
    with ledger_held(path), pytest.raises(ledger.LedgerError, match="another process"):
        ledger.append_worst_case(path, ids, model="claude-haiku-5-5", prompt_tokens=1, max_tokens=1)
    path.write_bytes(path.read_bytes() + b"{")
    with pytest.raises(ledger.LedgerError):
        ledger.append_worst_case(path, ids, model="claude-haiku-5-5", prompt_tokens=1, max_tokens=1)
    with pytest.raises(ledger.UnknownModel):
        ledger.append_worst_case(path, ids, model="no-such", prompt_tokens=1, max_tokens=1)


def test_the_reconcile_text_states_the_true_premise(tmp_path: Path) -> None:
    text = runs.format_reconcile(runs.reconcile(make_run(tmp_path)))
    assert "No response was recorded for it. A request may have been sent and billed." in text
    assert "--clear-interrupted adds one worst-case row" in text
    assert "each test starts from a fresh state" in text and "A replay costs again." in text
    assert "no request left" not in text and "clear-safe" not in text
    assert "long-tier worst case" in text and "largest prompt" not in text
    assert "It is never lower" not in text and "A longer prompt would cost more." in text
    assert "about 0.0728 USD" in " ".join(text.split())


def test_reconcile_shows_the_captured_turns_of_hooks_mode_only_for_ingestion(
    tmp_path: Path,
) -> None:
    config = make_run(tmp_path)
    add_markers(config)
    marker = config.output / "ingestion/morgan/000001.inflight"
    marker.touch()
    make_store(config, "morgan", ["ingestion-morgan-000001", "ingestion-morgan-000001"])
    by_id = {item["interaction"]: item for item in runs.reconcile(config)}
    assert by_id["000001"]["captured_turns"] == 2 and by_id["000099"]["captured_turns"] == 0
    assert by_id["001"]["captured_turns"] is None
    raw = dataclasses.replace(config, options=config.options | {"memory_mode": "raw"})
    assert all(item["captured_turns"] is None for item in runs.reconcile(raw))
    text = runs.format_reconcile(runs.reconcile(config))
    assert "2 captured turns in the store" in text and "A replay is safe for ingestion" in text
    assert "idempotent by its turn id" in text and "A replay costs again" in text


def test_reconcile_through_the_cli_keeps_a_marker_unless_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = make_run(tmp_path)
    add_markers(config)
    assert cli.main(["reconcile", "--config", str(config.path)]) == 0
    assert (config.output / "ingestion/morgan/000099.inflight").exists()
    assert "markers of uncertain interactions: 2" in capsys.readouterr().out
    assert cli.main(["reconcile", "--config", str(config.path), "--clear-interrupted"]) == 0
    assert "marker removed, worst-case row added" in capsys.readouterr().out
    assert not (config.output / "ingestion/morgan/000099.inflight").exists()
    with pytest.raises(SystemExit):
        cli.main(["reconcile", "--config", str(config.path), "--clear-safe"])


def second_ledger(path: Path, nano: int) -> Path:
    path.write_text(json.dumps(ledger_row("tests", "morgan", "001", nano)) + "\n", encoding="utf-8")
    return path


def test_reconcile_compares_a_second_ledger_and_reports_pass_and_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = make_run(tmp_path)
    total = sum(r["cost_nano"] for r in ledger.read_rows(config.ledger))
    same = second_ledger(tmp_path / "same.jsonl", total)
    args = ["reconcile", "--config", str(config.path), "--forwarder-ledger", str(same)]
    assert cli.main([*args, "--tolerance-usd", "0.000001"]) == 0
    output = capsys.readouterr().out
    assert output.rstrip().endswith("PASS") and "difference: +0.000000 USD" in output
    other = second_ledger(tmp_path / "other.jsonl", total + 5_000_000)
    args = ["reconcile", "--config", str(config.path), "--forwarder-ledger", str(other)]
    assert cli.main([*args, "--tolerance-usd", "0.001"]) == 1
    assert capsys.readouterr().out.rstrip().endswith("FAIL")
    assert cli.main([*args, "--tolerance-usd", "0.1"]) == 0


def test_a_second_ledger_check_needs_a_ledger_and_a_chain_that_is_stopped(tmp_path: Path) -> None:
    config = bare_config(tmp_path)
    with pytest.raises(rundir.RunError, match="no ledger"):
        runs.forwarder_reconcile(config, tmp_path / "x", tolerance_usd=0.1)
    made = make_run(tmp_path / "full")
    with (
        ledger.Ledger(made.ledger, ceiling_usd=1.0),
        pytest.raises(rundir.RunError, match="Stop the chain"),
    ):
        runs.forwarder_reconcile(made, second_ledger(tmp_path / "s.jsonl", 1), tolerance_usd=0.1)


def test_status_reads_the_disk_and_shows_counts_spend_markers_and_the_log(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    add_markers(config)
    state = json.loads(config.file("state.json").read_text())
    config.file("state.json").write_text(
        json.dumps(state | {"stage": "ingest", "status": "running"})
    )
    data = runs.status(config)
    assert data["done"] == {
        "ingestion": {"alex": 1, "morgan": 2},
        "tests": {"alex": 1, "morgan": 2},
    }
    assert data["inflight"] == ["ingestion/morgan/000099.inflight", "tests/alex/001.inflight"]
    assert data["spent_usd"] == pytest.approx(150_000 / 1e9) and data["ceiling_usd"] == 5
    assert data["finished"] is True and data["holder"] is None and data["log_tail"][-1] == "== done"
    text = runs.format_status(data)
    assert "ingestion morgan: 2 of 2" in text and "tests alex: 1 of 1" in text
    assert "ceiling 5 USD" in text and "DONE marker: yes" in text and "== done" in text
    assert "markers of uncertain interactions: 2" in text


def test_status_gives_a_rate_based_estimate_only_when_the_rate_is_known(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    state = json.loads(config.file("state.json").read_text())
    config.file("state.json").write_text(
        json.dumps(state | {"stage": "ingest", "status": "running"})
    )
    assert runs.status(config)["eta_seconds"] is None
    missing = next(config.output.glob("ingestion/alex/*.json"))
    missing.unlink()
    for index, path in enumerate(sorted(config.output.glob("ingestion/morgan/*.json"))):
        os.utime(path, (1_000 + index * 60, 1_000 + index * 60))
    data = runs.status(config)
    assert data["remaining"] == 1 and data["eta_seconds"] == pytest.approx(60.0)
    assert "ESTIMATE of the time left in this stage" in runs.format_status(data)
    assert runs.eta_seconds([0.0, 10.0, 20.0], 4) == pytest.approx(40.0)
    assert runs.eta_seconds([5.0], 4) is None and runs.eta_seconds([1.0, 1.0], 4) is None
    assert runs.eta_seconds([0.0, 1.0], 0) is None


def test_status_of_a_run_that_never_started_says_so(tmp_path: Path) -> None:
    config = bare_config(tmp_path)
    data = runs.status(config)
    assert data["state"] is None and data["spent_usd"] == 0 and data["ceiling_usd"] is None
    assert "no chain started" in runs.format_status(data)


def test_a_damaged_ledger_or_state_is_an_error_not_a_crash(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    config.ledger.write_bytes(b'{"phase": ')
    with pytest.raises(rundir.RunError):
        runs.status(config)
    config.ledger.write_bytes(b"")
    config.file("state.json").write_text("{", encoding="utf-8")
    with pytest.raises(rundir.RunError, match="not valid JSON"):
        runs.status(config)


def test_the_smoke_runs_offline_and_shows_blocked_writes_and_an_unchanged_hash(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the smoke tried a network connection")

    reset_settings_caches()
    original = socket.socket.connect

    def loopback_only(self: socket.socket, address: Any) -> Any:
        if address[0] != "127.0.0.1":
            refuse()
        return original(self, address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    assert cli.main(["smoke", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["records"] == 5 and result["records_valid"] is True
    assert result["writes_blocked"] >= 1 and result["intruder_in_frozen_file"] is False
    assert result["frozen_hash_unchanged"] is True
    assert result["frozen_sha256_before"] == result["frozen_sha256_after"]
    assert result["cost_total_usd"] == pytest.approx(result["cost_expected_usd"])
    assert result["cost_total_usd"] == pytest.approx(7 * 20_000 / 1e9)
    text = smoke.format_smoke(result)
    assert text.startswith("smoke OK") and "frozen hash unchanged: True" in text
    assert smoke.record_problems(smoke.Record({}, [{"role": "tool", "tool_call_id": "x"}]))
    assert not smoke.smoke_ok(result | {"writes_blocked": 0})


@pytest.mark.parametrize("via_file", [False, True])
def test_no_subcommand_leaks_a_key_in_its_output_or_in_a_subprocess_argument(
    tmp_path: Path,
    launch: Launch,
    offline_host: None,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    via_file: bool,
) -> None:
    key_file = tmp_path / "key"
    key_file.write_text(KEY, encoding="utf-8")
    key_file.chmod(0o600)
    for name, value in (
        ("MEMTRUNK_DOLPHINBENCH_BASE_URL", BASE_URL),
        (
            f"MEMTRUNK_DOLPHINBENCH_API_KEY{'_FILE' if via_file else ''}",
            str(key_file) if via_file else KEY,
        ),
        ("AZURE_OPENAI_ENDPOINT", AZURE_ENDPOINT),
        ("AZURE_OPENAI_API_KEY", AZURE_KEY),
        ("MEMTRUNK_DOLPHINBENCH_BUDGET_USD", "3"),
    ):
        monkeypatch.setenv(name, value)
    recorded: list[list[str]] = []
    real_run = subprocess.run

    def record(argv: Any, *args: Any, **kwargs: Any) -> Any:
        recorded.append([str(part) for part in argv])
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    config = make_run(tmp_path / "made")
    add_markers(config)
    second = tmp_path / "second.jsonl"
    commands = [
        ["init", "--dolphinbench", str(config.clone), "--run-dir", str(tmp_path / "fresh")],
        ["check", "--config", str(config.path)],
        ["check-env", "--grading", "judged"],
        ["estimate", "--dolphinbench", str(config.clone)],
        ["estimate", "--dolphinbench", str(config.clone), "--json"],
        run_args(config, "--budget-usd", "3", "--yes"),
        ["status", "--config", str(config.path)],
        ["stop", "--config", str(config.path)],
        ["reconcile", "--config", str(config.path)],
        ["reconcile", "--config", str(config.path), "--clear-interrupted"],
        [
            "reconcile",
            "--config",
            str(config.path),
            "--forwarder-ledger",
            str(second_ledger(second, 1)),
        ],
        ["collect", "--config", str(config.path), "--results-dir", str(tmp_path / "results")],
    ]
    for argv in commands:
        cli.main(argv)
    captured = capsys.readouterr()
    for blob in (captured.out, captured.err, json.dumps(launch.calls[0][0])):
        assert not any(secret in blob for secret in SECRETS)
    assert launch.calls and not any(KEY in part for call in recorded for part in call)
    for folder in (tmp_path / "results").rglob("*"):
        if folder.is_file():
            assert KEY.encode() not in folder.read_bytes()


def test_the_new_modules_import_only_the_standard_library_and_the_package() -> None:
    allowed_top = set(sys.stdlib_module_names) | {"httpx", "memtrunk_benchmarks"}
    for name in MODULE_NAMES:
        tree = ast.parse((PACKAGE / f"{name}.py").read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported.append(node.module or "")
            elif isinstance(node, ast.ImportFrom):
                assert node.level <= 2, f"{name}: a relative import leaves the package"
        assert all(item.split(".")[0] in allowed_top for item in imported), (name, imported)
        assert "memtrunk_memory" not in " ".join(imported)


def test_host_modules_load_only_through_importlib_in_the_probe() -> None:
    for name in MODULE_NAMES:
        tree = ast.parse((PACKAGE / f"{name}.py").read_text(encoding="utf-8"))
        loaded = {
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        }
        assert loaded <= HOST_MODULES
        assert (name == "host_probe") == bool(loaded)
    scripted = SCRIPT.read_text(encoding="utf-8")
    assert "python -m harness.runner" not in scripted
    assert '-m harness.runner ingest --config "${config}" --confirm-paid-calls' in scripted


def test_the_module_runs_as_a_program_and_lists_every_subcommand() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "memtrunk_benchmarks.dolphinbench", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0
    for name in (
        "init",
        "check",
        "estimate",
        "smoke",
        "run",
        "status",
        "stop",
        "reconcile",
        "collect",
    ):
        assert name in result.stdout
    assert (
        subprocess.run(
            [sys.executable, "-m", "memtrunk_benchmarks.dolphinbench.partial_run"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        ).returncode
        == 2
    )


@pytest.fixture
def clone_root() -> Path:
    if not (root := os.environ.get("DOLPHINBENCH_ROOT")):
        pytest.skip("DOLPHINBENCH_ROOT is unset")
    return Path(root)


def test_init_then_check_run_for_real_and_pick_partial_or_judged_by_the_azure_names(
    tmp_path: Path, clone_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: list[list[str]] = []
    real_run = subprocess.run

    def record(argv: Any, *args: Any, **kwargs: Any) -> Any:
        recorded.append([str(part) for part in argv])
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.setenv("MEMTRUNK_DOLPHINBENCH_API_KEY", KEY)
    path = runs.init(
        clone_root, tmp_path / "run", model="claude-haiku-5-5", memory_mode="hooks", arm="memtrunk"
    )
    config = rundir.load_config(path)
    partial_data = runs.check(config, env=os.environ)
    assert partial_data["prepared"]["model_calls"] == 0 and partial_data["grading"] == "partial"
    assert not (config.output / "run.json").exists()
    judged_env = dict(os.environ) | {
        "AZURE_OPENAI_ENDPOINT": AZURE_ENDPOINT,
        "AZURE_OPENAI_API_KEY": AZURE_KEY,
    }
    judged_data = runs.check(config, env=judged_env)
    assert judged_data["grading"] == "judged" and judged_data["prepared"]["model_calls"] == 0
    assert set(partial_data["tools"]) == {"morgan", "alex", "riley"}
    assert partial_data["tools"]["morgan"]["bytes"] > 10_000
    assert any("host_probe" in " ".join(call) for call in recorded)
    assert any("harness.runner" in call for call in recorded)
    for call in recorded:
        assert not any(secret in part for part in call for secret in SECRETS)
    text = runs.format_check(judged_data)
    assert not any(secret in text for secret in SECRETS)


def with_real_check_env(chain: Chain) -> None:
    chain.env |= {
        "FAKEPY_REAL": sys.executable,
        "MEMTRUNK_DOLPHINBENCH_BASE_URL": BASE_URL,
        "PYTHONPATH": "",
    }


def test_the_first_stage_stops_a_judged_chain_when_the_env_file_lacks_an_azure_name(
    chain: Chain,
) -> None:
    with_real_check_env(chain)
    partial_names = env_file(chain.base, f"AZURE_OPENAI_API_KEY={AZURE_KEY}\n")
    result = chain.start("judged", "--env-file", str(partial_names))
    assert result.returncode == 1
    log = chain.text("run.log")
    assert "AZURE_OPENAI_ENDPOINT" in log and "stage preflight failed" in log
    assert chain.stages == [] and not (chain.config.output / "DONE").exists()
    state = json.loads(chain.text("state.json"))
    assert (state["status"], state["stage"]) == ("failed", "preflight")
    assert AZURE_KEY not in log + result.stdout + result.stderr


def test_the_first_stage_passes_a_judged_chain_when_the_env_file_holds_both_azure_names(
    chain: Chain,
) -> None:
    with_real_check_env(chain)
    names = f"AZURE_OPENAI_ENDPOINT={AZURE_ENDPOINT}\nAZURE_OPENAI_API_KEY={AZURE_KEY}\n"
    result = chain.start("judged", "--env-file", str(env_file(chain.base, names)))
    assert result.returncode == 0, result.stdout + result.stderr
    assert (chain.config.output / "DONE").exists()
    recorded = json.loads(chain.text("env.json"))
    assert recorded["names"]["AZURE_OPENAI_ENDPOINT"] and recorded["names"]["AZURE_OPENAI_API_KEY"]
    assert not any(secret in chain.text("env.json") + chain.text("run.log") for secret in SECRETS)


def test_run_allows_judged_with_an_env_file_without_reading_it(
    tmp_path: Path, launch: Launch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = bare_config(tmp_path)
    file = env_file(tmp_path, f"AZURE_OPENAI_API_KEY={AZURE_KEY}\n")
    args = run_args(config, "--budget-usd", "5", "--yes", "--env-file", str(file))
    assert cli.main([*args, "--grading", "judged"]) == 0
    arguments, _ = launch.calls[0]
    assert arguments[arguments.index("--grading") + 1] == "judged"
    assert arguments[-2:] == ["--env-file", str(file)]
    assert cli.main(args) == 2 and len(launch.calls) == 1
    error = capsys.readouterr().err
    assert "--grading partial or judged" in error and AZURE_KEY not in error


def test_an_env_file_that_exits_early_does_not_count_as_a_finished_stage(chain: Chain) -> None:
    result = chain.start("partial", "--env-file", str(env_file(chain.base, "exit 0\n")))
    assert result.returncode == 1
    assert "did not start: the env file ended its process early" in chain.text("run.log")
    assert chain.stages == [] and not (chain.config.output / "DONE").exists()
    assert not list(chain.config.output.glob(".stage-*.done"))
    assert not list(chain.config.output.glob(".stage-start.*"))
    skip = env_file(chain.base, "exec true\n")
    assert chain.start("partial", "--env-file", str(skip)).returncode == 1
    assert chain.stages == []


def test_an_env_file_that_prints_a_secret_cannot_reach_the_log(chain: Chain) -> None:
    content = f'LEAK={FILE_SECRET}\necho "value $LEAK"\necho "err $LEAK" >&2\nprintf %s "$LEAK"\n'
    result = chain.start("partial", "--env-file", str(env_file(chain.base, content)))
    assert result.returncode == 0, result.stdout + result.stderr
    blobs = [chain.text("run.log"), result.stdout, result.stderr, chain.text("state.json")]
    assert not any(FILE_SECRET in blob for blob in blobs)


def test_an_env_file_that_assigns_a_variable_of_the_script_is_refused(chain: Chain) -> None:
    result = chain.start("partial", "--env-file", str(env_file(chain.base, "output=/elsewhere\n")))
    assert result.returncode == 1 and chain.stages == []
    assert "stage preflight failed" in chain.text("run.log")


def test_status_warns_about_a_stage_that_outlives_its_chain(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    quiet = runs.status(config)
    assert quiet["orphan_warning"] is False and "WARNING" not in runs.format_status(quiet)
    with ledger_held(config.ledger):
        data = runs.status(config)
        assert data["orphan_warning"] is True
        text = runs.format_status(data)
        assert "WARNING: another process holds the ledger and no chain holds the run lock" in text
        assert "dolphinbench.partial_run" in text and "harness.runner" in text
        chain_process = live_process()
        (config.output / ".run.lock").symlink_to(str(chain_process.pid))
        try:
            assert runs.status(config)["orphan_warning"] is False
        finally:
            chain_process.communicate(timeout=30)


def test_run_refuses_to_start_when_a_stage_holds_the_ledger_and_no_chain_lock_exists(
    tmp_path: Path, launch: Launch, ready: None, capsys: pytest.CaptureFixture[str]
) -> None:
    config = make_run(tmp_path)
    args = run_args(config, "--budget-usd", "5", "--yes")
    with ledger_held(config.ledger):
        assert cli.main(args) == 2
        assert launch.calls == []
        error = capsys.readouterr().err
        assert "dolphinbench.partial_run" in error and "no chain" in error
    assert cli.main(args) == 0 and len(launch.calls) == 1


def test_the_orphan_limit_and_the_weaker_script_gate_are_documented() -> None:
    assert "kill -9" in runs.__doc__ and "dolphinbench.partial_run" in runs.__doc__
    assert "weaker gate" in runs.__doc__ and "weaker gate" in SCRIPT.read_text()


def test_the_script_has_its_exec_bit_and_the_launcher_still_runs_it_with_bash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert os.access(SCRIPT, os.X_OK)
    seen: list[list[str]] = []

    class Done:
        returncode = 0

    monkeypatch.setattr(
        subprocess, "run", lambda argv, **kwargs: (seen.append(list(argv)), Done())[1]
    )
    assert runs._launch(["--output", "x"], {}) == 0
    assert seen == [["bash", str(SCRIPT), "--output", "x"]]


def test_the_ceiling_has_an_upper_bound_that_a_flag_lifts(
    tmp_path: Path, launch: Launch, ready: None, capsys: pytest.CaptureFixture[str]
) -> None:
    config = bare_config(tmp_path)
    assert cli.main(run_args(config, "--budget-usd", "500", "--yes")) == 0
    assert cli.main(run_args(config, "--budget-usd", "500.01", "--yes")) == 2
    assert "--allow-large-budget" in capsys.readouterr().err and len(launch.calls) == 1
    large = run_args(config, "--budget-usd", "900", "--yes", "--allow-large-budget")
    assert cli.main(large) == 0 and launch.calls[-1][1]["MEMTRUNK_DOLPHINBENCH_BUDGET_USD"] == "900"
    for bad in ("nan", "inf", "-1", "0"):
        assert cli.main(run_args(config, "--budget-usd", bad, "--yes", "--allow-large-budget")) == 2
    assert len(launch.calls) == 2
    with pytest.raises(rundir.RunError):
        runs._budget_text(math.inf, allow_large=True)


def test_the_config_reader_refuses_duplicate_keys_and_unbalanced_quotes() -> None:
    cases = {
        "release: a\nrelease: b\n": "appears twice",
        "options:\n  model: a\n  model: b\n": "model appears twice",
        'release: "a\n': "unbalanced or invalid double quote",
        "release: 'a\n": "unbalanced single quote",
        'release: "a" b"\n': "invalid double quote",
    }
    for text, message in cases.items():
        with pytest.raises(rundir.RunError, match=message):
            rundir.parse_config(text)
    assert rundir.parse_config("release: 'a b'\n") == {"release": "a b"}
    assert rundir.parse_config('release: "a:b"\n') == {"release": "a:b"}


def test_check_and_status_show_the_regrade_check_when_a_partial_summary_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "prepare", lambda config: PREPARED)
    monkeypatch.setattr(report, "probe_release", lambda clone, *, cwd: PROBE)
    config = make_run(tmp_path)
    for data in (runs.check(config), runs.status(config)):
        assert data["regrade_problems"] == []
    assert "a later judged evaluate can reuse this partial run" in runs.format_check(
        runs.check(config)
    )
    assert "regrade check: a later judged evaluate can reuse" in runs.format_status(
        runs.status(config)
    )
    costs = config.file("costs/tests.json")
    costs.parent.mkdir()
    costs.write_text("{}", encoding="utf-8")
    problems = runs.status(config)["regrade_problems"]
    assert problems and "costs/tests.json exists" in problems[0]
    assert "cannot reuse this run yet" in runs.format_check(runs.check(config))
    config.file("partial/summary.json").unlink()
    assert runs.check(config)["regrade_problems"] is None
    assert "regrade check" not in runs.format_check(runs.check(config))
    assert "regrade check" not in runs.format_status(runs.status(config))


def test_the_forwarder_names_replace_the_meter_names_in_the_code_and_the_help() -> None:
    assert hasattr(runs, "forwarder_reconcile") and hasattr(runs, "format_forwarder")
    assert not hasattr(runs, "meter_reconcile") and not hasattr(runs, "format_meter")
    for name in ("__main__", "runs", "report", "rundir"):
        assert "meter" not in (PACKAGE / f"{name}.py").read_text(encoding="utf-8").lower()
    help_text = subprocess.run(
        [sys.executable, "-m", "memtrunk_benchmarks.dolphinbench", "reconcile", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    ).stdout
    assert "--forwarder-ledger" in help_text and "meter" not in help_text


def test_an_env_file_that_turns_on_tracing_cannot_fill_the_log(chain: Chain) -> None:
    content = f"set -x\nTRACED={FILE_SECRET}\n"
    result = chain.start("partial", "--env-file", str(env_file(chain.base, content)))
    assert result.returncode == 0, result.stdout + result.stderr
    for text in (chain.text("run.log"), result.stdout, result.stderr):
        assert not [line for line in text.splitlines() if line.startswith("+")]
        assert FILE_SECRET not in text
    assert len(chain.stages) == 3


def test_the_script_refuses_to_start_without_the_interpreter_variable(chain: Chain) -> None:
    env = {k: v for k, v in chain.env.items() if k != "MEMTRUNK_DOLPHINBENCH_PYTHON"}
    result = subprocess.run(
        chain.argv(), env=env, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 2 and "MEMTRUNK_DOLPHINBENCH_PYTHON" in result.stderr
    assert chain.stages == [] and not chain.config.output.exists()
    assert "MEMTRUNK_DOLPHINBENCH_PYTHON" in SCRIPT.read_text(encoding="utf-8").split("set -euo")[0]


def test_an_env_file_that_sets_path_cannot_change_the_interpreter(
    chain: Chain, tmp_path: Path
) -> None:
    other = tmp_path / "bin"
    other.mkdir()
    (other / "python3").write_text("#!/bin/sh\nexit 9\n", encoding="utf-8")
    (other / "python3").chmod(0o755)
    result = chain.start(
        "partial", "--env-file", str(env_file(chain.base, f"PATH={other}:$PATH\n"))
    )
    assert result.returncode == 0 and len(chain.stages) == 3


def _config_file(base: Path) -> Path:
    config = base / "run.yaml"
    config.write_text(rundir.render_config(base / "clone", base / "output", {}), encoding="utf-8")
    return config


def test_partial_run_forces_the_paid_call_confirmation_and_prints_the_summary_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(partial_run, "run_partial", lambda argv: calls.append(list(argv)))
    config = _config_file(tmp_path)
    assert partial_run.main([str(config)]) == 0
    assert calls == [["--config", str(config), "--confirm-paid-calls"]]
    printed = capsys.readouterr().out
    assert printed.splitlines()[0] == partial.BANNER
    assert f"summary: {tmp_path / 'output' / 'partial' / 'summary.json'}" in printed


def test_partial_run_returns_the_exit_code_unchanged_and_prints_no_banner_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(partial_run, "run_partial", lambda argv: 7)
    assert partial_run.main([str(_config_file(tmp_path))]) == 7
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("argv", [[], ["a", "b"]])
def test_partial_run_refuses_a_wrong_argument_count_with_exit_code_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    def never(argv: list[str]) -> None:
        raise AssertionError("the partial runner started")

    monkeypatch.setattr(partial_run, "run_partial", never)
    assert partial_run.main(argv) == 2
    assert "usage:" in capsys.readouterr().err


def test_the_warning_names_both_stage_programs(tmp_path: Path) -> None:
    assert 'pgrep -f "harness.runner|dolphinbench.partial_run"' in runs.ORPHAN_WARNING
    config = make_run(tmp_path)
    add_markers(config)
    with ledger_held(config.ledger), pytest.raises(rundir.RunError) as refused:
        runs.reconcile(config, clear_interrupted=True)
    assert 'pgrep -f "harness.runner|dolphinbench.partial_run"' in str(refused.value)


def test_run_help_says_that_starting_the_chain_is_the_consent_to_paid_calls() -> None:
    text = subprocess.run(
        [sys.executable, "-m", "memtrunk_benchmarks.dolphinbench", "run", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    ).stdout
    flat = " ".join(text.split())
    assert "consent to paid agent calls" in flat and "--confirm-paid-calls" in flat
    assert "consent to paid agent calls" in " ".join(partial_run.__doc__.split())


def test_a_cleared_marker_is_priced_with_the_max_tokens_option_of_the_run(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    large = dataclasses.replace(config, options=config.options | {"max_tokens": 8192})
    add_markers(large)
    runs.reconcile(large, clear_interrupted=True)
    long_prompt = ledger.price_of("claude-haiku-5-5").long_prompt_tokens + 1
    added = ledger.read_rows(config.ledger)[-2:]
    expected = ledger.worst_case_nano("claude-haiku-5-5", long_prompt, 8192)
    assert [row["cost_nano"] for row in added] == [expected, expected]
    assert expected > ledger.worst_case_nano("claude-haiku-5-5", long_prompt, runs.MAX_TOKENS)


def test_a_cleared_marker_without_the_option_uses_the_adapter_default(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    assert "max_tokens" not in config.options
    add_markers(config)
    runs.reconcile(config, clear_interrupted=True)
    long_prompt = ledger.price_of("claude-haiku-5-5").long_prompt_tokens + 1
    expected = ledger.worst_case_nano("claude-haiku-5-5", long_prompt, runs.MAX_TOKENS)
    assert ledger.read_rows(config.ledger)[-1]["cost_nano"] == expected
    assert runs.MAX_TOKENS == adapter.checked_options({}).max_tokens


def test_an_invalid_max_tokens_option_stops_the_clearing_before_any_change(tmp_path: Path) -> None:
    config = make_run(tmp_path)
    bad = dataclasses.replace(config, options=config.options | {"max_tokens": 0})
    add_markers(bad)
    before = config.ledger.read_bytes()
    with pytest.raises(rundir.RunError, match="max_tokens"):
        runs.reconcile(bad, clear_interrupted=True)
    assert config.ledger.read_bytes() == before
    assert len(list(config.output.glob("*/*/*.inflight"))) == 2


def test_the_reconcile_text_says_that_the_row_depends_on_max_tokens() -> None:
    text = " ".join(runs.RECONCILE_EXPLANATION)
    assert "about 0.0728 USD" in text and "default max_tokens of 4,096" in text
    assert "depends on max_tokens" in text


RUN_QA_NAMES = (
    "live_holder",
    "held_message",
    "dead_claim",
    "died_message",
    "take_lock",
    "release_lock",
)


def test_the_script_needs_functions_that_run_qa_defines_and_both_files_still_have_them() -> None:
    qa = (PACKAGE.parent / "run_qa.sh").read_text(encoding="utf-8")
    ours = SCRIPT.read_text(encoding="utf-8")
    for name in RUN_QA_NAMES:
        assert re.search(rf"^{name}\(\)", qa, re.MULTILINE), (
            f"run_qa.sh no longer defines {name}(): run_dolphinbench.sh sources it and needs it"
        )
        assert re.search(rf"\b{name}\b", ours.replace("source ", "")), (
            f"run_dolphinbench.sh no longer uses {name}: update RUN_QA_NAMES"
        )
    assert 'source "${script_dir}/../run_qa.sh"' in ours


def test_the_wheel_smoke_runs_the_dolphinbench_smoke() -> None:
    script = Path(memtrunk_benchmarks.__path__[0]).parent / "scripts" / "wheel_smoke.sh"
    if not script.is_file():
        pytest.skip("scripts/wheel_smoke.sh is not in this tree")
    text = script.read_text(encoding="utf-8")
    assert "-m memtrunk_benchmarks.dolphinbench smoke" in text
    assert "run_dolphinbench.sh" in text
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
