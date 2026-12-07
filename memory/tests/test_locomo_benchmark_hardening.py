"""Hardening of the LoCoMo benchmark scripts: safe deletes, a clean runner environment, stop."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
export = support.load_script("export_run")
run = support.load_script("bench_run")
collect = support.load_script("collect_env")

RUN_SH = support.LOCOMO / "run.sh"
BAD_IDS = ["..", ".", "a/b", "/abs/path", "", ".hidden", "a b", "x\ny", "../x"]


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return support.mini_dataset(tmp_path / "locomo10.json")


def do_export(run_dir: Path, out: Path, dataset: Path, run_id: str) -> Path:
    return export.export(
        run_dir,
        out,
        run_id,
        dataset=dataset,
        smoke=False,
        env={},
        preset="d2v3",
        prices={},
        hosts=[],
    )


@pytest.mark.parametrize("run_id", BAD_IDS)
def test_a_bad_run_id_is_refused_and_deletes_nothing(
    tmp_path: Path, dataset: Path, run_id: str
) -> None:
    results = tmp_path / "parent" / "results"
    results.mkdir(parents=True)
    keep = results.parent / "keep.txt"
    keep.write_text("x", encoding="utf-8")
    inner = results / "other-run"
    inner.mkdir()
    source = support.synthetic_run(tmp_path / "run", dataset)
    with pytest.raises(export.ExportError, match="run id"):
        do_export(source, results, dataset, run_id)
    assert keep.is_file() and inner.is_dir() and results.is_dir()


def test_the_cli_refuses_dot_dot_and_keeps_the_parent(tmp_path: Path, dataset: Path) -> None:
    results = tmp_path / "parent" / "results"
    results.mkdir(parents=True)
    keep = results.parent / "keep.txt"
    keep.write_text("x", encoding="utf-8")
    source = support.synthetic_run(tmp_path / "run", dataset)
    status = export.main(
        [str(source), "--out", str(results), "--run-id", "..", "--dataset", str(dataset)]
    )
    assert status == 1
    assert keep.is_file()


def test_a_symlink_at_the_target_is_refused(tmp_path: Path, dataset: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("x", encoding="utf-8")
    (results / "20261123-abc1234-d2v3").symlink_to(victim, target_is_directory=True)
    source = support.synthetic_run(tmp_path / "run", dataset)
    with pytest.raises(export.ExportError, match="symbolic link"):
        do_export(source, results, dataset, "20261123-abc1234-d2v3")
    assert (victim / "keep.txt").is_file()


def test_an_existing_result_of_the_same_id_is_replaced(tmp_path: Path, dataset: Path) -> None:
    source = support.synthetic_run(tmp_path / "run", dataset)
    first = do_export(source, tmp_path / "out", dataset, "20261123-abc1234-d2v3")
    (first / "stale.txt").write_text("x", encoding="utf-8")
    second = do_export(source, tmp_path / "out", dataset, "20261123-abc1234-d2v3")
    assert second == first and not (second / "stale.txt").exists()


def test_the_remove_helper_only_removes_a_direct_child(tmp_path: Path) -> None:
    parent = tmp_path / "p"
    (parent / "child").mkdir(parents=True)
    with pytest.raises(export.ExportError):
        export.remove_child(parent, "../p")
    export.remove_child(parent, "child")
    assert not (parent / "child").exists() and parent.is_dir()


def test_run_ids_and_presets_in_the_runner_are_checked(tmp_path: Path) -> None:
    with pytest.raises(run.ConfigError):
        run.load_preset("../x")
    for bad in ("..", "a/b", ""):
        with pytest.raises(run.ConfigError):
            run.check_name(bad, "run id")


def test_the_environment_of_the_runner_ignores_stray_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_FUSION_RRF_K", "1")
    monkeypatch.setenv("MEMTRUNK_QA_ASSUME_YES", "1")
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", "/somewhere")
    monkeypatch.setenv("UNRELATED_VARIABLE", "kept")
    d2v3, a10 = run.load_preset("d2v3-llm"), run.load_preset("a10")
    env = run.runner_environment(d2v3, None, smoke=False)
    assert "MEMORY_FUSION_RRF_K" not in env and "MEMTRUNK_QA_ASSUME_YES" not in env
    assert env["MEMORY_LOCAL_EMBEDDER_CACHE_DIR"] == "/somewhere"
    assert env["UNRELATED_VARIABLE"] == "kept"
    assert run.runner_environment(a10, None, smoke=False)["MEMORY_FUSION_RRF_K"] == "60"
    assert "MEMORY_FUSION_RRF_K" not in run.runner_environment(a10, None, smoke=True)
    ignored = run.ignored_variables(d2v3, None, smoke=False)
    assert {"MEMORY_FUSION_RRF_K", "MEMTRUNK_QA_ASSUME_YES"} <= set(ignored)
    assert "MEMORY_LOCAL_EMBEDDER_CACHE_DIR" not in ignored and "UNRELATED_VARIABLE" not in ignored


def test_the_environment_record_hides_paths_and_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_MAX_PER_SESSION", "9")
    key = tmp_path / "reader.key"
    key.write_text("k\n", encoding="utf-8")
    key.chmod(0o600)
    config_file = tmp_path / "llms.toml"
    config_file.write_text(
        f'[reader]\nprotocol="anthropic"\nbase_url="https://gateway.private-host.test/v1"\n'
        f'key_file="{key}"\nmodel="m"\nmax_tokens=4096\n[judge]\nmodel="j"\n',
        encoding="utf-8",
    )
    preset = run.load_preset("d2v3-llm")
    config, _ = run.load_config(config_file, preset)
    record = run.environment_record(preset, config, smoke=False)
    text = json.dumps(record)
    assert "private-host" not in text and str(key) not in text
    assert record["variables"]["MEMTRUNK_QA_READER_MAX_TOKENS"] == "4096"
    assert record["variables"]["MEMTRUNK_QA_BASE_URL"] == "<set>"
    assert record["variables"]["MEMORY_EMBEDDING_PROVIDER"] == "local"
    assert record["ignored_inherited"].count("MEMORY_MAX_PER_SESSION") == 1


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "benchmarks" / "locomo" / "results").mkdir(parents=True)
    for name in (
        ("a.txt",),
        ("benchmarks", "locomo", "results", "INDEX.md"),
    ):
        (repo.joinpath(*name)).write_text("x", encoding="utf-8")
    for command in (["init", "-q"], ["config", "user.email", "t@example.com"]):
        subprocess.run(["git", "-C", str(repo), *command], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "first"], check=True)
    return repo


@support.needs_git
def test_an_exported_result_does_not_dirty_the_tree(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    results = repo / "benchmarks" / "locomo" / "results"
    (results / "20261123-abc1234-d2v3").mkdir()
    (results / "20261123-abc1234-d2v3" / "questions.jsonl").write_text("{}", encoding="utf-8")
    (results / "INDEX.md").write_text("changed", encoding="utf-8")
    for local in ("runs", "data"):
        (repo / "benchmarks" / "locomo" / local).mkdir()
        (repo / "benchmarks" / "locomo" / local / "f").write_text("x", encoding="utf-8")
    assert run.git_info(repo)[1] is False
    assert collect.git_state(repo)["dirty"] is False
    (repo / "a.txt").write_text("changed", encoding="utf-8")
    assert run.git_info(repo)[1] is True
    assert collect.git_state(repo)["dirty"] is True


@pytest.fixture
def stub_chain(tmp_path: Path):  # type: ignore[no-untyped-def]
    """A long-running stand-in for the chain of ``run_qa.sh`` with its lock link."""
    run_dir = tmp_path / "runs" / "20261123-abc1234-d2v3"
    run_dir.mkdir(parents=True)
    script = tmp_path / "run_qa.sh"
    lock = run_dir / ".run_qa.lock"
    ready = tmp_path / "ready"
    script.write_text(
        f'#!/bin/bash\ntrap \'rm -f "{lock}"; exit 143\' TERM\ntouch "{ready}"\nsleep 300 &\nwait\n',
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    process = subprocess.Popen(
        ["bash", str(script), str(run_dir)], start_new_session=True, stdin=subprocess.DEVNULL
    )
    os.symlink(str(process.pid), lock)
    deadline = time.monotonic() + 10
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ready.exists(), "the stub chain did not start"
    yield process, run_dir, tmp_path / "runs"
    with contextlib_suppress():
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def contextlib_suppress():  # type: ignore[no-untyped-def]
    return contextlib.suppress(ProcessLookupError, PermissionError)


def test_stop_kills_the_group_and_cleans_the_lock(
    stub_chain, capsys: pytest.CaptureFixture[str]
) -> None:  # type: ignore[no-untyped-def]
    process, run_dir, runs = stub_chain
    assert run.lock_holder(run_dir) == process.pid
    assert run.main(["--stop", "--runs-dir", str(runs)]) == 0
    assert process.wait(timeout=10) is not None
    assert not (run_dir / ".run_qa.lock").exists() and run.lock_holder(run_dir) is None
    assert "stopped 20261123-abc1234-d2v3" in capsys.readouterr().out


def test_stop_leaves_an_unrelated_process_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        run_dir = tmp_path / "runs" / "20261123-abc1234-d2v3"
        run_dir.mkdir(parents=True)
        os.symlink(str(other.pid), run_dir / ".run_qa.lock")
        assert run.main(["--stop", "--runs-dir", str(tmp_path / "runs")]) == 1
        assert other.poll() is None
        assert "does not belong" in capsys.readouterr().out
    finally:
        other.kill()
        other.wait()


def test_max_total_tokens_reaches_the_runner_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    def fake(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, "started", "")

    monkeypatch.setattr(run.subprocess, "run", fake)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    preset = run.load_preset("d2v3-llm")
    run.start_chain(
        run_dir, preset, None, tmp_path / "d.json", run.Console(), smoke=False, max_tokens=123456
    )
    command = seen[0]
    assert command[command.index("--max-total-tokens") + 1] == "123456"
    assert "--require-preflight" in command and command.count("--yes") == 1


def test_a_runs_directory_that_cannot_be_made_gives_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "file.txt"
    blocker.write_text("x", encoding="utf-8")
    status = run.main(
        [
            "--smoke",
            "--yes",
            "--runs-dir",
            str(blocker / "sub"),
            "--results-dir",
            str(tmp_path / "r"),
        ]
    )
    assert status == 1
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("failure", [EOFError, KeyboardInterrupt])
def test_a_closed_or_interrupted_prompt_starts_nothing(
    tmp_path: Path,
    dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: type[BaseException],
) -> None:
    key = tmp_path / "reader.key"
    key.write_text("k\n", encoding="utf-8")
    key.chmod(0o600)
    config = tmp_path / "llms.toml"
    config.write_text(
        f'[reader]\nprotocol="anthropic"\nbase_url="https://llm.example.com/v1"\n'
        f'key_file="{key}"\nmodel="m"\n[judge]\nmodel="j"\n',
        encoding="utf-8",
    )

    def refuse(_: str = "") -> str:
        raise failure

    monkeypatch.setattr(run.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", refuse)
    runs = tmp_path / "runs"
    status = run.main(
        [
            "--config",
            str(config),
            "--dataset",
            str(dataset),
            "--allow-dirty",
            "--runs-dir",
            str(runs),
        ]
    )
    assert status == 130
    assert "nothing was started" in capsys.readouterr().err
    [run_dir] = runs.iterdir()
    assert not (run_dir / "run_qa.log").exists() and not (run_dir / "preflight.json").exists()


@pytest.mark.parametrize(
    "url", ["https://a b.example.com/v1", "https://a.example.com/v1\n", "https://a\x00.example.com"]
)
def test_a_base_url_with_a_space_or_a_control_character_is_refused(
    tmp_path: Path, url: str
) -> None:
    key = tmp_path / "k"
    key.write_text("k\n", encoding="utf-8")
    key.chmod(0o600)
    config = tmp_path / "llms.toml"
    config.write_text(
        json.dumps({})
        and f'[reader]\nprotocol="anthropic"\nbase_url={json.dumps(url)}\nkey_file="{key}"\nmodel="m"\n[judge]\nmodel="j"\n',
        encoding="utf-8",
    )
    with pytest.raises(run.ConfigError, match="base_url"):
        run.load_config(config, run.load_preset("d2v3-llm"))


def test_a_wide_key_file_is_refused_unless_allowed(tmp_path: Path) -> None:
    key = tmp_path / "k"
    key.write_text("k\n", encoding="utf-8")
    key.chmod(0o644)
    config = tmp_path / "llms.toml"
    config.write_text(
        f'[reader]\nprotocol="anthropic"\nbase_url="https://llm.example.com/v1"\nkey_file="{key}"\nmodel="m"\n[judge]\nmodel="j"\n',
        encoding="utf-8",
    )
    with pytest.raises(run.ConfigError, match="chmod 600"):
        run.load_config(config, run.load_preset("d2v3-llm"))
    _, warnings = run.load_config(config, run.load_preset("d2v3-llm"), allow_loose_key=True)
    assert warnings and "chmod 600" in warnings[0]


def test_every_home_path_is_scrubbed_from_a_log(tmp_path: Path) -> None:
    users, home = "/Us" + "ers/", "/ho" + "me/"
    text = (
        f"a {users}alice/work/x.py b\n{home}bob/.cache/m done\nC:\\Users\\Carol\\AppData\\f.txt\n"
        f"/root/secret.txt and https://example.com{users}not-a-path\n"
    )
    scrubbed = export.scrub_paths(text, tmp_path / "run")
    for name in ("alice", "bob", "Carol", "/root/secret"):
        assert name not in scrubbed
    assert f"https://example.com{users}not-a-path" in scrubbed


def test_a_short_dataset_line_in_a_log_is_refused(tmp_path: Path, dataset: Path) -> None:
    log = f"== stage read\n{support.SHORT_TURN}\n"
    source = support.synthetic_run(tmp_path / "run", dataset, log=log)
    with pytest.raises(export.ExportError, match="holds dataset text"):
        do_export(source, tmp_path / "out", dataset, "20261123-abc1234-d2v3")
    ok = support.synthetic_run(tmp_path / "run2", dataset, log=f"see: {support.SHORT_TURN[:11]}\n")
    do_export(ok, tmp_path / "out", dataset, "20261123-abc1234-d2v3")


@pytest.mark.parametrize("flag", ["--status", "--stop"])
def test_status_and_stop_do_not_need_the_install(tmp_path: Path, flag: str) -> None:
    path = support.isolated_bin(tmp_path, support.REACHED)
    env = {**os.environ, "MEMTRUNK_PYTHON": "", "PATH": path}
    result = subprocess.run(
        ["bash", str(RUN_SH), flag],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert "cannot import" not in result.stderr
    assert "reached" in result.stdout


def shell(*arguments: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    base = {**os.environ, "MEMTRUNK_PYTHON": sys.executable, "MEMTRUNK_LOCOMO_POLL": "0.2"}
    return subprocess.run(
        ["bash", str(RUN_SH), *arguments],
        env=base | (env or {}),
        capture_output=True,
        text=True,
        timeout=120,
        stdin=subprocess.DEVNULL,
        check=False,
    )


@pytest.mark.timeout(90)
def test_smoke_records_the_environment_and_the_token_ceiling(tmp_path: Path) -> None:
    runs, results = tmp_path / "runs", tmp_path / "results"
    done = shell(
        "--smoke", "--yes", "--max-total-tokens", "5000000",
        "--runs-dir", str(runs), "--results-dir", str(results),
        env={"MEMORY_FUSION_RRF_K": "1"},
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    [result] = [p for p in results.iterdir() if p.is_dir()]
    record = json.loads((result / "run.json").read_text(encoding="utf-8"))["runner_environment"]
    assert "MEMORY_FUSION_RRF_K" in record["ignored_inherited"]
    assert "MEMORY_FUSION_RRF_K" not in record["variables"]
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["throughput"]["max_total_tokens"] == 5000000
    assert "MEMORY_FUSION_RRF_K" in done.stdout


@pytest.mark.timeout(90)
def test_a_smoke_run_without_directories_removes_its_scratch_directory() -> None:
    done = shell("--smoke", "--yes")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "removed the temporary directory" in done.stdout
    printed = [line for line in done.stdout.splitlines() if line.strip().startswith("result: ")]
    assert printed and not Path(printed[0].split("result: ", 1)[1]).exists()
