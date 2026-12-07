"""``run.sh`` and the steps behind it: the smoke path, the refusals and the run id."""

from __future__ import annotations

import datetime
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
run = support.load_script("bench_run")
verify = support.load_script("verify_results")
stats = support.load_script("bench_stats")

RUN_SH = support.LOCOMO / "run.sh"
CONFIG = """\
[reader]
protocol = "anthropic"
base_url = "https://llm.example.com/v1"
key_file = "KEYFILE"
model = "reader-model"

[judge]
model = "judge-model"
"""


def shell(
    *arguments: str, env: dict[str, str] | None = None, timeout: int = 120
) -> subprocess.CompletedProcess[str]:
    base = {**os.environ, "MEMTRUNK_PYTHON": sys.executable, "MEMTRUNK_LOCOMO_POLL": "0.2"}
    return subprocess.run(
        ["bash", str(RUN_SH), *arguments],
        env=base | (env or {}),
        capture_output=True,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        check=False,
    )


@pytest.fixture
def paid_setup(tmp_path: Path) -> tuple[Path, Path]:
    """A config with a private key file and a small dataset: everything a paid run needs, offline."""
    key = tmp_path / "reader.key"
    key.write_text("not-a-real-key\n", encoding="utf-8")
    key.chmod(0o600)
    config = tmp_path / "llms.toml"
    config.write_text(CONFIG.replace("KEYFILE", str(key)), encoding="utf-8")
    return config, support.mini_dataset(tmp_path / "locomo10.json")


@pytest.mark.timeout(90)
def test_the_smoke_flow_makes_a_verified_result_and_an_index_row(tmp_path: Path) -> None:
    runs, results = tmp_path / "runs", tmp_path / "results"
    done = shell("--smoke", "--yes", "--runs-dir", str(runs), "--results-dir", str(results))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "verified: verify_results.py found no mismatch" in done.stdout
    [result] = [p for p in results.iterdir() if p.is_dir()]
    assert result.name.endswith(("-d2v3-llm-smoke", "-d2v3-llm-smoke-dirty"))
    names = {p.name for p in result.iterdir()}
    assert {
        "manifest.json",
        "questions.jsonl",
        "summary.json",
        "SHA256SUMS",
        "RESULTS.md",
        "logs",
    } <= names
    assert len(stats.load_questions(result)) == 8
    index = (results / "INDEX.md").read_text(encoding="utf-8")
    assert index.count(f"[{result.name}]") == 1
    assert verify.main(["--results", str(results), "--markdown", str(results / "INDEX.md")]) == 0
    assert verify.main(["--run", str(result)]) == 0
    again = shell("--smoke", "--yes", "--runs-dir", str(runs), "--results-dir", str(results))
    assert again.returncode == 0
    assert "this run is finished" in again.stdout
    assert shell("--status", "--runs-dir", str(runs)).stdout.count("finished") == 1


def test_run_sh_names_the_fix_when_the_packages_are_missing(tmp_path: Path) -> None:
    path = support.isolated_bin(tmp_path, support.VERSION_OK_NO_PACKAGES)
    result = shell("--smoke", "--yes", env={"MEMTRUNK_PYTHON": "", "PATH": path})
    assert result.returncode == 1
    assert "python3 cannot import: memtrunk_benchmarks, memtrunk_memory" in result.stderr
    assert "pip install -e 'memory[local]'" in result.stderr
    assert "Python 3.12 or newer" not in result.stderr


def test_run_sh_names_the_python_version_problem(tmp_path: Path) -> None:
    path = support.isolated_bin(tmp_path, support.TOO_OLD)
    result = shell("--smoke", env={"MEMTRUNK_PYTHON": "", "PATH": path})
    assert result.returncode == 1
    assert "Python 3.12 or newer" in result.stderr
    assert "cannot import" not in result.stderr


def test_help_prints_the_usage() -> None:
    result = shell("--help")
    assert result.returncode == 0
    assert "--smoke" in result.stdout and "--allow-dirty" in result.stdout


def test_a_paid_run_without_yes_and_without_a_terminal_refuses(
    paid_setup: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, dataset = paid_setup
    status = run.main(
        [
            "--config",
            str(config),
            "--dataset",
            str(dataset),
            "--allow-dirty",
            "--runs-dir",
            str(tmp_path / "runs"),
        ]
    )
    captured = capsys.readouterr()
    assert status == 1
    assert "pass --yes" in captured.err
    assert "ingest:digest" in captured.out
    [run_dir] = (tmp_path / "runs").iterdir()
    assert not (run_dir / "run_qa.log").exists()
    assert not (run_dir / "preflight.json").exists()


def test_a_dirty_tree_is_refused_and_named_in_the_id(
    paid_setup: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config, dataset = paid_setup
    monkeypatch.setattr(run, "git_info", lambda: ("abc1234", True))
    status = run.main(
        ["--config", str(config), "--dataset", str(dataset), "--runs-dir", str(tmp_path / "runs")]
    )
    assert status == 1
    assert "--allow-dirty" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_the_run_id_has_the_date_the_commit_the_preset_and_the_flags() -> None:
    day = datetime.date(2026, 11, 23)
    assert (
        run.make_run_id(day, "abc1234", "d2v3", smoke=False, dirty=False) == "20261123-abc1234-d2v3"
    )
    assert (
        run.make_run_id(day, "abc1234", "d2v3", smoke=False, dirty=True)
        == "20261123-abc1234-d2v3-dirty"
    )
    assert (
        run.make_run_id(day, "abc1234", "a10", smoke=True, dirty=True)
        == "20261123-abc1234-a10-smoke-dirty"
    )


def git(repo: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(repo), *arguments], check=True, capture_output=True)


@support.needs_git
def test_the_tree_state_comes_from_git(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "first")
    commit, dirty = run.git_info(repo)
    assert len(commit) == 7 and dirty is False
    (repo / "a.txt").write_text("changed", encoding="utf-8")
    assert run.git_info(repo)[1] is True
    assert run.git_info(tmp_path / "no-repo") == ("unknown", True)


def test_an_unfinished_run_of_the_same_commit_is_resumed(tmp_path: Path) -> None:
    (tmp_path / "20261120-abc1234-d2v3").mkdir()
    (tmp_path / "20261121-abc1234-a10").mkdir()
    assert run.find_run(tmp_path, "20261123", "abc1234", "d2v3", smoke=False, dirty=False) == (
        "20261120-abc1234-d2v3",
        False,
    )
    assert run.find_run(tmp_path, "20261123", "def5678", "d2v3", smoke=False, dirty=False) == (
        "20261123-def5678-d2v3",
        False,
    )
    assert (
        run.find_run(tmp_path, "20261123", "abc1234", "d2v3", smoke=False, dirty=True)[0]
        == "20261123-abc1234-d2v3-dirty"
    )
    (tmp_path / "20261120-abc1234-d2v3" / run.FINALIZED).write_text("x", encoding="utf-8")
    assert (
        run.find_run(tmp_path, "20261123", "abc1234", "d2v3", smoke=False, dirty=False)[1] is True
    )


def test_a_further_run_gets_a_counter() -> None:
    assert run.bump("20261120-abc1234-d2v3") == "20261120-abc1234-d2v3-2"
    assert run.bump("20261120-abc1234-d2v3-2") == "20261120-abc1234-d2v3-3"


def test_the_grid_preset_prints_the_estimate_and_does_not_start(
    paid_setup: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, dataset = paid_setup
    status = run.main(
        ["--config", str(config), "--dataset", str(dataset), "--preset", "grid", "--allow-dirty", "--yes",
         "--runs-dir", str(tmp_path / "runs")]
    )  # fmt: skip
    captured = capsys.readouterr()
    assert status == 1
    assert "grid estimate" in captured.out
    assert "not decided yet" in captured.err


def test_a_config_problem_exits_with_two(
    paid_setup: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, dataset = paid_setup
    bad = tmp_path / "bad.toml"
    bad.write_text("[reader]\nmodel = ''\n", encoding="utf-8")
    assert run.main(["--config", str(bad), "--dataset", str(dataset), "--allow-dirty"]) == 2
    assert "config problem" in capsys.readouterr().err
    assert run.main(["--allow-dirty"]) == 2


def test_a_missing_dataset_is_named(
    paid_setup: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, _ = paid_setup
    assert (
        run.main(
            ["--config", str(config), "--dataset", str(tmp_path / "none.json"), "--allow-dirty"]
        )
        == 1
    )
    assert "dataset is missing" in capsys.readouterr().err


def test_status_and_stop_without_a_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run.main(["--status", "--runs-dir", str(tmp_path)]) == 1
    assert "no run found" in capsys.readouterr().out
    assert run.main(["--stop", "--runs-dir", str(tmp_path)]) == 1
    assert "no running chain" in capsys.readouterr().out


def test_the_runner_gets_the_config_and_no_key_on_the_command_line(
    paid_setup: tuple[Path, Path], tmp_path: Path
) -> None:
    config_path, dataset = paid_setup
    preset = run.load_preset("d2v3-llm")
    config, _ = run.load_config(config_path, preset)
    arguments = run.runner_arguments(preset, config, dataset, smoke=False)
    assert "--dataset" in arguments and str(dataset) in arguments
    assert not any("not-a-real-key" in part for part in arguments)
    env = run.runner_environment(preset, config, smoke=False)
    assert env["MEMTRUNK_QA_API_KEY_FILE"].endswith("reader.key")
    assert "not-a-real-key" not in "".join(env.values())
    assert env["MEMORY_EMBEDDING_PROVIDER"] == "local"
    smoke_env = run.runner_environment(preset, None, smoke=True)
    assert (
        smoke_env.get("MEMORY_EMBEDDING_PROVIDER") != "local"
        or "MEMORY_EMBEDDING_PROVIDER" in os.environ
    )
