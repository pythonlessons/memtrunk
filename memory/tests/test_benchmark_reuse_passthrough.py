"""The options --reuse and --stores-dir in the preset runner and in the shard launcher.

The preset runner takes the two options and passes them on to qa_bench. It shows them in
``run_env.json`` without a path. A retrieval preset refuses them. No test starts a run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests import locomo_benchmark_support as support
from tests.test_public_qa_shards import LAUNCHER, shell

support.require_folder()
run_script = support.load_script("bench_run")

PRESET = "d2v3-llm"
STORES = "/data/memtrunk-bench/private-stores"


def options(*argv: str) -> argparse.Namespace:
    return run_script.build_parser().parse_args(["--preset", PRESET, *argv])


def preset_with(*argv: str) -> Any:
    return dataclasses.replace(
        run_script.load_preset(PRESET), forwarded=run_script.forwarded_arguments(options(*argv))
    )


def test_the_reuse_option_takes_auto_or_never_and_nothing_else() -> None:
    assert options().reuse is None
    for value in ("auto", "never"):
        assert options("--reuse", value).reuse == value
    for value in ("always", "off", ""):
        with pytest.raises(SystemExit):
            options("--reuse", value)


def test_the_stores_option_takes_an_absolute_path_or_a_home_path() -> None:
    assert options().stores_dir is None
    for value in (STORES, "~/stores"):
        assert options("--stores-dir", value).stores_dir == value
    for value in ("stores", "./stores", ""):
        with pytest.raises(SystemExit):
            options("--stores-dir", value)


def test_the_default_forwards_nothing_and_each_option_keeps_its_place() -> None:
    assert run_script.forwarded_arguments(options()) == ()
    forwarded = run_script.forwarded_arguments(
        options("--stores-dir", STORES, "--reuse", "never", "--embedding-cache", "off")
    )
    assert forwarded == (
        "--embedding-cache", "off", "--reuse", "never", "--stores-dir", STORES,
    )  # fmt: skip


def test_the_options_reach_the_qa_command_line_once() -> None:
    preset = preset_with("--reuse", "never", "--stores-dir", STORES)
    arguments = run_script.runner_arguments(preset, None, None, smoke=True)
    assert arguments[-4:] == ["--reuse", "never", "--stores-dir", STORES]
    assert arguments.count("--reuse") == arguments.count("--stores-dir") == 1
    plain = run_script.runner_arguments(preset_with(), None, None, smoke=True)
    assert "--reuse" not in plain and "--stores-dir" not in plain


def test_the_environment_record_shows_the_choice_and_hides_the_path() -> None:
    record = run_script.environment_record(
        preset_with("--reuse", "never", "--stores-dir", STORES, "--embedding-cache", "off"),
        None,
        smoke=True,
    )
    assert record["forwarded_options"] == {
        "--embedding-cache": "off",
        "--reuse": "never",
        "--stores-dir": "<set>",
    }
    assert "private-stores" not in json.dumps(record)
    only_auto = run_script.environment_record(preset_with("--reuse", "auto"), None, smoke=True)
    assert only_auto["forwarded_options"] == {"--reuse": "auto"}


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--reuse", "never"], "--reuse is an option of the QA presets, not of retrieval-gate-on"),
        (["--stores-dir", STORES], "--stores-dir is an option of the QA presets"),
        (
            ["--embedding-cache", "off", "--reuse", "never", "--stores-dir", STORES],
            "--embedding-cache, --reuse, --stores-dir are options of the QA presets, "
            "not of retrieval-gate-on",
        ),
    ],
)
def test_a_retrieval_preset_refuses_the_options_and_names_every_one(
    capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    code = run_script.main(
        ["--benchmark", "longmemeval", "--smoke", "--preset", "retrieval-gate-on", *argv],
        default_benchmark="longmemeval",
    )
    assert code == 1
    assert message in capsys.readouterr().err


def fake_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(run_script.subprocess, "run", fake_run)
    return seen


def test_every_qa_command_of_the_chain_gets_the_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = fake_subprocess(monkeypatch)
    preset = preset_with("--reuse", "never", "--stores-dir", STORES)
    console = run_script.Console()
    run_script.start_chain(
        tmp_path / "run", preset, None, None, console, smoke=True, max_tokens=None
    )
    run_script.copy_corpus(
        tmp_path / "run", tmp_path / "source", preset, None, None, console, smoke=True
    )
    run_script.run_estimate(tmp_path / "run", preset, None, tmp_path / "data.json", console)
    assert len(seen) == 3
    for command in seen:
        position = command.index("--reuse")
        assert command[position : position + 2] == ["--reuse", "never"]
        assert command[command.index("--stores-dir") + 1] == STORES
    assert "--from-run" in seen[1] and "--estimate" in seen[2]


def test_the_shard_launcher_gives_the_options_to_every_shard_and_to_the_merge(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    arguments = [
        "--dry-run", "--auto-merge", "--config", "c.toml", "--preset", "llm",
        "--runs-dir", str(runs), "--shards", "3", "--reuse", "never", "--stores-dir", STORES,
    ]  # fmt: skip
    done = shell(LAUNCHER, *arguments)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    for index in (1, 2, 3):
        assert any(
            f"--preset llm --runs-dir {runs} --config c.toml --reuse never --stores-dir {STORES} "
            f"--yes --stop-file {runs}/shard-logs/STOP --shard {index}/3" in line
            for line in lines
        )
        assert any(
            f"--supervise {index} " in line and f"--reuse never --stores-dir {STORES}" in line
            for line in lines
        )
    merge = shell(
        LAUNCHER, "--dry-run", "--merge", "--preset", "llm", "--runs-dir", str(runs),
        "--shards", "3", "--reuse", "auto",
    )  # fmt: skip
    assert "--reuse auto --yes --merge-shards 3" in merge.stdout
