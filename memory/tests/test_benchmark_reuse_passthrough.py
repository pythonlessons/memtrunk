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


def test_the_reuse_option_takes_auto_partial_or_never_and_nothing_else() -> None:
    assert options().reuse is None
    for value in ("auto", "partial", "never"):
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
    partial = run_script.environment_record(preset_with("--reuse", "partial"), None, smoke=True)
    assert partial["forwarded_options"] == {"--reuse": "partial"}


@pytest.mark.parametrize("value", ["auto", "partial", "never"])
def test_each_reuse_value_reaches_the_qa_command_line_unchanged(value: str) -> None:
    arguments = run_script.runner_arguments(preset_with("--reuse", value), None, None, smoke=True)
    assert arguments.count("--reuse") == 1
    assert arguments[arguments.index("--reuse") + 1] == value


def fake_chain(monkeypatch: pytest.MonkeyPatch, code: int, stderr: str) -> list[list[str]]:
    seen: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, code, stdout="", stderr=stderr)

    monkeypatch.setattr(run_script.subprocess, "run", fake_run)
    return seen


REFUSAL_TEXT = "REFUSED: --reuse auto does not build cases.\n== refused by the reuse guard: x"


def test_a_start_that_run_qa_refuses_with_20_raises_the_refusal_with_the_text_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_chain(monkeypatch, 20, REFUSAL_TEXT)
    with pytest.raises(run_script.ReuseRefused) as raised:
        run_script.start_chain(
            tmp_path / "run", preset_with(), None, None, run_script.Console(),
            smoke=True, max_tokens=None,
        )  # fmt: skip
    assert str(raised.value) == REFUSAL_TEXT
    assert isinstance(raised.value, run_script.RunFailed)
    assert capsys.readouterr().out == ""


def test_a_start_that_fails_with_another_status_is_a_plain_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for code in (1, 2, 19, 21):
        fake_chain(monkeypatch, code, "boom")
        with pytest.raises(run_script.RunFailed) as raised:
            run_script.start_chain(
                tmp_path / "run", preset_with(), None, None, run_script.Console(),
                smoke=True, max_tokens=None,
            )  # fmt: skip
        assert not isinstance(raised.value, run_script.ReuseRefused)
        assert f"status {code}" in str(raised.value)


def test_the_wait_for_a_chain_raises_the_refusal_that_the_marker_holds(tmp_path: Path) -> None:
    (tmp_path / "REUSE_REFUSED").write_text(REFUSAL_TEXT + "\n", encoding="utf-8")
    with pytest.raises(run_script.ReuseRefused) as raised:
        run_script.wait_for_chain(tmp_path, run_script.Console(), poll=0.01)
    assert str(raised.value) == REFUSAL_TEXT


def test_a_finished_run_is_never_taken_for_a_refused_one(tmp_path: Path) -> None:
    (tmp_path / "REUSE_REFUSED").write_text("old\n", encoding="utf-8")
    (tmp_path / "DONE").write_text("done\n", encoding="utf-8")
    run_script.wait_for_chain(tmp_path, run_script.Console(), poll=0.01)


def test_the_command_line_exits_with_20_and_prints_the_refusal_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(args: argparse.Namespace) -> int:
        raise run_script.ReuseRefused(REFUSAL_TEXT)

    monkeypatch.setattr(run_script, "run", refuse)
    code = run_script.main(
        ["--benchmark", "longmemeval", "--smoke", "--preset", "d2v3-llm"],
        default_benchmark="longmemeval",
    )
    captured = capsys.readouterr()
    assert code == run_script.REUSE_REFUSED_EXIT == 20
    assert captured.err == REFUSAL_TEXT + "\n" and captured.out == ""
    assert captured.err.count("REFUSED:") == 1 and "run.sh: " not in captured.err


def test_the_other_exit_codes_of_the_command_line_do_not_move(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for error, expected in (
        (run_script.RunFailed("x"), 1),
        (run_script.UserStopped("x"), 130),
    ):

        def fail(args: argparse.Namespace, error: Exception = error) -> int:
            raise error

        monkeypatch.setattr(run_script, "run", fail)
        code = run_script.main(
            ["--benchmark", "longmemeval", "--smoke", "--preset", "d2v3-llm"],
            default_benchmark="longmemeval",
        )
        assert code == expected
        assert capsys.readouterr().err == "run.sh: x\n"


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


CONFIG = """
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


def paid_request(tmp_path: Path, *extra: str) -> list[str]:
    key = tmp_path / "reader.key"
    key.write_text("not-a-real-key\n", encoding="utf-8")
    key.chmod(0o600)
    config = tmp_path / "llms.toml"
    config.write_text(CONFIG.format(key=key), encoding="utf-8")
    dataset = tmp_path / "longmemeval.json"
    dataset.write_text("[]", encoding="utf-8")
    return [
        "--benchmark", "longmemeval", "--preset", "llm", "--config", str(config),
        "--dataset", str(dataset), "--runs-dir", str(tmp_path / "runs"),
        "--results-dir", str(tmp_path / "results"), "--yes", *extra,
    ]  # fmt: skip


def spy_steps(monkeypatch: pytest.MonkeyPatch, *, refuse: bool = False) -> list[str]:
    """Replace every step of a paid start with a spy that writes its name, in call order."""
    order: list[str] = []

    def spy(name: str, *, raises: Exception | None = None) -> Any:
        def step(*args: Any, **kwargs: Any) -> None:
            order.append(name)
            if raises is not None:
                raise raises

        return step

    monkeypatch.setattr(run_script, "git_info", lambda *args, **kwargs: ("abc1234", False))
    refusal = run_script.ReuseRefused(REFUSAL_TEXT) if refuse else None
    for name, step in (
        ("check", "check_reuse"), ("estimate", "run_estimate"), ("confirm", "confirm"),
        ("preflight", "run_preflight"), ("start", "start_chain"), ("wait", "wait_for_chain"),
        ("finalize", "finalize"),
    ):  # fmt: skip
        monkeypatch.setattr(
            run_script, step, spy(name, raises=refusal if name == "check" else None)
        )
    return order


def test_a_refused_request_returns_20_before_the_estimate_the_prompt_and_the_paid_preflight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    order = spy_steps(monkeypatch, refuse=True)
    code = run_script.main(
        [*paid_request(tmp_path), "--shard", "1/2"], default_benchmark="longmemeval"
    )
    assert code == 20 and order == ["check"]
    captured = capsys.readouterr()
    assert captured.err == REFUSAL_TEXT + "\n" and "Start the run?" not in captured.out
    (marker,) = (tmp_path / "runs").glob("*/REUSE_REFUSED")
    assert marker.read_text(encoding="utf-8") == REFUSAL_TEXT + "\n"


def test_a_request_that_passes_the_check_keeps_the_order_of_the_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    order = spy_steps(monkeypatch)
    code = run_script.main(
        [*paid_request(tmp_path), "--shard", "1/2"], default_benchmark="longmemeval"
    )
    assert code == 0
    assert order == ["check", "estimate", "confirm", "preflight", "start", "wait"]


def test_the_reuse_check_option_runs_the_check_only_and_makes_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    order = spy_steps(monkeypatch)
    code = run_script.main(
        [*paid_request(tmp_path), "--shard", "1/2", "--reuse-check"],
        default_benchmark="longmemeval",
    )
    captured = capsys.readouterr()
    assert code == 0 and order == ["check"] and captured.out == "" and captured.err == ""
    assert not (tmp_path / "runs").exists() and not (tmp_path / "results").exists()


def test_the_reuse_check_option_exits_20_with_the_refusal_and_makes_no_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    order = spy_steps(monkeypatch, refuse=True)
    code = run_script.main(
        [*paid_request(tmp_path), "--shard", "1/2", "--reuse-check"],
        default_benchmark="longmemeval",
    )
    captured = capsys.readouterr()
    assert code == 20 and order == ["check"]
    assert captured.err == REFUSAL_TEXT + "\n" and captured.out == ""
    assert not (tmp_path / "runs").exists() and not (tmp_path / "results").exists()


def test_the_reuse_check_option_of_a_retrieval_preset_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    order = spy_steps(monkeypatch)
    code = run_script.main(
        ["--benchmark", "longmemeval", "--preset", "retrieval-gate-on", "--smoke", "--reuse-check"],
        default_benchmark="longmemeval",
    )
    assert code == 1 and order == []
    assert "--reuse-check is an option of the QA presets" in capsys.readouterr().err


def test_a_retrieval_start_runs_no_reuse_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    order = spy_steps(monkeypatch)
    code = run_script.main(
        [
            "--benchmark", "longmemeval", "--preset", "retrieval-gate-on", "--smoke",
            "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results"),
        ],
        default_benchmark="longmemeval",
    )  # fmt: skip
    assert code == 0 and order == ["start", "wait", "finalize"]


def test_the_check_runs_the_runner_with_the_arguments_of_a_chain_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = fake_subprocess(monkeypatch)
    preset = preset_with("--reuse", "partial", "--stores-dir", STORES)
    run_script.check_reuse(
        tmp_path / "run", preset, None, None, smoke=True, max_tokens=5, shard=(1, 2)
    )
    run_script.start_chain(
        tmp_path / "run", preset, None, None, run_script.Console(), smoke=True, max_tokens=5,
        shard=(1, 2),
    )  # fmt: skip
    check, chain = seen[0], seen[1]
    assert check[2:3] == ["memtrunk_benchmarks.qa_bench"]
    shared = run_script.chain_arguments(preset, None, None, smoke=True, max_tokens=5, shard=(1, 2))
    assert check[3 : 3 + len(shared)] == shared
    assert chain[3:] == shared
    assert check[3 + len(shared) :] == [
        "--stages", "ingest", "--out", str(tmp_path / "run"), "--resume", "--reuse-preflight",
    ]  # fmt: skip
    assert not (tmp_path / "run").exists()


def test_the_check_raises_the_refusal_for_20_and_a_plain_failure_for_any_other_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_chain(monkeypatch, 20, REFUSAL_TEXT)
    with pytest.raises(run_script.ReuseRefused) as raised:
        run_script.check_reuse(
            tmp_path / "run", preset_with(), None, None, smoke=True, max_tokens=None
        )
    assert str(raised.value) == REFUSAL_TEXT
    for code in (1, 2, 21):
        fake_chain(monkeypatch, code, "boom")
        with pytest.raises(run_script.RunFailed, match=f"status {code}") as plain:
            run_script.check_reuse(
                tmp_path / "run", preset_with(), None, None, smoke=True, max_tokens=None
            )
        assert not isinstance(plain.value, run_script.ReuseRefused)


def test_the_usage_text_of_the_runner_names_the_reuse_check_option() -> None:
    text = run_script.build_parser().format_help()
    assert "--reuse-check" in text and "exit code 20" in text and "writes nothing" in text
