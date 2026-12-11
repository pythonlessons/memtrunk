#!/usr/bin/env python3
"""The steps behind ``run.sh``: validate, estimate, ask, preflight, run, export and verify.

Run it through the ``run.sh`` of a benchmark folder. That script checks Python and the install and fetches the dataset
first. This module holds no secret: the key stays in the file that the config names, and the runner
reads the file itself.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import bench_stats as stats
import collect_env
import export_run
import render_results
import spend_watch
import stats_util
import tables
import verify_results
from bench_profile import LOCOMO, PROFILES, REPOSITORY, Profile

PRESETS = LOCOMO.folder / "config" / "presets"
RUN_QA = REPOSITORY / "memtrunk_benchmarks" / "run_qa.sh"
RETRIEVAL_MODULE_VARIABLE = "MEMTRUNK_QA_MODULE"
RUNNER = "python -m memtrunk_benchmarks.qa_bench"
OWNED_OPTIONS = frozenset(
    {
        "--out", "--dataset", "--benchmark", "--smoke", "--yes", "--resume", "--stages",
        "--preflight", "--estimate", "--from-run", "--max-total-tokens", "--reader-effort",
        "--judge-effort", "--require-preflight",
    }
)  # fmt: skip
RUNNERS = ("run_qa", "grid", "retrieval")
PROTOCOLS = ("anthropic", "openai")
AUTH_STYLES = ("x-api-key", "bearer")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
ROLE_KEYS = {
    "protocol", "base_url", "key_file", "model", "auth_style", "max_tokens", "effort",
    "price_in", "price_out",
}  # fmt: skip
READER_ENV = {
    "protocol": "MEMTRUNK_QA_PROTOCOL",
    "base_url": "MEMTRUNK_QA_BASE_URL",
    "key_file": "MEMTRUNK_QA_API_KEY_FILE",
    "model": "MEMTRUNK_QA_READER_MODEL",
    "auth_style": "MEMTRUNK_QA_AUTH_STYLE",
    "max_tokens": "MEMTRUNK_QA_READER_MAX_TOKENS",
}
JUDGE_ENV = {
    "protocol": "MEMTRUNK_QA_JUDGE_PROTOCOL",
    "base_url": "MEMTRUNK_QA_JUDGE_BASE_URL",
    "key_file": "MEMTRUNK_QA_JUDGE_API_KEY_FILE",
    "model": "MEMTRUNK_QA_JUDGE_MODEL",
    "auth_style": "MEMTRUNK_QA_JUDGE_AUTH_STYLE",
    "max_tokens": "MEMTRUNK_QA_JUDGE_MAX_TOKENS",
}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
URL = re.compile(r"https?://[^\s\x00-\x1f\x7f]+")
STRAY_PREFIXES = ("MEMORY_", "MEMTRUNK_QA_")
KEPT_VARIABLES = frozenset(
    {"MEMORY_LOCAL_EMBEDDER_CACHE_DIR", "MEMORY_EMBEDDING_CACHE_PATH", "MEMTRUNK_QA_PYTHON"}
)
HIDDEN_SUFFIXES = ("_BASE_URL", "_API_KEY_FILE", "_PYTHON", "_CACHE_DIR", "_CACHE_PATH")
FINALIZED = "FINALIZED"
REUSE_REFUSED = "REUSE_REFUSED"
REUSE_REFUSED_EXIT: Final = 20


def scratch_prefix(profile: Profile) -> str:
    return f"memtrunk-{profile.name}-smoke-"


class ConfigError(Exception):
    """The config or the preset has problems. ``problems`` lists all of them."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class RunFailed(Exception):
    """A step of the run failed. The message says what to do."""


class UserStopped(RunFailed):
    """The user closed the prompt or pressed Ctrl-C. Nothing was started."""


class ReuseRefused(RunFailed):
    """The reuse guard of the runner refused the run. The message holds the reasons and the ways out."""


def check_name(value: str, what: str) -> str:
    """A name that becomes a file name: letters, digits, dot, underscore and dash only."""
    if not NAME.fullmatch(value):
        raise ConfigError(
            [f"the {what} {value!r} is not allowed: use letters, digits, '.', '_' and '-', "
             "and start with a letter or a digit"]
        )  # fmt: skip
    return value


@dataclass(frozen=True, slots=True)
class Preset:
    name: str
    runner: str
    args: tuple[str, ...]
    env: Mapping[str, str]
    from_preset: str | None = None
    only_gate_differs: bool = True
    allow_model_difference: bool = False
    forwarded: tuple[str, ...] = ()

    @property
    def consolidates(self) -> bool:
        return "--consolidate" in self.args

    @property
    def mode(self) -> str:
        """``llm`` when the preset consolidates, else ``raw``."""
        return "llm" if self.consolidates else "raw"


def load_preset(name: str, directory: Path | None = None, profile: Profile = LOCOMO) -> Preset:
    check_name(name, "preset name")
    directory = directory or profile.folder / "config" / "presets"
    path = directory / f"{name}.toml"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in directory.glob("*.toml")))
        raise ConfigError([f"unknown preset {name!r}; the presets are: {known}"])
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    problems = []
    if data.get("name") != name:
        problems.append(f"{path.name}: name must be {name!r}")
    if data.get("runner") not in RUNNERS:
        problems.append(f"{path.name}: runner must be one of {', '.join(RUNNERS)}")
    args, env = data.get("args"), data.get("env", {})
    if not (isinstance(args, list) and all(isinstance(a, str) for a in args)):
        problems.append(f"{path.name}: args must be a list of strings")
    elif owned := OWNED_OPTIONS & set(args):
        problems.append(f"{path.name}: run.sh sets {', '.join(sorted(owned))}: remove it from args")
    if not (isinstance(env, dict) and all(isinstance(v, str) for v in env.values())):
        problems.append(f"{path.name}: [env] must hold strings")
    twin = data.get("from_preset")
    if twin is not None and not (
        isinstance(twin, str) and NAME.fullmatch(twin) and data.get("runner") == "run_qa"
    ):
        problems.append(
            f"{path.name}: from_preset must name a preset, and the runner must be run_qa"
        )
    only_gate_differs = data.get("only_gate_differs", True)
    if not isinstance(only_gate_differs, bool) or (twin is None and "only_gate_differs" in data):
        problems.append(f"{path.name}: only_gate_differs must be a boolean, and needs from_preset")
    allow_model_difference = data.get("allow_model_difference", False)
    if not isinstance(allow_model_difference, bool) or (
        twin is None and "allow_model_difference" in data
    ):
        problems.append(
            f"{path.name}: allow_model_difference must be a boolean, and needs from_preset"
        )
    elif allow_model_difference and only_gate_differs is True:
        problems.append(
            f"{path.name}: allow_model_difference needs only_gate_differs = false: "
            "a twin differs in the gate only"
        )
    if problems:
        raise ConfigError(problems)
    preset = Preset(
        name,
        data["runner"],
        tuple(data["args"]),
        dict(env),
        twin,
        only_gate_differs=only_gate_differs,
        allow_model_difference=allow_model_difference,
    )
    if preset.runner == "retrieval" and not profile.retrieval_module:
        raise ConfigError([f"{path.name}: {profile.title} has no retrieval runner"])
    return preset_mode_problems(preset, path.name, profile.presets.get(name))


def preset_mode_problems(preset: Preset, file_name: str, declared: str | None = None) -> Preset:
    """A preset must make the mode that it declares.

    The profile declares the mode of each of its presets. Without a declaration, a name that ends
    in ``-raw`` must not consolidate and a name that ends in ``-llm`` must. A raw preset must not
    set a MEMORY_SUMMARIZER_* variable: the runner stops on one."""
    problems = []
    if preset.name.endswith("-raw") and preset.consolidates:
        problems.append(f"{file_name}: a -raw preset must not pass --consolidate")
    if preset.name.endswith("-llm") and not preset.consolidates:
        problems.append(f"{file_name}: a -llm preset must pass --consolidate")
    if preset.runner == "retrieval" and preset.consolidates:
        problems.append(f"{file_name}: a retrieval preset must not pass --consolidate")
    if not problems and declared is not None and declared != preset.mode:
        problems.append(
            f"{file_name}: the profile declares this preset as {declared}, but "
            f"{'--consolidate makes' if preset.consolidates else 'the missing --consolidate makes'} "
            f"it {preset.mode}"
        )
    if (declared or preset.mode) == "raw" and (
        found := [k for k in preset.env if k.startswith("MEMORY_SUMMARIZER_")]
    ):
        problems.append(f"{file_name}: a raw preset must not set {', '.join(sorted(found))}")
    if problems:
        raise ConfigError(problems)
    return preset


def render_command(
    preset: Preset, dataset: str = "locomo10.json", profile: Profile = LOCOMO
) -> str:
    """The command line that a preset stands for, as the README of the benchmark prints it."""
    env = [f"{key}={shlex.quote(value)}" for key, value in sorted(preset.env.items())]
    if preset.runner == "retrieval":
        runner = ["python", "-m", str(profile.retrieval_module), "--dataset", dataset, *preset.args]
    else:
        runner = [
            *RUNNER.split(),
            "--benchmark",
            profile.qa_benchmark,
            "--dataset",
            dataset,
            *preset.args,
        ]
    return " ".join([*env, *(shlex.quote(part) for part in runner)])


REUSE_CHOICES: Final = ("auto", "partial", "never")
PASSTHROUGH: Final[tuple[tuple[str, str, frozenset[str]], ...]] = (
    ("embedding_cache", "--embedding-cache", frozenset({"off"})),
    ("reuse", "--reuse", frozenset(REUSE_CHOICES)),
    ("stores_dir", "--stores-dir", frozenset()),
)
"""The options of run.sh that go to qa_bench as a flag and one value. The set holds the values
that ``run_env.json`` shows as they are. Any other value shows as ``<set>``, because it is a path."""


def forwarded_arguments(args: argparse.Namespace) -> tuple[str, ...]:
    """The options of run.sh that go to qa_bench as they are, each as a flag and its value."""
    return tuple(
        part
        for dest, flag, _ in PASSTHROUGH
        if (value := getattr(args, dest, None)) is not None
        for part in (flag, value)
    )


def smoke_args(args: Sequence[str]) -> list[str]:
    """The preset args for the offline stub path: the gate needs the local model, so it goes with
    its packer mode."""
    out = list(args)
    for flag in ("--selection", "--packer-mode"):
        for index in range(len(out) - 1):
            if out[index] == flag:
                del out[index : index + 2]
                break
    return out


@dataclass(frozen=True, slots=True)
class Config:
    reader: Mapping[str, Any]
    judge: Mapping[str, Any]

    def env(self) -> dict[str, str]:
        """The MEMTRUNK_QA_* variables of the run."""
        out: dict[str, str] = {}
        for key, name in READER_ENV.items():
            if key in self.reader:
                out[name] = str(self.reader[key])
        for key, name in JUDGE_ENV.items():
            if key == "model" or (key in self.judge and self.judge[key] != self.reader.get(key)):
                out[name] = str(self.judge[key])
        return out

    def effort_args(self) -> list[str]:
        flags = (("--reader-effort", self.reader), ("--judge-effort", self.judge))
        return [part for flag, role in flags if "effort" in role for part in (flag, role["effort"])]

    def price_args(self) -> list[str]:
        """The price options of the estimate. The summarizer uses the reader prices."""
        out = []
        for role, source in (
            ("reader", self.reader),
            ("judge", self.judge),
            ("summarizer", self.reader),
        ):
            if "price_in" in source and "price_out" in source:
                out += ["--price-in", f"{role}={source['price_in']}"]
                out += ["--price-out", f"{role}={source['price_out']}"]
        return out

    def prices(self) -> list[str]:
        """The ``--price`` options of ``export_run.py``."""
        return [
            f"{role}={source['price_in']},{source['price_out']}"
            for role, source in (
                ("reader", self.reader),
                ("judge", self.judge),
                ("summarizer", self.reader),
            )
            if "price_in" in source and "price_out" in source
        ]

    def hosts(self) -> list[str]:
        return export_run.endpoint_hosts(
            [
                h
                for role in (self.reader, self.judge)
                if (h := export_run.host_of(role.get("base_url", "")))
            ]
        )


def _role_problems(name: str, role: Mapping[str, Any], *, required: Sequence[str]) -> list[str]:
    problems = [f"[{name}] {key} is missing or empty" for key in required if not role.get(key)]
    problems += [f"[{name}] unknown field {key!r}" for key in sorted(set(role) - ROLE_KEYS)]
    if (value := role.get("protocol")) is not None and value not in PROTOCOLS:
        problems.append(f"[{name}] protocol must be one of {', '.join(PROTOCOLS)}")
    if (value := role.get("auth_style")) is not None and value not in AUTH_STYLES:
        problems.append(f"[{name}] auth_style must be one of {', '.join(AUTH_STYLES)}")
    if (value := role.get("effort")) is not None and value not in EFFORTS:
        problems.append(f"[{name}] effort must be one of {', '.join(EFFORTS)}")
    if (value := role.get("max_tokens")) is not None and not (isinstance(value, int) and value > 0):
        problems.append(f"[{name}] max_tokens must be a positive whole number")
    for key in ("price_in", "price_out"):
        if (value := role.get(key)) is not None and not (
            isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
        ):
            problems.append(f"[{name}] {key} must be a number of 0 or more")
    if ("price_in" in role) != ("price_out" in role):
        problems.append(f"[{name}] give price_in and price_out together")
    if (url := role.get("base_url")) and not URL.fullmatch(str(url)):
        problems.append(
            f"[{name}] base_url must start with https:// or http:// and hold no space "
            "or control character"
        )
    return problems


def _key_file(value: str) -> Path:
    return Path(value).expanduser()


def load_config(
    path: Path, preset: Preset, *, check_files: bool = True, allow_loose_key: bool = False
) -> tuple[Config, list[str]]:
    """Read and check an LLM config. Returns the config and the warnings.

    Raises ConfigError with every problem found."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError([f"cannot read the config: {exc.strerror}"]) from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError([f"the config is not valid TOML: {exc}"]) from exc
    reader, judge = data.get("reader", {}), data.get("judge", {})
    problems = [
        f"unknown table [{name}]" for name in sorted(set(data) - {"reader", "judge", "summarizer"})
    ]
    problems += _role_problems(
        "reader", reader, required=("protocol", "base_url", "key_file", "model")
    )
    problems += _role_problems("judge", judge, required=("model",))
    if (summarizer := data.get("summarizer")) is not None:
        for key in ("protocol", "base_url", "key_file", "model"):
            if summarizer.get(key) != reader.get(key):
                problems.append(
                    f"[summarizer] {key} must equal the reader value: the runner uses the reader "
                    "endpoint and model for the summarizer"
                )
    if preset.consolidates and reader.get("protocol") not in (None, "anthropic"):
        problems.append("[reader] protocol must be anthropic: the consolidated ingest needs it")
    if judge.get("base_url") not in (None, reader.get("base_url")) and not judge.get("key_file"):
        problems.append(
            "[judge] key_file is required when the judge base_url differs from the reader"
        )
    warnings = []
    for name, role in (("reader", reader), ("judge", judge)):
        if not (value := role.get("key_file")) or not check_files:
            continue
        key_path = _key_file(str(value))
        if not key_path.is_file():
            problems.append(f"[{name}] key_file {str(value)!r} does not exist or is not a file")
        elif key_path.stat().st_mode & 0o077:
            message = (
                f"[{name}] key_file {str(value)!r} is readable by other users: "
                f"run: chmod 600 {shlex.quote(str(key_path))}"
            )
            if allow_loose_key:
                warnings.append(message + " (the runner refuses such a file too)")
            else:
                problems.append(message + " (or pass --allow-loose-key)")
    if problems:
        raise ConfigError(problems)
    expanded = {
        name: {
            **role,
            **({"key_file": str(_key_file(str(role["key_file"])))} if "key_file" in role else {}),
        }
        for name, role in (("reader", reader), ("judge", judge))
    }
    return Config(expanded["reader"], expanded["judge"]), warnings


def git_info(repo: Path = REPOSITORY) -> tuple[str, bool]:
    """The short commit and whether the work tree has changes. ``unknown`` counts as dirty."""
    commit = collect_env.git(repo, "rev-parse", "--short=7", "HEAD")
    dirty = collect_env.git_dirty(repo)
    return commit or "unknown", dirty is None or dirty or not commit


def make_run_id(
    date: datetime.date, commit: str, preset: str, *, smoke: bool, dirty: bool,
    shard: tuple[int, int] | None = None,
) -> str:  # fmt: skip
    tag = f"-shard{shard[0]}of{shard[1]}" if shard else ""
    return f"{date:%Y%m%d}-{commit}-{preset}{tag}{'-smoke' if smoke else ''}{'-dirty' if dirty else ''}"


def find_run(
    runs_dir: Path, today: str, commit: str, preset: str, *, smoke: bool, dirty: bool,
    shard: tuple[int, int] | None = None,
) -> tuple[str, bool]:  # fmt: skip
    """The run id to use and whether it already finished.

    An unfinished run of the same commit and preset is resumed, even after midnight."""
    suffix = make_run_id(
        datetime.date(2000, 1, 1), commit, preset, smoke=smoke, dirty=dirty, shard=shard
    )[8:]
    pattern = re.compile(rf"^\d{{8}}{re.escape(suffix)}(-\d+)?$")
    found = (
        sorted(p for p in runs_dir.iterdir() if pattern.match(p.name)) if runs_dir.is_dir() else []
    )
    if found:
        latest = found[-1]
        return latest.name, (latest / FINALIZED).is_file()
    return f"{today}{suffix}", False


def bump(run_id: str) -> str:
    """The id of a further run of the same commit and preset: a counter at the end."""
    head, _, tail = run_id.rpartition("-")
    return f"{head}-{int(tail) + 1}" if tail.isdigit() else f"{run_id}-2"


class Console:
    """Print to the terminal and append to the log of the run."""

    def __init__(self, log: Path | None = None) -> None:
        self.log = log

    def say(self, text: str = "") -> None:
        print(text, flush=True)
        if self.log is not None:
            with self.log.open("a", encoding="utf-8") as handle:
                handle.write(text + "\n")


def configured_variables(preset: Preset, config: Config | None, *, smoke: bool) -> dict[str, str]:
    """The MEMORY_* and MEMTRUNK_QA_* variables that the preset and the config set."""
    if smoke:
        return {}
    return dict(preset.env) | (config.env() if config is not None else {})


def ignored_variables(preset: Preset, config: Config | None, *, smoke: bool) -> list[str]:
    """Inherited MEMORY_* and MEMTRUNK_QA_* variables that the run drops.

    They would change what a preset measures without a trace in the result."""
    configured = configured_variables(preset, config, smoke=smoke)
    return sorted(
        name
        for name in os.environ
        if name.startswith(STRAY_PREFIXES) and name not in KEPT_VARIABLES | configured.keys()
    )


def runner_environment(preset: Preset, config: Config | None, *, smoke: bool) -> dict[str, str]:
    dropped = set(ignored_variables(preset, config, smoke=smoke))
    env = {name: value for name, value in os.environ.items() if name not in dropped}
    env |= configured_variables(preset, config, smoke=smoke)
    env["MEMTRUNK_QA_PYTHON"] = sys.executable
    return env


def environment_record(
    preset: Preset, config: Config | None, *, smoke: bool, tree: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The variables of the runner for the result. Paths and hosts show as ``<set>``.

    A shard also records its tree: the merge refuses shards of two trees."""
    env = runner_environment(preset, config, smoke=smoke)
    names = {name for name in env if name.startswith(STRAY_PREFIXES)}
    variables = {
        name: "<set>" if name.endswith(HIDDEN_SUFFIXES) else env[name] for name in sorted(names)
    }
    plain = {flag: shown for _, flag, shown in PASSTHROUGH}
    forwarded = {
        flag: value if value in plain[flag] else "<set>"
        for flag, value in zip(preset.forwarded[::2], preset.forwarded[1::2], strict=True)
    }
    return {
        "variables": variables,
        **({"forwarded_options": forwarded} if forwarded else {}),
        "ignored_inherited": ignored_variables(preset, config, smoke=smoke),
        **({"tree": dict(tree)} if tree else {}),
    }


def runner_arguments(
    preset: Preset,
    config: Config | None,
    dataset: Path | None,
    *,
    smoke: bool,
    efforts: bool = True,
    profile: Profile = LOCOMO,
    shard: tuple[int, int] | None = None,
) -> list[str]:
    source = ["--smoke"] if smoke else ["--dataset", str(dataset)]
    args = smoke_args(preset.args) if smoke else list(preset.args)
    if preset.runner == "retrieval":
        return [*source, *args]
    effort = config.effort_args() if config is not None and efforts and not smoke else []
    part = ["--shard", f"{shard[0]}/{shard[1]}"] if shard else []
    return ["--benchmark", profile.qa_benchmark, *source, *args, *effort, *part, *preset.forwarded]


def python_module(module: str, *arguments: str) -> list[str]:
    return [sys.executable, "-m", module, *arguments]


def confirm(console: Console, *, yes: bool) -> None:
    if yes:
        return
    if not sys.stdin.isatty():
        raise RunFailed(
            "this is a paid run and the input is not a terminal: pass --yes to start it"
        )
    try:
        answer = input("Start the run? [y/N] ")
    except (EOFError, KeyboardInterrupt) as exc:
        raise UserStopped("stopped: nothing was started") from exc
    if answer.strip().lower() not in ("y", "yes"):
        raise UserStopped("stopped: nothing was started")


def lock_holder(run_dir: Path) -> int | None:
    """The process id of the live chain of a run directory, or None."""
    try:
        holder = int(os.readlink(run_dir / ".run_qa.lock"))
        os.kill(holder, 0)
    except (OSError, ValueError):
        return None
    return holder


def last_stage(run_dir: Path) -> str:
    log = run_dir / "run_qa.log"
    stages = (
        re.findall(r"stage (\w+)", log.read_text(encoding="utf-8", errors="replace"))
        if log.is_file()
        else []
    )
    return stages[-1] if stages else "not started"


def row_count(path: Path) -> int:
    return sum(1 for _ in path.open("rb")) if path.is_file() else 0


def status_text(run_dir: Path) -> str:
    done = (run_dir / "DONE").is_file()
    state = (
        "finished"
        if done
        else (f"running (process {holder})" if (holder := lock_holder(run_dir)) else "not running")
    )
    counts = ", ".join(
        f"{name} {row_count(run_dir / f'{name}.jsonl')}" for name in ("recall", "read", "judge")
    )
    return f"{run_dir.name}: {state}; stage {last_stage(run_dir)}; rows: {counts}"


def wait_for_chain(run_dir: Path, console: Console, *, poll: float) -> None:
    """Wait until the chain writes DONE. Raise RunFailed when it dies first."""
    deadline = time.monotonic() + 60
    seen_alive, last, printed = False, "", 0.0
    while True:
        if (run_dir / "DONE").is_file():
            return
        if (marker := run_dir / REUSE_REFUSED).is_file():
            raise ReuseRefused(marker.read_text(encoding="utf-8", errors="replace").strip())
        if lock_holder(run_dir) is not None:
            seen_alive = True
        elif seen_alive or time.monotonic() > deadline:
            if (run_dir / "DONE").is_file():
                return
            tail = "\n".join(
                (run_dir / "run_qa.log")
                .read_text(encoding="utf-8", errors="replace")
                .splitlines()[-8:]
            )
            raise RunFailed(
                f"the chain stopped before it finished. Last log lines:\n{tail}\nRun the same command again to resume."
            )
        stage = last_stage(run_dir)
        if stage != last or time.monotonic() - printed >= 60:
            console.say(status_text(run_dir))
            last, printed = stage, time.monotonic()
        time.sleep(poll)


def refuse_when_stopped(stop_file: Path | None) -> None:
    """Refuse to start a chain while the STOP file of a shard launch exists.

    The spend watcher makes the file and then stops the live chains. A chain that started after
    the watcher looked would run with no watcher to stop it."""
    if stop_file is not None and stop_file.exists():
        raise RunFailed(f"the STOP file exists ({stop_file.name}): the chain is not started")


def chain_arguments(
    preset: Preset, config: Config | None, dataset: Path | None, *, smoke: bool,
    max_tokens: int | None, profile: Profile = LOCOMO, shard: tuple[int, int] | None = None,
) -> list[str]:  # fmt: skip
    """The options that every stage of the chain gets, and that the reuse check gets too."""
    arguments = runner_arguments(preset, config, dataset, smoke=smoke, profile=profile, shard=shard)
    if preset.runner != "retrieval":
        if not smoke:
            arguments.append("--require-preflight")
        if max_tokens is not None:
            arguments += ["--max-total-tokens", str(max_tokens)]
        arguments.append("--yes")
    return arguments


def check_reuse(
    run_dir: Path, preset: Preset, config: Config | None, dataset: Path | None,
    *, smoke: bool, max_tokens: int | None, profile: Profile = LOCOMO,
    shard: tuple[int, int] | None = None,
) -> None:  # fmt: skip
    """Run the reuse check of the runner. Raise ReuseRefused with its text when the guard refuses.

    The check makes no model call and writes nothing. A resume of a decided run passes it."""
    arguments = chain_arguments(
        preset, config, dataset, smoke=smoke, max_tokens=max_tokens, profile=profile, shard=shard
    )
    result = subprocess.run(
        python_module(
            "memtrunk_benchmarks.qa_bench", *arguments,
            "--stages", "ingest", "--out", str(run_dir), "--resume", "--reuse-preflight",
        ),
        env=runner_environment(preset, config, smoke=smoke),
        capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    if result.returncode == REUSE_REFUSED_EXIT:
        raise ReuseRefused(result.stderr.strip())
    if result.returncode:
        raise RunFailed(
            f"the reuse check failed (status {result.returncode}):\n{result.stderr.strip()}"
        )


def start_chain(
    run_dir: Path, preset: Preset, config: Config | None, dataset: Path | None, console: Console,
    *, smoke: bool, max_tokens: int | None, profile: Profile = LOCOMO,
    shard: tuple[int, int] | None = None, stop_file: Path | None = None,
) -> None:  # fmt: skip
    refuse_when_stopped(stop_file)
    arguments = chain_arguments(
        preset, config, dataset, smoke=smoke, max_tokens=max_tokens, profile=profile, shard=shard
    )
    environment = runner_environment(preset, config, smoke=smoke)
    if preset.runner == "retrieval":
        environment[RETRIEVAL_MODULE_VARIABLE] = str(profile.retrieval_module)
    result = subprocess.run(
        ["bash", str(RUN_QA), str(run_dir), *arguments],
        env=environment,
        capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    if result.returncode == REUSE_REFUSED_EXIT:
        raise ReuseRefused(result.stderr.strip())
    console.say(result.stdout.strip() or result.stderr.strip())
    if result.returncode:
        raise RunFailed(
            f"run_qa.sh refused to start (status {result.returncode}):\n{result.stderr.strip()}"
        )


def source_run(runs_dir: Path, preset: Preset, *, smoke: bool) -> Path:
    """The newest finished run of the preset that a twin preset copies its corpus from.

    The newest run is the one with the latest FINALIZED file. A tie goes to the later date, then to
    the higher number at the end of the name, then to the name. The commit hash never decides."""
    twin = str(preset.from_preset)
    pattern = re.compile(
        rf"^(\d{{8}})-[0-9a-z]+-{re.escape(twin)}{'-smoke' if smoke else ''}(-dirty)?(?:-(\d+))?$"
    )
    found = []
    for path in sorted(runs_dir.iterdir()) if runs_dir.is_dir() else []:
        if (match := pattern.match(path.name)) and (done := path / FINALIZED).is_file():
            found.append(
                (
                    (done.stat().st_mtime_ns, match.group(1), int(match.group(3) or 0), path.name),
                    path,
                )
            )
    if not found:
        raise RunFailed(
            f"the preset {preset.name} copies the corpus of a finished {twin} run, and there is none: "
            f"run the preset {twin} first, with the same --runs-dir"
        )
    return max(found)[1]


def copy_corpus(
    run_dir: Path, source: Path, preset: Preset, config: Config | None, dataset: Path | None,
    console: Console, *, smoke: bool, profile: Profile = LOCOMO,
) -> None:  # fmt: skip
    """Copy the corpus of a finished run into the new run directory. This makes no paid call."""
    arguments = runner_arguments(preset, config, dataset, smoke=smoke, profile=profile)
    result = subprocess.run(
        python_module(
            "memtrunk_benchmarks.qa_bench",
            *arguments,
            "--from-run",
            str(source),
            "--out",
            str(run_dir),
            *(["--only-gate-differs"] if preset.only_gate_differs else []),
            *(["--allow-model-difference"] if preset.allow_model_difference else []),
        ),
        env=runner_environment(preset, config, smoke=smoke),
        capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    console.say(result.stdout.strip())
    if result.returncode:
        besides = (
            "the gate"
            if preset.only_gate_differs
            else "the gate, the render and the models"
            if preset.allow_model_difference
            else "the gate and the render"
        )
        raise RunFailed(
            f"the copy of the corpus of {source.name} failed. The preset {preset.name} must use "
            f"the settings of the preset {preset.from_preset} besides "
            f"{besides}, so run the "
            f"preset {preset.from_preset} again with its own options.\n{result.stderr.strip()}"
        )


def run_estimate(
    run_dir: Path, preset: Preset, config: Config | None, dataset: Path | None, console: Console,
    profile: Profile = LOCOMO, shard: tuple[int, int] | None = None,
) -> None:  # fmt: skip
    arguments = runner_arguments(
        preset, config, dataset, smoke=False, efforts=False, profile=profile, shard=shard
    )
    arguments += ["--out", str(run_dir / "grid")] if preset.runner == "grid" else []
    price = config.price_args() if config is not None else []
    result = subprocess.run(
        python_module("memtrunk_benchmarks.qa_bench", *arguments, "--estimate", *price),
        env=runner_environment(preset, config, smoke=False),
        capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    console.say(result.stdout.rstrip())
    if result.returncode:
        raise RunFailed(f"the estimate failed:\n{result.stderr.strip()}")


def run_preflight(
    run_dir: Path, preset: Preset, config: Config, console: Console, profile: Profile = LOCOMO
) -> None:
    arguments = [
        "--preflight",
        "--out",
        str(run_dir),
        "--benchmark",
        profile.qa_benchmark,
        *config.effort_args(),
    ]
    if preset.consolidates:
        arguments.append("--consolidate")
    result = subprocess.run(
        python_module("memtrunk_benchmarks.qa_bench", *arguments),
        env=runner_environment(preset, config, smoke=False),
        capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    console.say(result.stdout.rstrip())
    if result.returncode:
        raise RunFailed(
            f"the preflight failed. Fix the endpoint, the model name or the key:\n{result.stderr.strip()}"
        )


def finalize(
    run_dir: Path, results_dir: Path, run_id: str, preset: Preset, config: Config | None,
    dataset: Path | None, console: Console, *, smoke: bool, profile: Profile = LOCOMO,
    env_report: dict[str, Any] | None = None,
) -> Path:  # fmt: skip
    """Export, verify and index a finished run. *env_report* is the record of the tree that ran it.

    Without it the record is the one of this tree."""
    if env_report is None:
        env_report = collect_env.collect(REPOSITORY, profile.name)
    (run_dir / "environment.json").write_text(
        json.dumps(env_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    prices = export_run.parse_prices(config.prices() if config is not None else [])
    final = export_run.export(
        run_dir, results_dir, run_id, dataset=dataset, smoke=smoke, env=env_report,
        preset=preset.name, prices=prices, hosts=config.hosts() if config is not None else [],
        preset_args=preset.args, preset_env=preset.env, profile=profile,
    )  # fmt: skip
    problems: list[str] = []
    verify_results.verify_run(final, problems)
    problems += _own_markdown(final)
    if problems:
        raise RunFailed("the exported result fails its own check:\n" + "\n".join(problems))
    run = json.loads((final / "run.json").read_text(encoding="utf-8"))
    rows = stats.load_questions(final)
    metrics = tables.load_metrics(final) or {}
    export_run.append_index(
        results_dir / "INDEX.md", run_id, export_run.index_row(run, rows.values(), metrics)
    )
    render_results.refresh(results_dir, profile=profile)
    (run_dir / FINALIZED).write_text(str(final) + "\n", encoding="utf-8")
    console.say(summary_text(run_id, run, rows, final, metrics, profile))
    console.say("  verified: verify_results.py found no mismatch in this result")
    return final


def _own_markdown(final: Path) -> list[str]:
    problems: list[str] = []
    verify_results.check_markdown([final / "RESULTS.md"], final.parent, problems)
    return problems


def summary_text(
    run_id: str,
    run: Mapping[str, Any],
    rows: Mapping[str, Mapping[str, Any]],
    final: Path,
    metrics: Mapping[str, Any],
    profile: Profile = LOCOMO,
) -> str:
    lines = [
        f"run {run_id}: preset {run['preset']}, reader {run['models']['reader']}, judge {run['models']['judge']}"
    ]
    for scope, (total, right) in stats.accuracy_rows(rows.values(), profile).items():
        low, high = stats.wilson(right, total)
        lines.append(
            f"  {scope:12} {right:5d} of {total:5d}  {right / total * 100:6.2f}%  [{low:.1f}, {high:.1f}]"
        )
    total = metrics["cost"]["totalUsd"]
    calls = tables.count_text(metrics["calls"]["writePathLlmCalls"])
    lines.append(
        f"  mode {metrics['run']['mode']}, write-path LLM calls {calls}, total cost "
        + (
            "n/a (no prices in the config)"
            if total["value"] is None
            else f"{total['value']:.2f} USD"
        )
    )
    if label := (metrics["run"].get("subset") or {}).get("partial"):
        lines.append(f"  partial run: {label}")
    lines.append(f"  result: {final}")
    lines.append(
        f"  check it again: python benchmarks/{profile.name}/scripts/verify_results.py --run "
        + shlex.quote(str(final))
    )
    return "\n".join(lines)


def latest_run(runs_dir: Path) -> Path | None:
    runs = (
        sorted(p for p in runs_dir.glob("*") if p.is_dir() and (p / "run_qa.log").is_file())
        if runs_dir.is_dir()
        else []
    )
    return runs[-1] if runs else None


def chain_command(pid: int) -> str:
    """The command line of a process, or an empty text when it is gone.

    ``ps`` can cut a long line when its output is not a terminal, so Linux reads /proc."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        result = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip()
    return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()


def belongs_to_run(pid: int, run_dir: Path) -> bool:
    """True when the process is the ``run_qa.sh`` chain of this run directory."""
    command = chain_command(pid)
    return "run_qa.sh" in command and run_dir.name in command


def launch_dirs(runs_dir: Path, commit: str, preset: str, count: int) -> list[Path]:
    """The shard run directories of one launch: this commit, this preset and this shard count.

    Another launch in the same runs directory has another commit, preset or count, so this
    function never names its directories."""
    pattern = re.compile(
        rf"^\d{{8}}-{re.escape(commit)}-{re.escape(preset)}-shard\d+of{count}"
        r"(-smoke)?(-dirty)?(-\d+)?$"
    )
    found = runs_dir.glob("*") if runs_dir.is_dir() else []
    return sorted(path for path in found if path.is_dir() and pattern.match(path.name))


def stop_chain(
    runs_dir: Path, run_id: str | None, console: Console, *, only: Sequence[Path] | None = None
) -> int:
    """Stop the live chain of a run, of every run in *runs_dir*, or of the runs in *only*."""
    runs = (
        [runs_dir / check_name(run_id, "run id")]
        if run_id
        else list(only)
        if only is not None
        else sorted(p for p in runs_dir.glob("*") if p.is_dir())
        if runs_dir.is_dir()
        else []
    )
    live = [(run, holder) for run in runs if (holder := lock_holder(run)) is not None]
    if not live:
        console.say("no running chain found")
        return 1
    stopped = 0
    for run, holder in live:
        if not belongs_to_run(holder, run):
            console.say(
                f"process {holder} does not belong to {run.name}: the lock is stale. "
                "Nothing was stopped."
            )
            continue
        with contextlib.suppress(ProcessLookupError, PermissionError):
            target = os.getpgid(holder) == holder
            os.killpg(holder, signal.SIGTERM) if target else os.kill(holder, signal.SIGTERM)
        for _ in range(50):
            if not belongs_to_run(holder, run):
                break
            time.sleep(0.1)
        if lock_holder(run) == holder and not belongs_to_run(holder, run):
            with contextlib.suppress(FileNotFoundError):
                (run / ".run_qa.lock").unlink()
        console.say(f"stopped {run.name} (process {holder}). Run the same command again to resume.")
        stopped += 1
    return 0 if stopped else 1


def build_parser(default_benchmark: str = "locomo") -> argparse.ArgumentParser:
    profile = PROFILES[default_benchmark]
    parser = argparse.ArgumentParser(
        prog="run.sh", description=f"Run the {profile.title} benchmark with one command."
    )
    parser.add_argument("--benchmark", choices=sorted(PROFILES), default=default_benchmark)
    parser.add_argument("--config", type=Path, help="the LLM config (see config/llms.example.toml)")
    parser.add_argument(
        "--preset",
        default=profile.default_preset,
        help=f"a file name in config/presets (default {profile.default_preset})",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="offline stub path: no key, no network"
    )
    parser.add_argument("--yes", action="store_true", help="start without asking")
    parser.add_argument(
        "--max-total-tokens", type=int, metavar="N", help="stop the run after N tokens"
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        help=f"local run directories (default benchmarks/{profile.name}/runs)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help=f"the committed results (default benchmarks/{profile.name}/results)",
    )
    parser.add_argument("--dataset", type=Path, help=f"{profile.dataset_file} (run.sh fetches it)")
    parser.add_argument(
        "--allow-loose-key",
        action="store_true",
        help="warn, not refuse, when a key file is readable by other users",
    )
    parser.add_argument(
        "--allow-dirty", action="store_true", help="run on a tree with changes: the id gets -dirty"
    )
    parser.add_argument(
        "--new", action="store_true", help="start a new run, not the finished run of this commit"
    )
    parser.add_argument(
        "--status", nargs="?", const="", metavar="RUN_ID", help="show the progress of a run"
    )
    parser.add_argument(
        "--stop", nargs="?", const="", metavar="RUN_ID", help="stop the running chain"
    )
    parser.add_argument(
        "--embedding-cache",
        type=embedding_cache_argument,
        metavar="PATH|off",
        help="the embedding cache file of qa_bench, or off. QA presets only. The default is the "
        "cache of qa_bench: MEMORY_EMBEDDING_CACHE_PATH, else the bench cache directory",
    )
    parser.add_argument(
        "--reuse",
        choices=REUSE_CHOICES,
        help="auto: load each case that a finished store of the same corpus holds, and build "
        "the rest. The run refuses to start, with exit code 20, when a finished store of the "
        "same dataset holds a case that it cannot supply. partial: load the cases that match "
        "and build the rest, with no refusal. never: build every case again, which costs "
        "money. QA presets only. The default is the default of qa_bench: auto",
    )
    parser.add_argument(
        "--reuse-check",
        action="store_true",
        help="run only the reuse check that every start runs before the estimate, then stop. Exit "
        f"code 0: the run may start. Exit code {REUSE_REFUSED_EXIT}: --reuse auto refuses it, and "
        "the refusal goes to stderr. It prints no estimate, asks nothing, makes no model call "
        "and writes nothing: no run directory, no lock, no log. QA presets only",
    )
    parser.add_argument(
        "--stores-dir",
        type=stores_dir_argument,
        metavar="DIR",
        help="the directory of the finished stores that --reuse reads: an absolute path or a "
        "path that starts with ~. QA presets only. The default is MEMTRUNK_BENCH_STORES, "
        "else ~/memtrunk-bench/stores",
    )
    parts = parser.add_mutually_exclusive_group()
    parts.add_argument(
        "--shard",
        type=shard_argument,
        metavar="I/N",
        help="run shard I of N: a share of the questions in its own run directory, not exported. "
        "Start the N shards at the same time, then join them with --merge-shards N",
    )
    parts.add_argument(
        "--merge-shards",
        type=int,
        metavar="N",
        help="join the N finished shards of this commit and preset into one run, then export it",
    )
    parser.add_argument(
        "--without-shards",
        type=int,
        nargs="+",
        default=(),
        metavar="I",
        help="with --merge-shards: leave out the named shards, which must be unfinished, and make "
        "a partial run. The run holds the questions of the other shards and carries a label",
    )
    parser.add_argument(
        "--stop-shards",
        type=int,
        metavar="N",
        help="stop the running chains of the N shards of this commit and preset (--preset), and of "
        "no other launch",
    )
    parser.add_argument(
        "--watch-spend",
        type=float,
        metavar="USD",
        help="watch the spend of the --shard-count shards of this commit and preset. When it "
        "passes USD, create --stop-file and stop every shard chain",
    )
    parser.add_argument("--shard-count", type=int, metavar="N", help="the N of --watch-spend")
    parser.add_argument(
        "--stop-file",
        type=Path,
        metavar="FILE",
        help="the file --watch-spend makes. With --shard the chain does not start while it exists",
    )
    parser.add_argument(
        "--watch-interval",
        type=float,
        default=60.0,
        metavar="SECONDS",
        help="the time between looks",
    )
    parser.add_argument(
        "--watch-once", action="store_true", help="look once, print the spend and exit"
    )
    return parser


def embedding_cache_argument(text: str) -> str:
    if text != "off" and not text.startswith(("/", "~")):
        raise argparse.ArgumentTypeError("use off, an absolute path or a path that starts with ~")
    return text


def stores_dir_argument(text: str) -> str:
    if not text.startswith(("/", "~")):
        raise argparse.ArgumentTypeError("use an absolute path or a path that starts with ~")
    return text


def shard_argument(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdecimal() and count.isdecimal() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError("use I/N with 1 <= I <= N, for example 2/6")
    return int(index), int(count)


def join_shards(
    runs_dir: Path, run_dir: Path, count: int, preset: Preset, config: Config | None,
    dataset: Path | None, console: Console, *, smoke: bool, commit: str, dirty: bool, today: str,
    without: Sequence[int] = (),
) -> None:  # fmt: skip
    """Join the finished shards of this commit and preset into *run_dir*. No paid call."""
    directories = {
        index: runs_dir
        / find_run(
            runs_dir, today, commit, preset.name, smoke=smoke, dirty=dirty, shard=(index, count)
        )[0]
        for index in range(1, count + 1)
    }
    found = [path for index, path in directories.items() if index not in without]
    if unfinished := [path.name for path in found if not (path / "DONE").is_file()]:
        raise RunFailed(f"these shards are not finished: {', '.join(unfinished)}")
    # The directory of a named shard goes to the merge when it exists, so that the merge refuses a
    # named shard that is finished.
    named = [path for index, path in directories.items() if index in without and path.is_dir()]
    source = ["--smoke"] if smoke else ["--dataset", str(dataset)]
    source += ["--without-shards", *map(str, without)] if without else []
    result = subprocess.run(
        python_module(
            "memtrunk_benchmarks.merge_shards",
            "--out", str(run_dir), "--shards", *map(str, [*found, *named]), *source,
        ),
        env=runner_environment(preset, config, smoke=smoke),
        capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    console.say(result.stdout.strip())
    if result.returncode:
        raise RunFailed(f"the shards were not joined:\n{result.stderr.strip()}")


def usd_text(amount: float) -> str:
    """An amount of USD with all its digits and no trailing zeros: 150, 21.5, 0.0000001."""
    return f"{amount:.10f}".rstrip("0").rstrip(".") or "0"


def supervisor_alive(pid_file: Path) -> bool:
    try:
        os.kill(int(pid_file.read_text(encoding="utf-8")), 0)
    except (OSError, ValueError):
        return False
    return True


class Mute(Console):
    """A console that says nothing, for the repeated stops."""

    def say(self, text: str = "") -> None:
        pass


def watch_spend(
    shard_dirs: Callable[[], list[Path]],
    prices: Mapping[str, Sequence[float]],
    ceiling: float,
    stop_file: Path,
    runs_dir: Path,
    console: Console,
    *,
    interval: float,
    once: bool,
    settle_tries: int = 30,
    settle_wait: float = 2.0,
) -> int:
    """Look at the spend of the shards until they finish.

    Return 3 when the spend passed *ceiling*. On a pass this function creates *stop_file* first,
    so that no supervisor restarts a shard. Then it stops the chains of the shards in
    *shard_dirs* and no other chain. A shard can be between its supervisor check and the start of
    its chain at that moment, and then it has no chain to stop. So the function repeats the stop
    until no supervisor of the launch is left, at most *settle_tries* times. The chain does not
    start while the file exists. Calls in flight still finish and cost their tokens.

    With *once* the function only looks and returns 4 when the spend is above *ceiling*: it
    changes nothing, because the shards may belong to an earlier attempt of the launch. Without
    *once* it writes the heartbeat file next to *stop_file* each time it looks. A supervisor reads
    the age of that file before it starts a shard."""
    if missing := spend_watch.missing_prices(prices):
        raise RunFailed(
            f"--watch-spend needs a price above zero for {', '.join(missing)} in the config "
            "(price_in and price_out)"
        )
    while True:
        if not once:
            stop_file.parent.mkdir(parents=True, exist_ok=True)
            (stop_file.parent / spend_watch.HEARTBEAT).write_text(f"{_now()}\n", encoding="utf-8")
        dirs = [path for path in shard_dirs() if path.is_dir()]
        spent = sum(spend_watch.spend_usd(path, prices) for path in dirs)
        console.say(
            f"{_now()} spend {spent:.4f} USD of {usd_text(ceiling)} USD in {len(dirs)} shards"
        )
        if once:
            if spent > ceiling:
                console.say(f"{_now()} the spend of the existing shards is above the ceiling")
                return 4
            return 0
        if spent > ceiling:
            stop_file.parent.mkdir(parents=True, exist_ok=True)
            stop_file.write_text(f"the spend passed {usd_text(ceiling)} USD\n", encoding="utf-8")
            console.say(
                f"{_now()} the spend passed the ceiling: STOP file written, stopping shards"
            )
            stop_chain(runs_dir, None, console, only=shard_dirs())
            for _ in range(settle_tries):
                pids = [
                    stop_file.parent / f"shard-{index}.pid"
                    for index in range(1, len(shard_dirs()) + 1)
                ]
                if not any(supervisor_alive(pid) for pid in pids):
                    break
                time.sleep(settle_wait)
                stop_chain(runs_dir, None, Mute(), only=shard_dirs())
            return 3
        if stop_file.exists():
            console.say(f"{_now()} the STOP file exists: the watcher ends")
            return 0
        listed = shard_dirs()
        if listed and all(
            (path / "DONE").is_file() or (path / REUSE_REFUSED).is_file() for path in listed
        ):
            console.say(f"{_now()} every shard is finished or refused by the reuse guard")
            return 0
        time.sleep(interval)


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(args: argparse.Namespace) -> int:
    smoke = args.smoke
    profile = PROFILES[args.benchmark]
    console = Console()
    if (args.shard or args.merge_shards) and smoke and not (args.runs_dir and args.results_dir):
        raise RunFailed("--shard and --merge-shards with --smoke need --runs-dir and --results-dir")
    if args.stop_shards:
        runs_dir = args.runs_dir or profile.folder / "runs"
        commit, _ = git_info()
        return stop_chain(
            runs_dir,
            None,
            console,
            only=launch_dirs(
                runs_dir, commit, load_preset(args.preset, profile=profile).name, args.stop_shards
            ),
        )
    if args.status is not None or args.stop is not None:
        runs_dir = args.runs_dir or profile.folder / "runs"
        if args.stop is not None:
            return stop_chain(runs_dir, args.stop or None, console)
        target = (
            runs_dir / check_name(args.status, "run id") if args.status else latest_run(runs_dir)
        )
        console.say(status_text(target) if target and target.is_dir() else "no run found")
        return 0 if target and target.is_dir() else 1
    scratch = (
        Path(tempfile.mkdtemp(prefix=scratch_prefix(profile)))
        if smoke and not (args.runs_dir and args.results_dir) and not args.reuse_check
        else None
    )
    runs_dir = args.runs_dir or (scratch if scratch else profile.folder / "runs")
    results_dir = args.results_dir or (
        scratch / "results" if scratch else profile.folder / "results"
    )

    preset = replace(load_preset(args.preset, profile=profile), forwarded=forwarded_arguments(args))
    retrieval = preset.runner == "retrieval"
    if retrieval and preset.forwarded:
        options = preset.forwarded[::2]
        raise RunFailed(
            f"{', '.join(options)} {'is an option' if len(options) == 1 else 'are options'} "
            f"of the QA presets, not of {preset.name}"
        )
    if not smoke and args.config is None and not retrieval:
        raise ConfigError(["--config is required (copy config/llms.example.toml), or use --smoke"])
    config: Config | None = None
    warnings: list[str] = []
    if args.config is not None:
        config, warnings = load_config(
            args.config, preset, check_files=not smoke, allow_loose_key=args.allow_loose_key
        )
    if smoke and preset.runner == "grid":
        raise RunFailed("the grid preset has no smoke path")
    if smoke and preset.from_preset:
        raise RunFailed(
            f"the preset {preset.name} has no smoke path: it copies the corpus of a {preset.from_preset} "
            "run that used the gate, and the gate needs the local model"
        )
    dataset = args.dataset
    if not smoke and args.watch_spend is None and (dataset is None or not dataset.is_file()):
        raise RunFailed("the dataset is missing: run run.sh, which fetches it, or pass --dataset")
    commit, dirty = git_info()
    if dirty and not (args.allow_dirty or smoke):
        raise RunFailed(
            "the work tree has changes: commit them or pass --allow-dirty (the id gets -dirty)"
        )
    today = datetime.datetime.now(datetime.UTC).date()
    run_id, finished = find_run(
        runs_dir, f"{today:%Y%m%d}", commit, preset.name, smoke=smoke, dirty=dirty,
        shard=args.shard,
    )  # fmt: skip
    if finished and args.new:
        run_id, finished = bump(run_id), False
    run_dir = runs_dir / run_id
    if args.without_shards and not args.merge_shards:
        raise RunFailed("--without-shards needs --merge-shards N")
    if args.shard or args.merge_shards or args.watch_spend is not None:
        if preset.runner in ("retrieval", "grid"):
            raise RunFailed("a shard splits the questions of a QA preset: use llm or raw")
    if args.watch_spend is not None:
        if not (args.shard_count and args.stop_file):
            raise RunFailed("--watch-spend needs --shard-count and --stop-file")
        return watch_spend(
            lambda: [
                runs_dir
                / find_run(
                    runs_dir, f"{today:%Y%m%d}", commit, preset.name, smoke=smoke, dirty=dirty,
                    shard=(index, args.shard_count),
                )[0]
                for index in range(1, args.shard_count + 1)
            ],
            export_run.parse_prices(config.prices() if config is not None else []),
            args.watch_spend, args.stop_file, runs_dir, console,
            interval=args.watch_interval, once=args.watch_once,
        )  # fmt: skip
    if args.reuse_check:
        if retrieval:
            raise RunFailed(f"--reuse-check is an option of the QA presets, not of {preset.name}")
        if not (finished or (run_dir / "DONE").is_file()):
            check_reuse(
                run_dir, preset, config, dataset, smoke=smoke, max_tokens=args.max_total_tokens,
                profile=profile, shard=args.shard,
            )  # fmt: skip
        return 0
    partial_note = None
    if args.merge_shards and (finished or (run_dir / "DONE").is_file()):
        joined = (
            json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            if (run_dir / "manifest.json").is_file()
            else {}
        )
        if joined.get("shards") != args.merge_shards:
            raise RunFailed(
                f"{run_id} exists and is not the join of {args.merge_shards} shards: it is a run "
                "of this commit and preset that no merge made. Pass --new to join into a new run."
            )
        if (have := joined.get("missing_shards", [])) != sorted(args.without_shards):
            raise RunFailed(
                f"{run_id} exists and is "
                + (f"a partial run without shards {have}" if have else "a join of every shard")
                + f", but this merge asks for {sorted(args.without_shards) or 'every shard'}. "
                "Pass --new to join into a new run."
            )
        partial_note = stats_util.partial_label(joined)
    if args.merge_shards and not finished and not (run_dir / "DONE").is_file():
        join_shards(
            runs_dir, run_dir, args.merge_shards, preset, config, dataset, console,
            smoke=smoke, commit=commit, dirty=dirty, today=f"{today:%Y%m%d}",
            without=args.without_shards,
        )  # fmt: skip
    if preset.from_preset and not finished and not (run_dir / "manifest.json").is_file():
        copy_corpus(
            run_dir,
            source_run(runs_dir, preset, smoke=smoke),
            preset,
            config,
            dataset,
            console,
            smoke=smoke,
            profile=profile,
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    console = Console(run_dir / f"run_{profile.name}.log")
    record = environment_record(
        preset, config, smoke=smoke,
        tree={"commit": commit, "dirty": dirty} if args.shard else None,
    )  # fmt: skip
    (run_dir / export_run.ENVIRONMENT_RECORD).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    if record["ignored_inherited"]:
        console.say(
            "note: ignored inherited variables (they would change what the preset measures): "
            + ", ".join(record["ignored_inherited"])
        )
    for warning in warnings:
        console.say(f"warning: {warning}")
    console.say(f"run id: {run_id}")
    if finished:
        console.say(
            "this run is finished"
            + (f" (a partial run: {partial_note})" if partial_note else "")
            + f": {(run_dir / FINALIZED).read_text(encoding='utf-8').strip()}"
        )
        console.say("pass --new to measure again.")
        return 0
    if preset.runner == "grid":
        run_estimate(run_dir, preset, config, dataset, console, profile)  # type: ignore[arg-type]
        raise RunFailed(
            "the grid preset makes its own run directories, so run.sh does not start it yet "
            "(not decided yet). Run the grid command of docs/benchmarks.md by hand."
        )
    if not (run_dir / "DONE").is_file():
        refuse_when_stopped(args.stop_file)
        if not retrieval:
            try:
                check_reuse(
                    run_dir, preset, config, dataset, smoke=smoke, max_tokens=args.max_total_tokens,
                    profile=profile, shard=args.shard,
                )  # fmt: skip
            except ReuseRefused as exc:
                (run_dir / REUSE_REFUSED).write_text(f"{exc}\n", encoding="utf-8")
                raise
        if not smoke and not retrieval:
            run_estimate(run_dir, preset, config, dataset, console, profile, shard=args.shard)
            confirm(console, yes=args.yes)
            run_preflight(run_dir, preset, config, console, profile)  # type: ignore[arg-type]
        if lock_holder(run_dir) is None:
            start_chain(
                run_dir,
                preset,
                config,
                dataset,
                console,
                smoke=smoke,
                max_tokens=args.max_total_tokens,
                profile=profile,
                shard=args.shard,
                stop_file=args.stop_file,
            )
        poll_variable = f"MEMTRUNK_{profile.name.upper()}_POLL"
        poll = float(os.environ.get(poll_variable, "0.3" if smoke else "10"))
        wait_for_chain(run_dir, console, poll=poll)
    if args.shard:
        console.say(
            f"shard {args.shard[0]}/{args.shard[1]} is finished. A shard is not exported: when "
            f"all {args.shard[1]} are finished, join them with --merge-shards {args.shard[1]}."
        )
        return 0
    finalize(
        run_dir, results_dir, run_id, preset, config, dataset, console, smoke=smoke, profile=profile
    )
    if scratch is not None:
        remove_scratch(scratch, profile)
        print(
            "removed the temporary directory of this smoke run. Pass --runs-dir and "
            "--results-dir to keep a smoke result."
        )
    return 0


def remove_scratch(scratch: Path, profile: Profile = LOCOMO) -> None:
    """Delete the temporary directory that a smoke run made. Nothing else."""
    home = Path(tempfile.gettempdir()).resolve()
    if scratch.name.startswith(scratch_prefix(profile)) and scratch.resolve().parent == home:
        shutil.rmtree(scratch)


def main(argv: Sequence[str] | None = None, default_benchmark: str = "locomo") -> int:
    parser = build_parser(default_benchmark)
    args, unknown = parser.parse_known_args(argv)
    if "--consolidate" in unknown:
        presets = PROFILES[args.benchmark].presets
        llm = next(name for name, mode in presets.items() if mode == "llm")
        raw = next(
            name for name, mode in presets.items() if mode == "raw" and "retrieval" not in name
        )
        print(
            "run.sh: --consolidate is not an option of run.sh. The preset sets the mode: use "
            f"--preset {llm} to consolidate (llm mode) or --preset {raw} for no LLM call in "
            "the write path (raw mode).",
            file=sys.stderr,
        )
        return 2
    if unknown:
        parser.error("unrecognized arguments: " + " ".join(unknown))
    try:
        return run(args)
    except ConfigError as exc:
        for problem in exc.problems:
            print(f"config problem: {problem}", file=sys.stderr)
        return 2
    except UserStopped as exc:
        print(f"run.sh: {exc}", file=sys.stderr)
        return 130
    except ReuseRefused as exc:
        print(exc, file=sys.stderr)
        return REUSE_REFUSED_EXIT
    except (RunFailed, export_run.ExportError) as exc:
        print(f"run.sh: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"run.sh: cannot use a directory or file: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
