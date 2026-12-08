"""Files, settings and process helpers that every subcommand of the DolphinBench runner shares.

The run configuration is the ``run.yaml`` file of the official runner. This module reads only the
flat form that ``init`` writes: top-level ``key: value`` lines, and one level of indented
``key: value`` lines under ``options:``. A value is a JSON scalar or a bare word. This keeps the
command line free of a YAML parser.

The script ``run_dolphinbench.sh`` writes its files at the top level of the output directory:
``run.log``, ``state.json``, ``DONE``, the lock ``.run.lock`` and one ``.stage-*.done`` marker for
each finished stage. It writes no JSON file in a subdirectory. The official runner needs that,
because it refuses an output directory that has evidence and no ``run.json``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from . import ledger

try:
    import fcntl
except ImportError:  # no POSIX file locks on this platform: the probe finds no holder
    fcntl = None  # type: ignore[assignment]

CONFIG_KEYS: Final = ("release", "output", "adapter", "options")
ADAPTER_TARGET: Final = "memtrunk_benchmarks.dolphinbench.adapter:MemTrunkHarness"
GRADING_MODES: Final = ("judged", "partial")
AZURE_NAMES: Final = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY")
STATE_NAME: Final = "state.json"
LOG_NAME: Final = "run.log"
DONE_NAME: Final = "DONE"
LOCK_NAME: Final = ".run.lock"
LEDGER_NAME: Final = "ledger.jsonl"
PHASES: Final = ("ingestion", "tests")
_SECRET_NAME: Final = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|AUTH", re.IGNORECASE
)
_ENDPOINT_NAMES: Final = frozenset(
    {"MEMTRUNK_DOLPHINBENCH_BASE_URL", "AZURE_OPENAI_ENDPOINT"}
)


class RunError(Exception):
    """A command cannot continue. The message is safe to print: it never holds a secret."""


@dataclass(frozen=True, slots=True)
class RunConfig:
    path: Path
    clone: Path
    output: Path
    adapter: str
    options: dict[str, Any]

    def file(self, name: str) -> Path:
        return self.output / name

    @property
    def ledger(self) -> Path:
        return self.output / LEDGER_NAME


def _scalar(raw: str, number: int) -> Any:
    raw = raw.strip()
    if raw[:1] == '"':
        try:
            return json.loads(raw)
        except ValueError:
            raise RunError(
                f"run.yaml line {number}: unbalanced or invalid double quote"
            ) from None
    if raw[:1] == "'":
        if len(raw) < 2 or raw[-1] != "'":
            raise RunError(f"run.yaml line {number}: unbalanced single quote")
        return raw[1:-1]
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _put(target: dict[str, Any], key: str, value: Any, number: int) -> None:
    if key in target:
        raise RunError(f"run.yaml line {number}: the key {key} appears twice")
    target[key] = value


def parse_config(text: str) -> dict[str, Any]:
    """Read the flat form of ``run.yaml``. Raise RunError for any other syntax."""
    config: dict[str, Any] = {}
    section: dict[str, Any] | None = None
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, colon, value = line.strip().partition(":")
        if not colon or not key or " " in key:
            raise RunError(f"run.yaml line {number}: expected key: value")
        if line[0] in " \t":
            if section is None:
                raise RunError(
                    f"run.yaml line {number}: an indented line needs a section above it"
                )
            _put(section, key, _scalar(value, number), number)
        elif value.strip() in ("", "{}"):
            section = {}
            _put(config, key, section, number)
        else:
            section = None
            _put(config, key, _scalar(value, number), number)
    return config


def render_config(clone: Path, output: Path, options: Mapping[str, Any]) -> str:
    """The text of ``run.yaml``: absolute paths, and every string in double quotes."""
    lines = [
        f"release: {json.dumps(str(clone))}",
        f"output: {json.dumps(str(output))}",
        f"adapter: {json.dumps(ADAPTER_TARGET)}",
        "options:",
        *(f"  {key}: {json.dumps(value)}" for key, value in options.items()),
    ]
    return "\n".join(lines) + "\n"


def load_config(path: Path) -> RunConfig:
    """Read and check a run configuration. Relative paths start at the folder of the file."""
    path = Path(path)
    try:
        config = parse_config(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RunError(f"{path} cannot be read: {exc.strerror}") from None
    if set(config) != set(CONFIG_KEYS):
        raise RunError(
            f"{path.name} needs exactly these keys: {', '.join(CONFIG_KEYS)}"
        )
    if not all(
        isinstance(config[key], str) for key in ("release", "output", "adapter")
    ):
        raise RunError(f"{path.name}: release, output and adapter must be strings")
    if not isinstance(config["options"], dict):
        raise RunError(f"{path.name}: options must be a mapping")
    base = path.resolve().parent
    return RunConfig(
        path.resolve(),
        (base / config["release"]).resolve(),
        (base / config["output"]).resolve(),
        config["adapter"],
        config["options"],
    )


def scrubbed_env(env: Mapping[str, str]) -> dict[str, str]:
    """A copy of *env* without a name that can hold a key, a token or an endpoint."""
    return {
        name: value
        for name, value in env.items()
        if not _SECRET_NAME.search(name) and name not in _ENDPOINT_NAMES
    }


def host_env(clone: Path, env: Mapping[str, str]) -> dict[str, str]:
    """The environment of a child that runs host code: no secret, and the clone on the path.

    The clone comes first on ``PYTHONPATH``. The folder that holds this package comes second, so
    the child can load the adapter without an install. No bytecode goes into the clone.
    """
    package_parent = str(Path(__file__).resolve().parents[2])
    return scrubbed_env(env) | {
        "PYTHONPATH": os.pathsep.join([str(clone), package_parent]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def read_state(output: Path) -> dict[str, Any] | None:
    """The ``state.json`` that the script wrote, or None when no chain ever started."""
    path = output / STATE_NAME
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise RunError(f"{STATE_NAME} is not valid JSON") from None
    return state if isinstance(state, dict) else None


def lock_holder(output: Path) -> int | None:
    """The process id of the chain that holds the run directory, or None when no live chain does."""
    try:
        holder = os.readlink(output / LOCK_NAME)
    except OSError:
        return None
    if not holder.isdigit():
        return None
    try:
        os.kill(int(holder), 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    return int(holder)


def ledger_locked(path: Path) -> bool:
    """True when another process holds the exclusive lock of the ledger file.

    The probe takes the lock without waiting and gives it back at once. It never creates the file.
    """
    if fcntl is None or not path.is_file():
        return False
    descriptor = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    else:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return False
    finally:
        os.close(descriptor)


def ledger_rows(config: RunConfig) -> list[dict[str, Any]]:
    """Every row of the cost ledger. A damaged ledger raises RunError."""
    try:
        return ledger.read_rows(config.ledger)
    except ledger.LedgerError as exc:
        raise RunError(str(exc)) from None


def spent_usd(rows: list[dict[str, Any]]) -> float:
    return sum(row.get("cost_nano", 0) for row in rows) / ledger.NANO


def release_totals(clone: Path) -> dict[str, dict[str, int]]:
    """The session and test counts of each persona, from the manifest of the release."""
    try:
        sources = json.loads((clone / "manifest.json").read_text(encoding="utf-8"))[
            "sources"
        ]
        return {
            persona: {"ingestion": int(item["sessions"]), "tests": int(item["tests"])}
            for persona, item in sources.items()
        }
    except (OSError, ValueError, KeyError, TypeError):
        raise RunError(
            f"{clone / 'manifest.json'} is not a DolphinBench release manifest"
        ) from None


def git(directory: Path, *arguments: str, cwd: Path) -> str | None:
    """The output of a read-only ``git -C directory ...`` command, or None when it fails."""
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *arguments],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_head(directory: Path, *, cwd: Path) -> str | None:
    """The full commit of *directory*, or None when it is not a git work tree."""
    head = git(directory, "rev-parse", "HEAD", cwd=cwd)
    return head if head and re.fullmatch(r"[0-9a-f]{40}", head) else None
