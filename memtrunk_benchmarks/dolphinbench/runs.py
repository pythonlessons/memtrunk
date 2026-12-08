"""The commands that prepare, start, watch, stop and repair a DolphinBench run.

``init`` and ``check`` make no model call. ``run`` is the only command that starts paid work. It
refuses without a spend ceiling and a confirmation, and it never puts a secret in an argument
vector: the key and the Azure values stay in the environment, or in a file that only the stage
processes read. The other commands read the run directory and change nothing, except ``stop``
(a SIGTERM to the chain) and ``reconcile --clear-interrupted`` (a worst-case ledger row and the
removal of each marker of an interrupted interaction).

The script ``run_dolphinbench.sh`` is a weaker gate than ``run``. It needs the ceiling in
``MEMTRUNK_DOLPHINBENCH_BUDGET_USD`` and a free environment check, but it has no ``--yes``. A
second start must resume a run without a prompt, and ``run`` is the only command that checks the
other conditions before it starts the script. Start the script through ``run``.

Known limit. A ``kill -9`` of the chain leaves its stage process alive, because the chain cannot
forward the signal. The stage process keeps the ledger lock. ``status`` shows a WARNING when the
ledger is locked and no chain holds the run lock, and ``run`` then refuses to start. The commands
cannot find or stop that process. Use ``pgrep -f "harness.runner|dolphinbench.partial_run"`` and stop it by hand. The partial
evaluate stage does not run ``harness.runner`` as a module, so the pattern names both.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import astuple
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from .. import _qa_llm
from . import adapter, agent_loop, partial, report
from . import ledger as _ledger
from .rundir import (
    AZURE_NAMES,
    DONE_NAME,
    LOG_NAME,
    PHASES,
    RunConfig,
    RunError,
    host_env,
    ledger_locked,
    ledger_rows,
    load_config,
    lock_holder,
    read_state,
    release_totals,
    render_config,
    spent_usd,
)

SCRIPT: Final = Path(__file__).with_name("run_dolphinbench.sh")
GRADING_SENTENCES: Final = {
    "judged": "The model judge will grade the tests. The run can end with a submission.zip.",
    "partial": (
        "PARTIAL RESULT: the model judge will not run. Every output says leaderboard_valid is "
        "false. Tests that need a judge verdict stay undecided."
    ),
}
ENV_NAMES: Final = (
    f"{agent_loop.ENV}BASE_URL",
    f"{agent_loop.ENV}API_KEY",
    f"{agent_loop.ENV}API_KEY_FILE",
    adapter.BUDGET_ENV,
    "MEMORY_EMBEDDER_URL",
    "MEMORY_EMBEDDING_PROVIDER",
    *AZURE_NAMES,
)
PYTHON_ENV: Final = f"{agent_loop.ENV}PYTHON"
FOREGROUND_ENV: Final = f"{agent_loop.ENV}FOREGROUND"
STAGE_PHASE: Final = {"ingest": "ingestion", "evaluate": "tests"}
_LOG_TAIL_LINES: Final = 8
_ETA_SAMPLE: Final = 200
_PROBLEM_TAIL: Final = 300
MAX_BUDGET_USD: Final = 500
MAX_TOKENS: Final = next(
    item.default
    for item in dataclasses.fields(agent_loop.LoopConfig)
    if item.name == "max_tokens"
)
ORPHAN_WARNING: Final = (
    "WARNING: another process holds the ledger and no chain holds the run lock. A stage process "
    'may still run after its chain died. List it with `pgrep -f "harness.runner|dolphinbench.partial_run"` and stop it '
    "before you start again."
)


def env_names_set(env: Mapping[str, str]) -> dict[str, bool]:
    """Which of the names that a run reads are set. Never a value."""
    return {name: bool(env.get(name)) for name in ENV_NAMES}


def env_problems(env: Mapping[str, str], grading: str) -> list[str]:
    """What stops a run from starting, as text that is safe to print."""
    problems = []
    for read in (lambda: agent_loop.load_config(env), lambda: adapter.budget_usd(env)):
        try:
            read()
        except _qa_llm.ConfigError as exc:
            problems.append(str(exc))
    if grading == "judged" and not all(env.get(name) for name in AZURE_NAMES):
        problems.append(
            f"judged grading needs both of these variables: {', '.join(AZURE_NAMES)}"
        )
    return problems


def resolve_grading(requested: str, env: Mapping[str, str]) -> str:
    """Judged when both Azure names are set and the caller allows it, else partial."""
    azure = all(env.get(name) for name in AZURE_NAMES)
    if requested == "auto":
        return "judged" if azure else "partial"
    if requested == "judged" and not azure:
        raise RunError(
            f"judged grading needs both of these variables: {', '.join(AZURE_NAMES)}"
        )
    return requested


def _checked_clone(clone: Path) -> Path:
    if not (clone / "manifest.json").is_file():
        raise RunError(f"{clone} is not a DolphinBench clone: manifest.json is missing")
    return clone


def _checked_env_file(path: Path) -> Path:
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        raise RunError(f"the env file {path} cannot be read") from None
    if mode != 0o600:
        raise RunError(f"the env file {path} has mode {mode:04o}: run chmod 600 on it")
    return path


def init(clone: Path, run_dir: Path, *, model: str, memory_mode: str, arm: str) -> Path:
    """Write ``<run_dir>/run.yaml`` and return its path. Refuse to replace a file. No network."""
    try:
        options = adapter.checked_options(
            {"model": model, "memory_mode": memory_mode, "arm": arm}
        )
    except (_qa_llm.ConfigError, _ledger.LedgerError) as exc:
        raise RunError(str(exc)) from None
    clone = _checked_clone(Path(clone).resolve())
    run_dir = Path(run_dir).resolve()
    path = run_dir / "run.yaml"
    if os.path.lexists(path):
        raise RunError(f"{path} exists: init will not replace it")
    run_dir.mkdir(parents=True, exist_ok=True)
    saved = {
        "model": options.model,
        "memory_mode": options.memory_mode,
        "arm": options.arm,
    }
    with path.open("x", encoding="utf-8") as stream:
        stream.write(render_config(clone, run_dir / "output", saved))
    return path


def _tail(text: str) -> str:
    return " | ".join(text.strip().splitlines()[-3:])[-_PROBLEM_TAIL:]


def prepare(config: RunConfig) -> dict[str, Any]:
    """Run the official ``prepare`` in a child process without a secret. It makes no model call."""
    config.output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "harness.runner",
        "prepare",
        "--config",
        str(config.path),
    ]
    try:
        result = subprocess.run(
            command,
            cwd=config.output,
            check=False,
            env=host_env(config.clone, os.environ),
            capture_output=True,
            text=True,
            timeout=600,
            stdin=subprocess.DEVNULL,
        )
        data = json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        data, result = None, None
    if not isinstance(data, dict) or data.get("model_calls") != 0:
        detail = _tail(result.stderr) if result is not None else "the child did not run"
        raise RunError(f"prepare failed or did not report model_calls 0: {detail}")
    return data


def check(config: RunConfig, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The offline preflight of a run. It starts no model call and no paid work.

    ``prepare`` pins the memory variables of this shell in ``run.json``. A ``run.json`` that this
    call made is removed again, so the real run pins the variables of its own environment.
    """
    env = os.environ if env is None else env
    fresh = not config.file("run.json").exists()
    try:
        prepared = prepare(config)
    finally:
        if fresh:
            config.file("run.json").unlink(missing_ok=True)
    grading = resolve_grading("auto", env)
    probe = report.probe_release(config.clone, cwd=config.output)
    projection = report.package_projection(probe["personas"])
    problems = env_problems(env, grading)
    return {
        "prepared": prepared,
        "regrade_problems": _regrade_problems(config),
        "env_names_set": env_names_set(env),
        "grading": grading,
        "grading_sentence": GRADING_SENTENCES[grading],
        "tools": {
            name: {"count": item["tool_count"], "bytes": item["tool_bytes"]}
            for name, item in probe["personas"].items()
        },
        "package": projection,
        "warnings": [
            line for line in report.format_projection(projection) if "WARNING" in line
        ],
        "ready": not problems,
        "problems": problems,
    }


def format_check(data: Mapping[str, Any]) -> str:
    lines = [
        f"prepare: ok, model_calls {data['prepared']['model_calls']}",
        f"reference: {data['prepared'].get('reference')}",
        "environment names (set yes or no):",
        *(
            f"  {name}: {'yes' if is_set else 'no'}"
            for name, is_set in data["env_names_set"].items()
        ),
        f"grading mode: {data['grading']}",
        f"  {data['grading_sentence']}",
        "tool definitions, measured from the app servers of the release:",
        *(
            f"  {name}: {item['count']} tools, {item['bytes']:,} bytes of JSON"
            for name, item in data["tools"].items()
        ),
        *report.format_projection(data["package"]),
        f"ready to run: {'yes' if data['ready'] else 'no'}",
        *(f"  - {problem}" for problem in data["problems"]),
        *_regrade_lines(data["regrade_problems"]),
    ]
    return "\n".join(lines)


def _regrade_problems(config: RunConfig) -> list[str] | None:
    """What stops a later judged ``evaluate``, or None when no partial summary exists."""
    if not config.file("partial/summary.json").is_file():
        return None
    try:
        return partial.check_regrade_ready(config.output)
    except (OSError, ValueError, KeyError):
        return ["a file under partial/ cannot be read as a partial row"]


def _regrade_lines(problems: Sequence[str] | None) -> list[str]:
    if problems is None:
        return []
    if not problems:
        return ["regrade check: a later judged evaluate can reuse this partial run"]
    return [
        "regrade check: a later judged evaluate cannot reuse this run yet:",
        *(f"  - {p}" for p in problems),
    ]


def check_env(
    grading: str, env: Mapping[str, str], *, record: Path | None = None
) -> tuple[list[str], dict[str, bool]]:
    """Check the environment of a stage process. The script runs this before any paid stage."""
    names = env_names_set(env)
    if record is not None:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        record.write_text(
            json.dumps(
                {"names": names, "grading": grading, "recorded_utc": stamp}, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
    return env_problems(env, grading), names


def _count_evidence(config: RunConfig, phase: str) -> dict[str, int]:
    return {
        persona: sum(1 for _ in (config.output / phase / persona).glob("*.json"))
        for persona in sorted(release_totals(config.clone))
        if (config.output / phase / persona).is_dir()
    }


def _log_tail(config: RunConfig) -> list[str]:
    path = config.file(LOG_NAME)
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - 16_384))
        text = stream.read().decode("utf-8", errors="replace")
    return text.splitlines()[-_LOG_TAIL_LINES:]


def eta_seconds(stamps: Sequence[float], remaining: int) -> float | None:
    """Seconds left at the rate of the newest saved items. None when the rate is not known."""
    recent = sorted(stamps)[-_ETA_SAMPLE:]
    if len(recent) < 2 or remaining <= 0 or recent[-1] <= recent[0]:
        return None
    return remaining * (recent[-1] - recent[0]) / (len(recent) - 1)


def _stage_eta(config: RunConfig, stage: str, remaining: int) -> float | None:
    if (phase := STAGE_PHASE.get(stage)) is None:
        return None
    return eta_seconds(
        [path.stat().st_mtime for path in config.output.glob(f"{phase}/*/*.json")],
        remaining,
    )


def status(config: RunConfig) -> dict[str, Any]:
    """The state of a run from the files on disk. It reads no secret and calls no service."""
    totals, state = release_totals(config.clone), read_state(config.output)
    done = {phase: _count_evidence(config, phase) for phase in PHASES}
    rows = ledger_rows(config)
    stage = (state or {}).get("stage", "")
    left = sum(
        counts[phase] - done[phase].get(persona, 0)
        for persona, counts in totals.items()
        for phase in PHASES
        if STAGE_PHASE.get(stage) == phase
    )
    return {
        "state": state,
        "holder": lock_holder(config.output),
        "totals": totals,
        "done": done,
        "orphan_warning": ledger_locked(config.ledger)
        and lock_holder(config.output) is None,
        "regrade_problems": _regrade_problems(config),
        "inflight": sorted(
            str(path.relative_to(config.output))
            for path in config.output.glob("*/*/*.inflight")
        ),
        "spent_usd": spent_usd(rows),
        "ledger_rows": len(rows),
        "ceiling_usd": (state or {}).get("budget_usd"),
        "finished": config.file(DONE_NAME).exists(),
        "log_tail": _log_tail(config),
        "remaining": left,
        "eta_seconds": _stage_eta(config, stage, left),
    }


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} hours"


def format_status(data: Mapping[str, Any]) -> str:
    state = data["state"]
    lines = [
        "no chain started in this run directory"
        if state is None
        else f"stage: {state['stage']} ({state['status']}), grading: {state['grading']}, "
        f"started {state['started_utc']}",
        f"chain process: {data['holder'] or 'none is running'}",
    ]
    for phase in PHASES:
        for persona, total in ((p, c[phase]) for p, c in data["totals"].items()):
            lines.append(
                f"  {phase} {persona}: {data['done'][phase].get(persona, 0)} of {total}"
            )
    ceiling = data["ceiling_usd"]
    lines.append(
        f"spent: {data['spent_usd']:.4f} USD in {data['ledger_rows']} ledger rows"
        + ("" if ceiling is None else f", ceiling {ceiling} USD")
    )
    if data["orphan_warning"]:
        lines.append(ORPHAN_WARNING)
    lines.extend(_regrade_lines(data["regrade_problems"]))
    lines.append(f"markers of uncertain interactions: {len(data['inflight'])}")
    lines += [f"  {name}" for name in data["inflight"]]
    if data["eta_seconds"] is not None:
        lines.append(
            f"ESTIMATE of the time left in this stage: {_hours(data['eta_seconds'])}"
        )
    lines.append(f"DONE marker: {'yes' if data['finished'] else 'no'}")
    lines += ["log:", *(f"  {line}" for line in data["log_tail"])]
    return "\n".join(lines)


def stop(
    config: RunConfig, *, wait: float = 120.0, poll: float = 0.5
) -> dict[str, Any]:
    """Send SIGTERM to the chain and wait. Never send SIGKILL."""
    holder = lock_holder(config.output)
    if holder is None:
        return {
            "stopped": False,
            "holder": None,
            "message": "no chain holds this run directory",
        }
    os.kill(holder, signal.SIGTERM)
    deadline = time.monotonic() + wait
    while lock_holder(config.output) == holder and time.monotonic() < deadline:
        time.sleep(poll)
    stopped = lock_holder(config.output) != holder
    state = status(config)
    if not stopped:
        message = (
            "the chain is still running. SIGKILL is never sent: run stop again later"
        )
    elif cut_off := len(state["inflight"]):
        message = (
            f"the chain stopped with {cut_off} interaction(s) cut off, and a start refuses to "
            "resume past them. Run reconcile --clear-interrupted, then run the same command again"
        )
    else:
        message = "the chain stopped. Run the same command again to resume"
    return {"stopped": stopped, "holder": holder, "message": message, "status": state}


def _captured_turns(config: RunConfig, persona: str, session_id: str) -> int | None:
    database = config.output / "memtrunk" / "stores" / persona / "benchmark.db"
    if not database.is_file():
        return None
    try:
        with contextlib.closing(
            sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        ) as connection:
            query = "SELECT count(*) FROM memory_capture_turn WHERE sessionId = ?"
            return connection.execute(query, (session_id,)).fetchone()[0]
    except sqlite3.Error:
        return None


def _require_idle(config: RunConfig) -> None:
    if lock_holder(config.output) is not None:
        raise RunError("a chain is running: stop it before you clear markers")
    if ledger_locked(config.ledger):
        raise RunError(
            "another process holds the ledger: a stage process may still run. "
            'List it with `pgrep -f "harness.runner|dolphinbench.partial_run"` and stop it before you clear markers'
        )


def _max_tokens(config: RunConfig) -> int:
    """The ``max_tokens`` that the loop sends: the option of the run, else the adapter default."""
    try:
        return adapter.checked_options(config.options).max_tokens
    except _qa_llm.ConfigError as exc:
        raise RunError(str(exc)) from None


def reconcile(
    config: RunConfig, *, clear_interrupted: bool = False
) -> list[dict[str, Any]]:
    """List the markers of uncertain interactions.

    With *clear_interrupted* the call refuses while a chain or another process holds the ledger.
    For each marker it appends one worst-case ledger row, then removes the marker. Every row costs
    the long-tier worst case: ``long_prompt_tokens + 1`` prompt tokens and the ``max_tokens``
    option of the run (the adapter default when the run sets none) of output.
    A zero ledger count proves nothing: the loop writes the row after the reply, so a request can
    have left. An interrupted prompt can be longer than any prompt in the ledger, so the row never
    uses the prompts seen.
    """
    if clear_interrupted:
        _require_idle(config)
    rows, found = ledger_rows(config), []
    max_tokens = _max_tokens(config) if clear_interrupted else MAX_TOKENS
    model = config.options.get("model", agent_loop.DEFAULT_MODEL)
    hooks = config.options.get("memory_mode", adapter.MEMORY_MODES[0]) == "hooks"
    for marker in sorted(config.output.glob("*/*/*.inflight")):
        ids = _ledger.CallIds(
            marker.parent.parent.name, marker.parent.name, marker.stem
        )
        mine = [
            r
            for r in rows
            if (r["phase"], r["persona"], r["interaction"]) == astuple(ids)
        ]
        added = None
        if clear_interrupted:
            row = _ledger.append_worst_case(
                config.ledger,
                ids,
                model=model,
                prompt_tokens=_ledger.price_of(model).long_prompt_tokens + 1,
                max_tokens=max_tokens,
            )
            marker.unlink()
            added = row["cost_nano"] / _ledger.NANO
        session = f"{ids.phase}-{ids.persona}-{ids.interaction}"
        found.append(
            {
                "phase": ids.phase,
                "persona": ids.persona,
                "interaction": ids.interaction,
                "ledger_rows": len(mine),
                "cost_usd": sum(r["cost_nano"] for r in mine) / _ledger.NANO,
                "captured_turns": (
                    _captured_turns(config, ids.persona, session)
                    if hooks and ids.phase == "ingestion"
                    else None
                ),
                "cleared": added is not None,
                "added_usd": added,
            }
        )
    return found


RECONCILE_EXPLANATION: Final = (
    "A marker means that the runner started an interaction and did not save its evidence.",
    "No response was recorded for it. A request may have been sent and billed.",
    "--clear-interrupted adds one worst-case row to the ledger for each marker, then removes it.",
    "Every row costs the long-tier worst case: one more than 100,000 prompt tokens, at the",
    "highest input rate, plus max_tokens of output at the output price. With the default",
    "max_tokens of 4,096 this is about 0.0728 USD. The cost depends on max_tokens: a larger",
    "max_tokens option in run.yaml gives a larger row.",
    "That covers a call with a prompt of up to 100,001 tokens and a full reply.",
    "The total can be higher than the real bill. A longer prompt would cost more.",
    "A replay is safe for ingestion evidence. The app state of ingestion is not graded,",
    "and the capture of a turn is idempotent by its turn id.",
    "A replay is safe for a test because each test starts from a fresh state.",
    "A replay costs again.",
)


def format_reconcile(found: Sequence[Mapping[str, Any]]) -> str:
    lines = [f"markers of uncertain interactions: {len(found)}"]
    for item in found:
        captured = item["captured_turns"]
        lines.append(
            f"  {item['phase']}/{item['persona']}/{item['interaction']}: "
            f"{item['ledger_rows']} ledger rows, {item['cost_usd']:.6f} USD"
            + ("" if captured is None else f", {captured} captured turns in the store")
            + (
                f", marker removed, worst-case row added: {item['added_usd']:.6f} USD"
                if item["cleared"]
                else ""
            )
        )
    return "\n".join([*lines, *RECONCILE_EXPLANATION])


def forwarder_reconcile(
    config: RunConfig, other: Path, *, tolerance_usd: float
) -> _ledger.Reconciliation:
    """Compare the ledger of the run with a second ledger file."""
    if not config.ledger.is_file():
        raise RunError("the run has no ledger yet")
    try:
        rows = _ledger.read_rows(Path(other))
        with _ledger.Ledger(config.ledger, ceiling_usd=1.0) as book:
            return book.reconcile(rows, tolerance_usd=tolerance_usd)
    except _ledger.LedgerError as exc:
        raise RunError(f"{exc}. Stop the chain first if it runs") from None


def format_forwarder(result: _ledger.Reconciliation) -> str:
    return (
        f"ledger: {result.ledger_usd:.6f} USD in {result.ledger_rows} rows\n"
        f"second ledger: {result.other_usd:.6f} USD in {result.other_rows} rows\n"
        f"difference: {result.difference_usd:+.6f} USD, tolerance {result.tolerance_usd} USD\n"
        f"{'PASS' if result.ok else 'FAIL'}"
    )


def _launch(arguments: Sequence[str], env: Mapping[str, str]) -> int:
    """Start the script. It detaches by itself unless the foreground variable is set."""
    return subprocess.run(
        ["bash", str(SCRIPT), *arguments],
        env=dict(env),
        stdin=subprocess.DEVNULL,
        check=False,
    ).returncode


def _budget_text(budget_usd: float | None, *, allow_large: bool = False) -> str:
    if budget_usd is None or not math.isfinite(budget_usd) or budget_usd <= 0:
        raise RunError("run needs --budget-usd, a spend ceiling in USD above 0")
    if budget_usd > MAX_BUDGET_USD and not allow_large:
        raise RunError(
            f"the ceiling passes {MAX_BUDGET_USD} USD: give --allow-large-budget to confirm it"
        )
    return format(Decimal(repr(budget_usd)).normalize(), "f")


def run(
    config_path: Path,
    *,
    budget_usd: float | None,
    yes: bool,
    grading: str = "auto",
    env_file: Path | None = None,
    foreground: bool = False,
    allow_large_budget: bool = False,
    env: Mapping[str, str] | None = None,
) -> int:
    """Check every condition, then start the chain. Paid work starts only after all checks pass."""
    ceiling = _budget_text(budget_usd, allow_large=allow_large_budget)
    if not yes:
        raise RunError("run starts paid work. Give --yes to confirm it")
    env = os.environ if env is None else env
    config = load_config(config_path)
    _checked_clone(config.clone)
    if lock_holder(config.output) is None and ledger_locked(config.ledger):
        raise RunError(
            "another process holds the ledger and no chain runs. " + ORPHAN_WARNING
        )
    if env_file is not None:
        _checked_env_file(env_file)
        if grading == "auto":
            raise RunError(
                "with --env-file, give --grading partial or judged: this command does not read the "
                "file, so it cannot see the Azure names in it. The first stage checks them"
            )
        mode = grading
    else:
        mode = resolve_grading(grading, env)
        if problems := env_problems({**env, adapter.BUDGET_ENV: ceiling}, mode):
            raise RunError("the environment is not ready: " + "; ".join(problems))
    print(
        f"grading mode: {mode}\n  {GRADING_SENTENCES[mode]}\nspend ceiling: {ceiling} USD"
    )
    arguments = ["--output", str(config.output), "--config", str(config.path)]
    arguments += ["--clone", str(config.clone), "--grading", mode]
    arguments += ["--env-file", str(env_file)] if env_file is not None else []
    child_env = {**env, adapter.BUDGET_ENV: ceiling, PYTHON_ENV: sys.executable}
    return _launch(arguments, child_env | ({FOREGROUND_ENV: "1"} if foreground else {}))
