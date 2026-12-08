"""Size and cost figures before a run, and the results folder after a run.

``estimate`` and ``package_projection`` make no network call and no model call. Every figure they
give is an ESTIMATE. The inputs are the release files, the real size of the tool definitions and
the price table of the ledger. The assumptions that the figures rest on are in ``ASSUMPTIONS``.

``collect`` copies the evidence of a finished run into one versioned folder. The folder holds
counts, costs, names of tools, logs and checksums. It holds no persona text, no message, no
evidence file and no ``submission.zip``. Partial grading never gives ``leaderboard_valid`` true.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any, Final

from .. import _qa_cost
from . import agent_loop, partial, prompts
from . import ledger as _ledger
from .adapter import ARM
from .rundir import (
    DONE_NAME,
    LOG_NAME,
    PHASES,
    RunConfig,
    RunError,
    git,
    git_head,
    host_env,
    ledger_rows,
    read_state,
    release_totals,
    spent_usd,
)

LABEL: Final = "ESTIMATE"
MIB: Final = 1024 * 1024
JSON_LIMIT_BYTES: Final = 512 * MIB
WARN_BYTES: Final = 400 * MIB
JUDGE_MAX_CALLS: Final = 610
VIEW_TOOL_BYTES: Final = 1_973
SETTINGS_BYTES: Final = 90
ASSISTANT_BYTES: Final = 350
TOOL_EXCHANGE_BYTES: Final = 1_500
RECORD_BYTES: Final = 300
CALLS: Final = {"ingestion": (1, 3), "tests": (2, 6)}
SYSTEM_TOKENS: Final = _qa_cost.tokens_of(len(prompts.system_prompt("Morgan")))
RESULTS_SCHEMA: Final = 1
PACKAGE_MARKER: Final = ".stage-package.done"
ZIP_SLACK_SECONDS: Final = 60
ZIP_NEWER_SECONDS: Final = 5
PRICE_NOTE: Final = (
    "The price table is not yet checked against the provider price page. The cache prices are "
    "conservative: a cache read costs the full input price and a cache write costs 1.25 times it."
)
PACKAGE_FILES: Final = ("ingestion.json", "tests.json")
INCOMPLETE_BANNER: Final = "INCOMPLETE RESULT. THE RUN DID NOT FINISH."
NO_RUN_YET: Final = "No run yet."
INDEX_HEADER: Final = (
    "| Folder | Date (UTC) | Grading | Leaderboard valid | Complete | Score | Cost USD |\n"
    "|---|---|---|---|---|---|---|\n"
)
VERSIONED_PACKAGES: Final = ("memtrunk", "memtrunk-memory", "httpx", "mcp")
ASSUMPTIONS: Final = (
    "Tokens: 4 characters for each token in the low figure and 3 in the high figure.",
    "Each call sends the tool definitions, the system prompt, the message and the earlier turns.",
    "Calls for each interaction: 1 to 3 in ingestion and 2 to 6 in tests. The loop allows 12.",
    "Each earlier turn adds 300 tokens in the low figure and 1,500 in the high figure.",
    "Recall adds 0 tokens in the low figure and 2,000 in the high figure to each call.",
    "Output: 100 tokens in the low figure and 800 in the high figure for each call.",
    "The price table counts a cache read at the full input price, so no cache saving is assumed.",
    "Memory processing costs nothing because consolidation is off.",
    "Tests use the full tool list of the persona and the 3 read-only memory tools.",
)


@dataclass(frozen=True, slots=True)
class Case:
    chars_per_token: float
    recall_tokens: int
    growth_tokens: int
    output_tokens: int


LOW: Final = Case(4.0, 0, 300, 100)
HIGH: Final = Case(3.0, 2_000, 1_500, 800)


def probe_release(clone: Path, *, cwd: Path) -> dict[str, Any]:
    """Count the release and measure the tool definitions in a child process. No model call."""
    command = [
        sys.executable,
        "-m",
        "memtrunk_benchmarks.dolphinbench.host_probe",
        str(clone),
    ]
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            env=host_env(clone, os.environ),
            capture_output=True,
            text=True,
            timeout=600,
            stdin=subprocess.DEVNULL,
        )
        data = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        data = None
    if not isinstance(data, dict) or data.get("model_calls") != 0:
        raise RunError(
            "the release probe failed. Install the packages of the DolphinBench "
            "requirements.txt (mcp and PyYAML) in this Python, and check the clone folder"
        )
    return data


def _interaction_nano(
    price: _ledger.Price,
    tool_bytes: float,
    message_chars: float,
    calls: int,
    case: Case,
) -> float:
    per_token = case.chars_per_token
    base = (
        _qa_cost.tokens_of(round(tool_bytes), per_token)
        + SYSTEM_TOKENS
        + _qa_cost.tokens_of(round(message_chars), per_token)
        + case.recall_tokens
    )
    prompt = sum(base + turn * case.growth_tokens for turn in range(calls))
    return prompt * price.input + calls * case.output_tokens * price.output


def _phase_usd(
    price: _ledger.Price,
    personas: Mapping[str, Any],
    phase: str,
    case: Case,
    calls: int,
) -> float:
    total = 0.0
    for persona in personas.values():
        if phase == "ingestion":
            count, chars, tools = (
                persona["sessions"],
                persona["session_chars"],
                persona["tool_bytes"],
            )
        else:
            count, chars = persona["tests"], persona["test_chars"]
            tools = fmean(persona["test_tool_bytes"]) + VIEW_TOOL_BYTES
        total += count * _interaction_nano(
            price, tools, chars / max(count, 1), calls, case
        )
    return total / _ledger.NANO


def estimate(personas: Mapping[str, Any], model: str) -> dict[str, Any]:
    """Low and high USD for ingestion and tests. The judge has no price, so it has no figure."""
    price = _ledger.price_of(model)
    phases = {
        phase: {
            "label": LABEL,
            "interactions": sum(
                p["sessions" if phase == "ingestion" else "tests"]
                for p in personas.values()
            ),
            "low_usd": _phase_usd(price, personas, phase, LOW, CALLS[phase][0]),
            "high_usd": _phase_usd(price, personas, phase, HIGH, CALLS[phase][1]),
        }
        for phase in PHASES
    }
    return {
        "label": LABEL,
        "model": model,
        "phases": phases,
        "memory_usd": 0.0,
        "total_low_usd": sum(item["low_usd"] for item in phases.values()),
        "total_high_usd": sum(item["high_usd"] for item in phases.values()),
        "judge": {
            "price_known": False,
            "max_calls": JUDGE_MAX_CALLS,
            "note": "The price of the judge is not known, so the total leaves it out.",
        },
        "price_note": PRICE_NOTE,
        "assumptions": list(ASSUMPTIONS),
    }


def format_estimate(figures: Mapping[str, Any]) -> str:
    """The text of an estimate. Every figure sits on a line that starts with ESTIMATE."""
    phases = figures["phases"]
    lines = [
        f"{LABEL} of the cost of a run with {figures['model']}. No call was made.",
        *(
            f"{LABEL} {phase}: {item['low_usd']:,.2f} to {item['high_usd']:,.2f} USD "
            f"for {item['interactions']:,} interactions"
            for phase, item in phases.items()
        ),
        f"{LABEL} memory processing: {figures['memory_usd']:.2f} USD, because consolidation is off",
        (
            f"{LABEL} total without the judge: {figures['total_low_usd']:,.2f} to "
            f"{figures['total_high_usd']:,.2f} USD"
        ),
        (
            "Judge: the price is not known. It makes at most "
            f"{figures['judge']['max_calls']} calls. No figure is given for it."
        ),
        figures["price_note"],
        "Assumptions:",
        *(f"  {line}" for line in figures["assumptions"]),
    ]
    return "\n".join(lines)


def _ingestion_bytes(personas: Mapping[str, Any], assistant: int) -> float:
    first = next(iter(personas))
    return sum(
        persona["session_chars"]
        + persona["sessions"] * (RECORD_BYTES + assistant * ASSISTANT_BYTES)
        + (
            0
            if name == first
            else persona["sessions"]
            * assistant
            * (persona["tool_bytes"] + SETTINGS_BYTES)
        )
        for name, persona in personas.items()
    )


def _tests_bytes(personas: Mapping[str, Any], assistant: int) -> float:
    default = next(iter(personas.values()))["test_tool_bytes"][0] + VIEW_TOOL_BYTES
    total = 0.0
    for persona in personas.values():
        total += persona["test_chars"]
        for tools in persona["test_tool_bytes"]:
            snapshot = tools + VIEW_TOOL_BYTES
            total += RECORD_BYTES + assistant * (ASSISTANT_BYTES + TOOL_EXCHANGE_BYTES)
            if snapshot != default:
                total += assistant * (snapshot + SETTINGS_BYTES)
    return total


def package_projection(personas: Mapping[str, Any]) -> dict[str, Any]:
    """ESTIMATE of the size of the two JSON files in ``submission.zip``.

    The first record of a phase sets the default settings. Every assistant message of a later
    record with other settings carries a full copy of its settings, tool list included. The tool
    list of each persona differs, so the copies make most of the file.
    """
    files = {}
    for name, size, (low, high) in (
        ("ingestion.json", _ingestion_bytes, CALLS["ingestion"]),
        ("tests.json", _tests_bytes, CALLS["tests"]),
    ):
        low_bytes, high_bytes = size(personas, low), size(personas, high)
        files[name] = {
            "label": LABEL,
            "low_bytes": round(low_bytes),
            "high_bytes": round(high_bytes),
            "limit_bytes": JSON_LIMIT_BYTES,
            "warn": high_bytes > WARN_BYTES,
            "over_limit": high_bytes > JSON_LIMIT_BYTES,
        }
    return {"label": LABEL, "files": files, "warn_bytes": WARN_BYTES}


def format_projection(projection: Mapping[str, Any]) -> list[str]:
    lines = []
    for name, item in projection["files"].items():
        line = (
            f"{LABEL} {name}: {item['low_bytes'] / MIB:,.0f} to {item['high_bytes'] / MIB:,.0f} MiB. "
            f"The limit is {item['limit_bytes'] // MIB} MiB for each file."
        )
        if item["over_limit"]:
            line += " WARNING: the high figure passes the limit. The package stage can refuse the file."
        elif item["warn"]:
            line += f" WARNING: the high figure passes {projection['warn_bytes'] // MIB} MiB."
        lines.append(line)
    return lines


def tree_info() -> tuple[str, bool]:
    """The short commit of this source tree and whether it has changes outside ``results``."""
    here = Path(__file__).resolve().parent
    sha = git(here, "rev-parse", "--short", "HEAD", cwd=here)
    status = git(
        here,
        "status",
        "--porcelain",
        "--",
        ":/",
        ":(top,exclude)memtrunk_benchmarks/dolphinbench/results",
        cwd=here,
    )
    return (sha or "nogit"), (sha is None or bool(status))


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in VERSIONED_PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def zip_problem(path: Path) -> str | None:
    """Why *path* is not a submission archive, or None. The package stage did the full check."""
    if not path.is_file():
        return "package did not run: submission.zip is missing"
    try:
        with zipfile.ZipFile(path) as archive:
            names, damaged = sorted(archive.namelist()), archive.testzip()
    except (OSError, zipfile.BadZipFile):
        return "submission.zip is not a readable archive"
    if names != sorted(PACKAGE_FILES):
        return f"submission.zip must hold exactly: {', '.join(PACKAGE_FILES)}"
    return f"submission.zip has a damaged entry: {damaged}" if damaged else None


def package_problem(config: RunConfig) -> str | None:
    """Why the package stage did not leave a usable ``submission.zip``, or None.

    The script touches the marker after the stage ends, so a real zip is a little older than the
    marker and never newer. A zip that is older by more than ``ZIP_SLACK_SECONDS`` is a leftover of
    an earlier run. A zip that is newer by more than ``ZIP_NEWER_SECONDS`` was written after the
    stage, so it is not the output of the stage.
    """
    marker = config.file(PACKAGE_MARKER)
    if not marker.is_file():
        return "the package stage did not finish: its marker is missing"
    if reason := zip_problem(config.file("submission.zip")):
        return reason
    age = config.file("submission.zip").stat().st_mtime - marker.stat().st_mtime
    if age < -ZIP_SLACK_SECONDS:
        return "submission.zip is older than the package stage marker: it is a leftover"
    if age > ZIP_NEWER_SECONDS:
        return "submission.zip is newer than the package stage marker: it was written later"
    return None


def leaderboard_verdict(
    config: RunConfig, grading: str, *, incomplete: bool
) -> tuple[bool, str]:
    """True only for a finished judged run with a fresh, valid package. Never from a summary."""
    if grading != "judged":
        return False, "partial grading never gives a valid leaderboard result"
    if incomplete:
        return False, "the run is not finished: DONE is missing"
    if reason := package_problem(config):
        return False, reason
    return True, "the official package stage wrote a valid submission.zip"


def _evidence(config: RunConfig, phase: str) -> dict[tuple[str, str], Path]:
    return {
        (path.parent.name, path.stem): path
        for path in sorted(config.output.glob(f"{phase}/*/*.json"))
    }


def _grade_outcome(config: RunConfig, grading: str, persona: str, test_id: str) -> str:
    if grading == "partial":
        row = _json(config.output / "partial" / persona / f"{test_id}.json")
        return row["outcome"] if isinstance(row, dict) else "not_graded"
    grade = _json(config.output / "grades" / persona / f"{test_id}.json")
    if not isinstance(grade, dict):
        return "not_graded"
    return (
        partial.PASSED
        if all(check["passed"] for check in grade["checks"])
        else partial.FAILED
    )


def _test_row(
    config: RunConfig,
    grading: str,
    key: tuple[str, str],
    path: Path,
    nano: Mapping[tuple[str, str], int],
) -> dict[str, Any]:
    persona, test_id = key
    row = json.loads(path.read_text(encoding="utf-8"))["row"]
    assistant = [m for m in row["messages"] if m["role"] == "assistant"]
    outcome = _grade_outcome(config, grading, persona, test_id)
    return {
        "persona": persona,
        "test_id": test_id,
        "outcome": outcome,
        "passed": {partial.PASSED: True, partial.FAILED: False}.get(outcome),
        "cost_usd": nano.get(key, 0) / _ledger.NANO,
        "latency_ms": row.get("duration_ms"),
        "assistant_turns": len(assistant),
        "tools": [
            call["name"]
            for message in assistant
            for call in message.get("tool_calls", [])
        ],
    }


def test_rows(
    config: RunConfig, grading: str, rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """One row for each saved test run. A row holds names and numbers, never text."""
    nano: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if row.get("phase") == "tests":
            nano[(row["persona"], row["interaction"])] += row["cost_nano"]
    return [
        _test_row(config, grading, key, path, nano)
        for key, path in _evidence(config, "tests").items()
    ]


def _judged_summary(
    rows: Sequence[Mapping[str, Any]], valid: bool, reason: str
) -> dict[str, Any]:
    graded = [row for row in rows if row["outcome"] != "not_graded"]
    passed = sum(row["passed"] is True for row in graded)
    return {
        "schema": RESULTS_SCHEMA,
        "grading": "judged",
        "leaderboard_valid": valid,
        "reason": reason,
        "tests": len(rows),
        "graded": len(graded),
        "passed": passed,
        "failed": len(graded) - passed,
        "score": passed / len(rows) if rows else None,
    }


def _partial_summary(config: RunConfig) -> dict[str, Any]:
    path = config.file("partial/summary.json")
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    graded = [
        saved
        for item in sorted(config.output.glob("partial/*/*.json"))
        if isinstance(saved := _json(item), dict) and "outcome" in saved
    ]
    if graded:
        return partial.summarize(graded)
    return {
        "schema": RESULTS_SCHEMA,
        "grading": "partial",
        "leaderboard_valid": False,
        "reason": partial.REASON,
        "warning": partial.WARNING,
        "tests": 0,
    }


def render_judged(summary: Mapping[str, Any]) -> str:
    valid = summary["leaderboard_valid"]
    banner = "" if valid else "NOT LEADERBOARD VALID. " + summary["reason"] + "\n\n"
    score = "not known" if summary["score"] is None else f"{summary['score']:.1%}"
    return (
        f"{banner}# DolphinBench result\n\n"
        f"- Tests: {summary['tests']}, graded: {summary['graded']}\n"
        f"- Passed: {summary['passed']}, failed: {summary['failed']}\n"
        f"- Score: {score}\n"
        f"- leaderboard_valid: {str(valid).lower()}. {summary['reason']}\n"
    )


def _incomplete(text: str) -> str:
    return f"{INCOMPLETE_BANNER}\n\n{text}"


def _env_booleans(config: RunConfig) -> dict[str, Any]:
    recorded = _json(config.file("env.json"))
    if isinstance(recorded, dict) and isinstance(recorded.get("names"), dict):
        return {"recorded_during_the_run": True, "names": recorded["names"]}
    return {"recorded_during_the_run": False, "names": {}}


def _counts(
    config: RunConfig, totals: Mapping[str, Mapping[str, int]]
) -> dict[str, Any]:
    done = {
        phase: Counter(persona for persona, _ in _evidence(config, phase))
        for phase in PHASES
    }
    complete = all(
        done[phase][persona] == counts[phase]
        for persona, counts in totals.items()
        for phase in PHASES
    )
    return {
        "evidence": {phase: dict(done[phase]) for phase in PHASES},
        "release": {persona: dict(counts) for persona, counts in totals.items()},
        "full_run": complete,
    }


def build_manifest(
    config: RunConfig,
    state: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    incomplete: bool,
    verdict: tuple[bool, str],
    created: datetime,
    tree: tuple[str, bool],
) -> dict[str, Any]:
    fingerprint = _json(config.file("run.json")) or {}
    by_phase = {
        phase: sum(r["cost_nano"] for r in rows if r.get("phase") == phase)
        / _ledger.NANO
        for phase in PHASES
    }
    return {
        "schema": RESULTS_SCHEMA,
        "created_utc": created.isoformat(timespec="seconds"),
        "tree": {"sha": tree[0], "dirty": tree[1]},
        "packages": _versions(),
        "python": platform.python_version(),
        "dolphinbench_commit": git_head(config.clone, cwd=config.output),
        "release_digest": fingerprint.get("release"),
        "identity_digest": _digest(fingerprint["configuration"])
        if "configuration" in fingerprint
        else None,
        "options": config.options,
        "grading": state["grading"],
        "leaderboard_valid": verdict[0],
        "leaderboard_reason": verdict[1],
        "incomplete": incomplete,
        "cost_usd": {**by_phase, "total": spent_usd(list(rows))},
        "budget_usd": state.get("budget_usd"),
        "env_names_set": _env_booleans(config),
        **_counts(config, release_totals(config.clone)),
    }


def folder_name(
    options: Mapping[str, Any],
    grading: str,
    created: datetime,
    tree: tuple[str, bool],
    *,
    incomplete: bool = False,
) -> str:
    """``<UTC date>-<tree sha>-<model>-<arm>`` plus ``-partial``, ``-incomplete`` and ``-dirty``."""
    model = options.get("model", agent_loop.DEFAULT_MODEL)
    parts = [
        created.strftime("%Y-%m-%d"),
        tree[0],
        str(model),
        str(options.get("arm", ARM)),
    ]
    flags = [
        flag
        for flag, on in (
            ("partial", grading == "partial"),
            ("incomplete", incomplete),
            ("dirty", tree[1]),
        )
        if on
    ]
    return "-".join(parts + flags)


def _write(folder: Path, name: str, data: bytes | str) -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))


def _checksums(folder: Path) -> str:
    return "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(folder).as_posix()}\n"
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS"
    )


def _index_row(
    name: str, manifest: Mapping[str, Any], summary: Mapping[str, Any]
) -> str:
    score = (
        f"{summary['score_lower']:.1%} to {summary['score_upper']:.1%}"
        if manifest["grading"] == "partial" and "score_lower" in summary
        else f"{summary['score']:.1%}"
        if summary.get("score") is not None
        else "not known"
    )
    return (
        f"| {name} | {manifest['created_utc']} | {manifest['grading']} | "
        f"{str(manifest['leaderboard_valid']).lower()} | {str(not manifest['incomplete']).lower()} | "
        f"{score} | {manifest['cost_usd']['total']:.4f} |\n"
    )


def _append_index(results: Path, row: str) -> None:
    index = results / "INDEX.md"
    text = index.read_text(encoding="utf-8") if index.exists() else INDEX_HEADER
    if NO_RUN_YET in text.splitlines():
        text = "\n".join(line for line in text.splitlines() if line != NO_RUN_YET)
        text = text.lstrip("\n") + "\n"
    index.write_text(text + row, encoding="utf-8")


def _dump(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode()


def _summary_files(
    config: RunConfig,
    grading: str,
    tests: Sequence[Mapping[str, Any]],
    *,
    incomplete: bool,
    verdict: tuple[bool, str],
) -> tuple[dict[str, Any], bytes, str]:
    """The summary, the bytes of ``summary.json`` and the text of ``RESULTS.md``."""
    flag = {"incomplete": True} if incomplete else {}
    if grading == "judged":
        summary = _judged_summary(tests, *verdict)
        return summary, _dump(summary | flag), render_judged(summary)
    verbatim = config.file("partial/summary.json")
    summary = _partial_summary(config) | {"leaderboard_valid": False}
    text = (
        partial.render_markdown(summary)
        if summary.get("personas")
        else partial.BANNER + "\n"
    )
    saved = _json(verbatim)
    untouched = isinstance(saved, dict) and saved.get("leaderboard_valid") is False
    raw = (
        verbatim.read_bytes() if untouched and not incomplete else _dump(summary | flag)
    )
    return summary, raw, text


def default_results_dir() -> Path:
    """The folder inside this source tree for an editable checkout, else ``./results``.

    An installed package sits in site-packages, so a write there would be wrong. The package
    folder counts as a checkout when it is in a git work tree, is not ignored and can be written.
    """
    here = Path(__file__).resolve().parent
    if "site-packages" not in here.parts and os.access(here, os.W_OK):
        inside = git(here, "rev-parse", "--is-inside-work-tree", cwd=here) == "true"
        if inside and git(here, "check-ignore", "-q", str(here), cwd=here) is None:
            return here / "results"
    return Path.cwd() / "results"


def _write_folder(
    folder: Path,
    config: RunConfig,
    rows: Sequence[Mapping[str, Any]],
    files: Mapping[str, Any],
) -> None:
    _write(folder, "manifest.json", _dump(files["manifest"]))
    _write(folder, "summary.json", files["summary_bytes"])
    _write(folder, "RESULTS.md", files["text"])
    _write(
        folder,
        "cost.json",
        _dump(
            files["manifest"]["cost_usd"]
            | {"rows": len(rows), "incomplete": files["manifest"]["incomplete"]}
        ),
    )
    _write(
        folder, "tests.jsonl", "".join(json.dumps(row) + "\n" for row in files["tests"])
    )
    for source, target in (
        (config.file(LOG_NAME), "run.log.gz"),
        (config.ledger, "ledger.jsonl.gz"),
    ):
        raw = source.read_bytes() if source.exists() else b""
        _write(folder, f"logs/{target}", gzip.compress(raw, mtime=0))
    _write(folder, "SHA256SUMS", _checksums(folder))


def collect(
    config: RunConfig,
    *,
    results_dir: Path | None = None,
    allow_incomplete: bool = False,
    now: datetime | None = None,
) -> Path:
    """Write the results folder of a run and return its path."""
    state = read_state(config.output)
    if state is None:
        raise RunError("the run never started: state.json is missing")
    incomplete = not config.file(DONE_NAME).exists()
    if incomplete and not allow_incomplete:
        raise RunError(
            "the run is not finished: DONE is missing. Use --allow-incomplete to collect it"
        )
    rows, grading = ledger_rows(config), state["grading"]
    created, tree = now or datetime.now(UTC), tree_info()
    tests = test_rows(config, grading, rows)
    verdict = leaderboard_verdict(config, grading, incomplete=incomplete)
    summary, summary_bytes, text = _summary_files(
        config, grading, tests, incomplete=incomplete, verdict=verdict
    )
    manifest = build_manifest(
        config,
        state,
        rows,
        incomplete=incomplete,
        verdict=verdict,
        created=created,
        tree=tree,
    )
    name = folder_name(config.options, grading, created, tree, incomplete=incomplete)
    results = Path(results_dir) if results_dir else default_results_dir()
    if (folder := results / name).exists():
        raise RunError(
            f"the results folder {folder} exists: remove it or choose --results-dir"
        )
    files = {
        "manifest": manifest,
        "summary_bytes": summary_bytes,
        "text": _incomplete(text) if incomplete else text,
        "tests": tests,
    }
    _write_folder(folder, config, rows, files)
    _append_index(results, _index_row(name, manifest, summary))
    return folder
