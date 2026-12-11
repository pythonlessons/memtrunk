#!/usr/bin/env python3
"""Recompute the numbers of the committed results of a benchmark and check every claim.

Usage: verify_results.py [--benchmark NAME] [--results DIR] [--markdown FILE ...] [--run DIR]

No model call and no network. The script reads only ``questions.jsonl`` and the other files of
each result directory. It checks two things.

1. Each result directory. ``questions.jsonl`` parses and holds unique ids. ``summary.json`` agrees
   with the rows (questions and correct answers, overall and for each category). ``SHA256SUMS``
   lists every file of the directory and each hash matches. The directory stays under 2 MB.
2. Each marked table block of the Markdown files. A block starts with a line such as
   ``<!-- results:begin accuracy run=RUN_ID -->`` and ends with ``<!-- results:end -->``. The
   script recomputes the cells of the table from the rows of the named runs. See
   ``results/README.md`` for the three block kinds: ``accuracy``, ``paired`` and ``index``.

An empty ``results`` directory with no block passes. The exit status is 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bench_stats as stats
import history_tables
import metrics_build
import metrics_schema
import run_addendum
import stats_util
import tables
from bench_profile import BENCHMARK_DOCUMENT, LOCOMO, PROFILES, Profile

BEGIN = re.compile(r"^<!--\s*results:begin\s+([\w-]+)((?:\s+\w+=\S+)*)\s*-->\s*$")
END = re.compile(r"^<!--\s*results:end\s*-->\s*$")
SKIPPED_DIRECTORIES = frozenset({"runs", "data"})
NUMBER = re.compile(r"^[<+-]?\s*[0-9][0-9,]*(?:\.[0-9]+)?$")

ACCURACY_COLUMNS = (
    "scope",
    "questions",
    "correct",
    "accuracy %",
    "wilson low %",
    "wilson high %",
)
RETRIEVAL_COLUMNS = (
    "scope",
    "questions",
    "hits",
    "recall_any@5 %",
    "wilson low %",
    "wilson high %",
)
PAIRED_COLUMNS = (
    "scope", "questions", "a %", "b %", "difference", "interval low", "interval high",
    "gained", "lost", "p",
)  # fmt: skip
INDEX_COLUMNS = tuple(name.lower() for name in tables.INDEX_COLUMNS)
METRICS_COLUMNS = ("metric", "value")
MODES_COLUMNS = tuple(name.lower() for name in tables.MODE_HEADER)
REQUIRED_ROW_KEYS = ("id", "category", "split", "correct")


@dataclass(frozen=True, slots=True)
class Block:
    kind: str
    attributes: dict[str, str]
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    source: str
    line: int


def cells(line: str) -> tuple[str, ...]:
    return tuple(cell.strip() for cell in line.strip().strip("|").split("|"))


def outside_fences(lines: Sequence[str]) -> list[str]:
    """The lines with the content of fenced code blocks blanked, so that examples are not claims."""
    inside = False
    kept = []
    for line in lines:
        if line.lstrip().startswith("```"):
            inside = not inside
            kept.append("")
        else:
            kept.append("" if inside else line)
    return kept


def parse_blocks(text: str, source: str) -> tuple[list[Block], list[str]]:
    """The marked blocks of a Markdown text, and the problems of the markers.

    A marker inside a fenced code block is an example and is ignored."""
    blocks: list[Block] = []
    problems: list[str] = []
    lines = outside_fences(text.splitlines())
    index = 0
    while index < len(lines):
        if not (begin := BEGIN.match(lines[index])):
            index += 1
            continue
        start = index + 1
        attributes = dict(part.split("=", 1) for part in begin.group(2).split())
        stop = next((i for i in range(start, len(lines)) if END.match(lines[i])), None)
        if stop is None:
            problems.append(f"{source}:{start}: a results:begin block has no results:end")
            break
        table = [line for line in lines[start:stop] if line.strip().startswith("|")]
        if len(table) < 2:
            problems.append(f"{source}:{start}: the block holds no table")
        else:
            header = tuple(name.lower() for name in cells(table[0]))
            rows = tuple(cells(line) for line in table[2:])
            blocks.append(Block(begin.group(1), attributes, header, rows, source, start))
        index = stop + 1
    return blocks, problems


def number_matches(cell: str, value: float) -> bool:
    """A cell matches when its number equals the value rounded to the decimals of the cell."""
    text = cell.strip().replace("%", "")
    if not NUMBER.match(text):
        return False
    bound = text.startswith("<")
    digits = text.lstrip("<+ ").replace(",", "")
    shown = float(digits)
    if bound:
        return value < shown or round(value, len(digits.partition(".")[2])) == shown
    decimals = len(digits.partition(".")[2])
    return abs(round(value, decimals) - shown) < 1e-9


def load_run(results: Path, run_id: str, problems: list[str], where: str) -> dict[str, Any] | None:
    directory = results / run_id
    try:
        return stats.load_questions(directory)
    except FileNotFoundError:
        problems.append(f"{where}: the result {run_id} is missing")
        return None
    except (OSError, ValueError, KeyError) as exc:
        problems.append(
            f"{where}: the result {run_id} has no readable questions.jsonl ({type(exc).__name__})"
        )
        return None


def shown(exc: Exception) -> str:
    """The text of an error without an absolute path: only the name of the file."""
    if isinstance(exc, OSError) and exc.filename:
        return Path(str(exc.filename)).name
    return str(exc)


def run_kind_of(directory: Path) -> str:
    """``retrieval`` or ``qa``, as the ``run.json`` of a result directory names it."""
    path = directory / "run.json"
    if not path.is_file():
        return "qa"
    return str(json.loads(path.read_text(encoding="utf-8")).get("kind", "qa"))


def profile_of(directory: Path) -> Profile:
    """The profile that a result directory names in its own ``metrics.json``. LoCoMo if none."""
    try:
        metrics = tables.load_metrics(directory)
    except ValueError:
        metrics = None
    return PROFILES.get(((metrics or {}).get("run") or {}).get("benchmark", ""), LOCOMO)


def check_columns(block: Block, wanted: Sequence[str], problems: list[str]) -> bool:
    if block.header == tuple(wanted):
        return True
    problems.append(
        f"{block.source}:{block.line}: the {block.kind} table needs the columns "
        f"{' | '.join(wanted)}"
    )
    return False


def verify_accuracy(block: Block, results: Path, problems: list[str]) -> None:
    where = f"{block.source}:{block.line}"
    run_id = block.attributes.get("run", "")
    columns = (
        RETRIEVAL_COLUMNS if run_kind_of(results / run_id) == "retrieval" else ACCURACY_COLUMNS
    )
    if not check_columns(block, columns, problems):
        return
    if (rows := load_run(results, run_id, problems, where)) is None:
        return
    flat = list(rows.values())
    directory = results / block.attributes["run"]
    counts = stats.accuracy_rows(flat, profile_of(directory))
    means = {"task-averaged": stats.task_averaged(flat)}
    if run_kind_of(directory) == "retrieval":
        counts |= stats.retrieval_counts(flat, stats.load_abstention(directory))
        means |= {name: value * 100 for name, value in stats.retrieval_means(flat).items()}
    for row in block.rows:
        scope, questions, correct, accuracy, low_cell, high_cell = row
        if scope in means:
            average = means[scope]
            if average is None or not number_matches(accuracy, average):
                problems.append(f"{where}: {scope} is {accuracy!r}, the run gives {average}")
            if not number_matches(questions, len(flat)):
                problems.append(
                    f"{where}: {scope} questions is {questions!r}, the run has {len(flat)}"
                )
            continue
        if scope not in counts:
            problems.append(f"{where}: the scope {scope!r} has no question in the run")
            continue
        total, right = counts[scope]
        low, high = stats.wilson(right, total)
        expected = (
            (questions, total), (correct, right), (accuracy, right / total * 100),
            (low_cell, low), (high_cell, high),
        )  # fmt: skip
        for (cell, value), name in zip(expected, columns[1:], strict=True):
            if not number_matches(cell, value):
                problems.append(f"{where}: {scope} {name} is {cell!r}, the run gives {value:.4f}")


def verify_paired(block: Block, results: Path, problems: list[str]) -> None:
    where = f"{block.source}:{block.line}"
    if not check_columns(block, PAIRED_COLUMNS, problems):
        return
    a = load_run(results, block.attributes.get("a", ""), problems, where)
    b = load_run(results, block.attributes.get("b", ""), problems, where)
    if a is None or b is None:
        return
    scopes = stats.paired_scopes(a, b, None, profile_of(results / block.attributes["b"]))
    for row in block.rows:
        scope = row[0]
        if (found := scopes.get(scope)) is None:
            problems.append(f"{where}: the scope {scope!r} has no paired questions")
            continue
        values = (
            found.questions, found.accuracy_a, found.accuracy_b, found.difference, found.low,
            found.high, found.gained, found.lost, found.p_value,
        )  # fmt: skip
        for cell, value, name in zip(row[1:], values, PAIRED_COLUMNS[1:], strict=True):
            if not number_matches(cell, value):
                problems.append(f"{where}: {scope} {name} is {cell!r}, the run gives {value:.4f}")


def verify_index(block: Block, results: Path, problems: list[str]) -> None:
    where = f"{block.source}:{block.line}"
    if not check_columns(block, INDEX_COLUMNS, problems):
        return
    for row in block.rows:
        run_id = row[0].strip("[]`").split("](")[0]
        if (rows := load_run(results, run_id, problems, where)) is None:
            continue
        total, right = stats.accuracy_rows(rows.values())["overall"]
        low, high = stats.wilson(right, total)
        pairs = zip(row[4:9], (total, right, right / total * 100, low, high), strict=True)
        for (cell, value), name in zip(pairs, INDEX_COLUMNS[4:9], strict=True):
            if not number_matches(cell, value):
                problems.append(f"{where}: {run_id} {name} is {cell!r}, the run gives {value:.4f}")
        if (metrics := tables.valid_metrics(results / run_id)) is None:
            problems.append(f"{where}: the run {run_id!r} has no valid metrics.json")
            continue
        for name, expected in tables.index_extras(metrics).items():
            cell = row[INDEX_COLUMNS.index(name.lower())]
            if cell != tables.cell(expected):
                problems.append(
                    f"{where}: {run_id} {name} is {cell!r}, metrics.json gives {expected!r}"
                )


def run_folder(results: Path, run_id: str) -> Path:
    """The results folder that holds a run: this one, or the folder of another benchmark.

    The page ``docs/benchmarks.md`` quotes runs of the LoCoMo folder, and every benchmark checks it."""
    if (results / run_id).is_dir():
        return results
    return next(
        (
            p.folder / "results"
            for p in PROFILES.values()
            if (p.folder / "results" / run_id).is_dir()
        ),
        results,
    )


def verify_metrics_block(block: Block, results: Path, problems: list[str]) -> None:
    where = f"{block.source}:{block.line}"
    if not check_columns(block, METRICS_COLUMNS, problems):
        return
    run_id, section = block.attributes.get("run", ""), block.attributes.get("section", "")
    folder = run_folder(results, run_id)
    if not (folder / run_id).is_dir():
        problems.append(f"{where}: the result {run_id} is missing")
        return
    metrics = tables.valid_metrics(folder / run_id)
    if metrics is None or section not in tables.SECTIONS:
        problems.append(
            f"{where}: the run {run_id!r} has no valid metrics.json, or the section {section!r} is unknown"
        )
        return
    expected = [
        (tables.cell(f"`{path}`"), tables.cell(text))
        for path, text in tables.metric_rows(metrics, section)
    ]
    if list(block.rows) != expected:
        wrong = next((a for a, b in zip(block.rows, expected, strict=False) if a != b), None)
        problems.append(
            f"{where}: the {section} table does not match metrics.json of {run_id}"
            + (
                f" (first difference: {wrong[0]})"
                if wrong
                else f" ({len(block.rows)} rows, expected {len(expected)})"
            )
        )


def verify_modes(block: Block, results: Path, problems: list[str]) -> None:
    where = f"{block.source}:{block.line}"
    if not check_columns(block, MODES_COLUMNS, problems):
        return
    presets = [name for name in block.attributes.get("presets", "").split(",") if name]
    chosen = tables.select_runs(results, presets)
    expected = [tuple(tables.cell(c) for c in tables.mode_row(p, chosen[p])) for p in presets]
    if list(block.rows) != expected:
        problems.append(
            f"{where}: the modes table is out of date: run render_results.py to write it again"
        )


def history_results(block: Block, results: Path) -> Path:
    """The results folder of a history block: this one when it holds the table or the notes of
    the block, else the one of the benchmark that the block names."""
    table = block.attributes.get("table")
    if table is not None and table in history_tables.load_spec(results):
        return results
    if table is None and (results / history_tables.NOTES_NAME).is_file():
        return results
    return PROFILES[block.attributes.get("benchmark", "locomo")].folder / "results"


def table_lines(text: str) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
    lines = [line for line in text.splitlines() if line.strip().startswith("|")]
    return tuple(name.lower() for name in cells(lines[0])), [cells(line) for line in lines[2:]]


def verify_history(block: Block, results: Path, problems: list[str]) -> None:
    where = f"{block.source}:{block.line}"
    benchmark = block.attributes.get("benchmark", "locomo")
    table_id = block.attributes.get("table", "")
    folder = history_results(block, results)
    if table_id not in history_tables.load_spec(folder):
        problems.append(f"{where}: the history table {table_id!r} is not in history.toml")
        return
    header, rows = table_lines(history_tables.history_table(benchmark, table_id, folder))
    if block.header != header or list(block.rows) != rows:
        problems.append(
            f"{where}: the history table {table_id!r} does not match the committed runs: "
            "run render_results.py to write it again"
        )


def verify_gold_notes(block: Block, results: Path, problems: list[str]) -> None:
    where = f"{block.source}:{block.line}"
    folder = history_results(block, results)
    profile = PROFILES[block.attributes.get("benchmark", "locomo")]
    header, rows = table_lines(history_tables.gold_notes_table(folder, profile))
    if block.header != header or list(block.rows) != rows:
        problems.append(
            f"{where}: the gold notes table does not match {history_tables.NOTES_NAME}: "
            "run render_results.py to write it again"
        )


VERIFIERS: dict[str, Callable[[Block, Path, list[str]], None]] = {
    "accuracy": verify_accuracy,
    "paired": verify_paired,
    "index": verify_index,
    "metrics": verify_metrics_block,
    "modes": verify_modes,
    "history": verify_history,
    "gold-notes": verify_gold_notes,
}


def files_of(directory: Path) -> Iterator[Path]:
    return (path for path in sorted(directory.rglob("*")) if path.is_file())


def verify_sums(directory: Path, problems: list[str]) -> None:
    sums = directory / "SHA256SUMS"
    if not sums.is_file():
        problems.append(f"{directory.name}: SHA256SUMS is missing")
        return
    listed: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        listed[name] = digest
    present = {path.relative_to(directory).as_posix() for path in files_of(directory)}
    present.discard("SHA256SUMS")
    for name in sorted(present - listed.keys()):
        problems.append(f"{directory.name}: {name} is not in SHA256SUMS")
    for name, digest in sorted(listed.items()):
        target = directory / name
        if not target.is_file():
            problems.append(f"{directory.name}: SHA256SUMS lists {name}, which is missing")
        elif hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            problems.append(f"{directory.name}: {name} does not match its hash in SHA256SUMS")


def verify_summary(directory: Path, rows: dict[str, dict[str, Any]], problems: list[str]) -> None:
    path = directory / "summary.json"
    if not path.is_file():
        problems.append(f"{directory.name}: summary.json is missing")
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    groups = summary.get("by_category") or summary.get("by_question_type") or {}
    claimed = {"overall": summary["overall"], **groups}
    counts = stats.accuracy_rows(rows.values(), profile_of(directory))
    for scope, (total, right) in counts.items():
        if scope == stats.ANSWERABLE:
            continue
        block = claimed.get(scope, {})
        if (block.get("questions"), block.get("correct")) != (total, right):
            problems.append(
                f"{directory.name}: summary.json {scope} says "
                f"{block.get('questions')} questions and {block.get('correct')} correct, "
                f"questions.jsonl has {total} and {right}"
            )
    for scope in claimed.keys() - counts.keys():
        problems.append(
            f"{directory.name}: summary.json has the scope {scope!r}, the rows have none"
        )


def check_run_record(directory: Path, metrics: dict[str, Any], problems: list[str]) -> None:
    """Compare run.json with the run section of metrics.json: the two must tell the same story."""
    name = directory.name
    path = directory / "run.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        problems.append(f"{name}: run.json is missing")
        return
    except ValueError:
        problems.append(f"{name}: run.json is not valid JSON")
        return
    pairs = {
        "run_id": ("runId", record.get("run_id")),
        "preset": ("preset", record.get("preset")),
        "mode": ("mode", record.get("mode")),
        "smoke": ("smoke", record.get("smoke")),
        "historical": ("historical", record.get("historical", False)),
    }
    for key, (field, value) in pairs.items():
        default = False if field == "historical" else None
        if value != metrics["run"].get(field, default):
            problems.append(f"{name}: run.json {key} differs from metrics.json run.{field}")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_twin(directory: Path, metrics: dict[str, Any], problems: list[str]) -> None:
    """Tie the source of a twin to its manifest, to metrics.json and to the source result.

    ``manifest.from_run`` names the run id and the manifest hash of the source. ``metrics.json``
    holds the same run id and the first 16 characters of the hash. When the source result sits in
    the same folder, the hash of its committed manifest must equal the recorded hash."""
    name = directory.name
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        manifest = {}
    except (OSError, ValueError):
        problems.append(f"{name}: manifest.json is not valid JSON")
        return
    origin = manifest.get("from_run") or {}
    run_id, full = origin.get("runId"), origin.get("manifestSha256")
    short = str(full)[: metrics_build.SOURCE_HASH_LENGTH] if full else None
    recorded = metrics["reproducibility"]
    for key, expected in (("sourceRunId", run_id), ("sourceManifestSha256", short)):
        if recorded[key]["value"] != expected:
            problems.append(
                f"{name}: metrics.json reproducibility.{key} differs from manifest.json from_run"
            )
    if manifest.get(metrics_build.SOURCE_SHARDS_FIELD) and (
        metrics_build.SOURCE_SHARDS_FIELD not in (recorded["sourceRunId"]["nullReason"] or "")
    ):
        problems.append(
            f"{name}: manifest.json lists {metrics_build.SOURCE_SHARDS_FIELD}, "
            "but metrics.json reproducibility.sourceRunId does not name that field"
        )
    if (manifest.get("modelDifference") is True) != ("modelDifference" in recorded):
        problems.append(
            f"{name}: metrics.json reproducibility.modelDifference differs from manifest.json"
        )
    shards = manifest.get(metrics_build.SOURCE_SHARDS_FIELD)
    if "modelDifference" in manifest and not (run_id or shards):
        problems.append(f"{name}: manifest.json holds modelDifference but no from_run")
    if manifest.get("modelDifference") is True:
        preset = metrics["run"]["preset"]
        path = profile_of(directory).folder / "config" / "presets" / f"{preset}.toml"
        declared = path.is_file() and tomllib.loads(path.read_text(encoding="utf-8")).get(
            "allow_model_difference"
        )
        if declared is not True:
            problems.append(
                f"{name}: manifest.json holds modelDifference, "
                f"but the preset {preset} does not set allow_model_difference"
            )
    if run_id and full:
        check_source(directory, run_id, full, "from_run", problems)
    if shards is not None:
        check_source_shards(directory, manifest, problems)


def check_source(
    directory: Path, run_id: object, full: object, field: str, problems: list[str]
) -> None:
    """When the source result sits in the same folder, its committed manifest must hash to *full*."""
    source = directory.parent / str(run_id)
    if (
        (source / "manifest.json").is_file()
        and not is_historical(source)
        and sha256_of(source / "manifest.json") != full
    ):
        problems.append(
            f"{directory.name}: the manifest of the source result {run_id} does not match "
            f"{field}.manifestSha256"
        )


def check_source_shards(directory: Path, manifest: dict[str, Any], problems: list[str]) -> None:
    """A joined twin lists one source for each shard. Every record needs a run id and a hash."""
    name, field = directory.name, metrics_build.SOURCE_SHARDS_FIELD
    shards = manifest[field]
    if manifest.get("from_run"):
        problems.append(f"{name}: manifest.json holds both from_run and {field}")
    if not (
        isinstance(shards, list)
        and shards
        and all(isinstance(s, dict) and s.get("runId") and s.get("manifestSha256") for s in shards)
    ):
        problems.append(
            f"{name}: manifest.json {field} must list records with runId and manifestSha256"
        )
        return
    if len({s["runId"] for s in shards}) != len(shards):
        problems.append(f"{name}: manifest.json {field} names a source run twice")
    for index, shard in enumerate(shards, 1):
        check_source(
            directory, shard["runId"], shard["manifestSha256"], f"{field}[{index}]", problems
        )


REUSE_MODES = ("auto", "partial", "never", "skipped", "mixed")
ACCOUNTED_MODES = ("auto", "partial", "never")


def ingest_rows(directory: Path, problems: list[str]) -> dict[str, dict[str, Any]] | None:
    """The ingest rows of a run folder by case id, or None when the folder holds no ingest.jsonl.

    A committed result folder has no ingest.jsonl: the check of the rows then does not run."""
    path = directory / "ingest.jsonl"
    if not path.is_file():
        return None
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        return {row["id"]: row for row in rows}
    except (OSError, ValueError, KeyError, TypeError):
        problems.append(f"{directory.name}: ingest.jsonl cannot be read as rows with an id")
        return None


def check_reuse(directory: Path, metrics: dict[str, Any], problems: list[str]) -> None:
    """Tie the ``reuse`` block of the manifest to the ingest rows and to the reason text.

    The cases that the run loaded and the cases that it built must cover the cases of the run
    once each. A loaded case needs a ``reusedFrom`` and the digest that its ingest row records."""
    name, field = directory.name, metrics_build.REUSE_FIELD
    try:
        block = json.loads((directory / "manifest.json").read_text(encoding="utf-8")).get(field)
    except (OSError, ValueError):
        return
    if block is None:
        return
    reused, built = (
        block.get(key) if isinstance(block, dict) else None for key in ("reused", "built")
    )
    if not (
        isinstance(reused, list)
        and isinstance(built, list)
        and all(isinstance(item, dict) for item in reused)
    ):
        problems.append(f"{name}: manifest.json {field} must hold the lists reused and built")
        return
    mode = block.get("mode")
    if mode not in REUSE_MODES:
        problems.append(f"{name}: manifest.json {field}.mode {mode!r} is not one of {REUSE_MODES}")
    cases = [item.get("case") for item in reused]
    if len(set(cases)) != len(cases) or len(set(built)) != len(built):
        problems.append(f"{name}: manifest.json {field} names a case twice")
    if overlap := sorted(set(cases) & set(built)):
        problems.append(f"{name}: manifest.json {field} lists reused cases as built: {overlap[:3]}")
    if reused and mode in ("never", "skipped"):
        problems.append(f"{name}: manifest.json {field} has reused cases in the mode {mode}")
    if mode in ACCOUNTED_MODES and len(cases) + len(built) != block.get("requested"):
        problems.append(
            f"{name}: manifest.json {field} accounts for {len(cases) + len(built)} cases, "
            f"it requested {block.get('requested')}"
        )
    carried = sum(int(item.get("summarizerCalls") or 0) for item in reused)
    if carried != block.get("summarizerCallsCarried"):
        problems.append(
            f"{name}: manifest.json {field}.summarizerCallsCarried differs from the sum of the "
            f"summarizerCalls of the reused cases ({carried})"
        )
    reason = metrics["reproducibility"]["sourceRunId"].get("nullReason") or ""
    if reused and field not in reason:
        problems.append(
            f"{name}: manifest.json lists reused cases, but metrics.json "
            "reproducibility.sourceRunId does not name the field reuse"
        )
    if (rows := ingest_rows(directory, problems)) is None:
        return
    for item in reused:
        row = rows.get(item.get("case"), {})
        if not row.get("reusedFrom"):
            problems.append(
                f"{name}: the ingest row of the reused case {item.get('case')} has no reusedFrom"
            )
        elif row.get("corpusSha256") != item.get("digest"):
            problems.append(
                f"{name}: the digest of the reused case {item.get('case')} differs from the "
                "corpusSha256 of its ingest row"
            )
    # A twin copies ingest.jsonl from its source, rows with reusedFrom included. Its own block says
    # "skipped" and lists no case. The source of the twin, not the twin, loaded those cases.
    if mode != "skipped" and (
        stray := sorted(
            case for case, row in rows.items() if row.get("reusedFrom") and case not in cases
        )
    ):
        problems.append(
            f"{name}: ingest.jsonl has reusedFrom rows that {field} does not list: {stray[:3]}"
        )
    if mode in ACCOUNTED_MODES and set(cases) | set(built) != set(rows):
        problems.append(f"{name}: the cases of {field} differ from the cases of ingest.jsonl")


def check_partial(directory: Path, metrics: dict[str, Any], problems: list[str]) -> None:
    """Tie a partial run to its label: the missing shards of the manifest and of metrics.json agree.

    A manifest that names missing shards needs the key in metrics.json, the label in the subset
    and counts that fit the shards. A label or a key without missing shards in the manifest is
    refused too, so a partial run is never shown as a whole one."""
    name = directory.name
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    missing = manifest.get("missing_shards")
    recorded = metrics["reproducibility"].get("missingShards")
    subset = metrics["run"].get("subset") or {}
    if missing != recorded:
        problems.append(
            f"{name}: metrics.json reproducibility.missingShards differs from manifest.json"
        )
    if ("partial" in subset) != bool(missing) or subset.get("partial") != stats_util.partial_label(
        manifest
    ):
        problems.append(
            f"{name}: a partial run needs the partial label in the subset of metrics.json"
        )
    results = directory / "RESULTS.md"
    if results.is_file():
        notice = stats_util.partial_notice(stats_util.partial_label(manifest) or "")
        if bool(missing) != ("- Partial run:" in results.read_text(encoding="utf-8")) or (
            missing and notice not in results.read_text(encoding="utf-8")
        ):
            problems.append(
                f"{name}: RESULTS.md must name the partial run with the label, and only a partial run"
            )
    if not missing:
        return
    count = manifest.get("shards")
    if not (
        isinstance(count, int)
        and sorted(set(missing)) == missing
        and all(isinstance(i, int) and 1 <= i <= count for i in missing)
        and len(manifest.get("shard_run_ids") or []) == count - len(missing)
        and manifest.get("planned_questions")
        == manifest.get("questions", 0) + manifest.get("missing_questions", -1)
    ):
        problems.append(
            f"{name}: manifest.json names missing shards that do not fit its shard counts"
        )


def check_deadline(directory: Path, metrics: dict[str, Any], problems: list[str]) -> None:
    """Check the addendum of a result and the recall deadline that metrics.json states.

    The addendum must be valid, must agree with the manifest, and metrics.json must hold what the
    manifest and the addendum give. A result from before the field has no key and no addendum."""
    name = directory.name
    try:
        addendum = run_addendum.load(directory)
    except ValueError:
        problems.append(f"{name}: {run_addendum.NAME} is not valid JSON")
        return
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        manifest = {}
    except ValueError:
        return
    if addendum is not None:
        found = run_addendum.problems(addendum) or run_addendum.consistency_problems(
            addendum, manifest
        )
        problems += [f"{name}: {run_addendum.NAME}: {text}" for text in found]
        if found:
            return
    recorded = metrics["reproducibility"]
    expected = metrics_build.recall_deadline(manifest, addendum)
    stated = [key for key in expected if key in recorded]
    if not stated and expected["recallDeadlineSource"] is None:
        return
    if not stated:
        problems.append(
            f"{name}: metrics.json does not state the recall deadline that the run records"
        )
        return
    for key in expected:
        if recorded.get(key) != expected[key]:
            problems.append(
                f"{name}: metrics.json reproducibility.{key} does not match the manifest and the addendum"
            )


def is_historical(directory: Path) -> bool:
    try:
        record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(record.get("historical", False))


def check_resources(name: str, metrics: dict[str, Any], problems: list[str]) -> None:
    """Recompute ``quietHost`` from the recorded load, CPU count and runner count."""
    resources = metrics["resources"]
    first = [
        loads[0]
        for key in ("ingestStart", "recallStart")
        if (loads := resources["loadAverage"][key]["value"])
    ]
    expected = metrics_build.quiet_host(
        resources["cpu"]["count"]["value"], first, resources["concurrentJobs"]["value"]
    )
    if resources["quietHost"] != expected:
        problems.append(f"{name}: metrics.json resources.quietHost does not follow its own rule")


COST_ROUNDING = 2e-6


def check_cost(name: str, metrics: dict[str, Any], problems: list[str]) -> None:
    """Recompute the cost of each stage from the tokens and the recorded prices."""
    cost = metrics["cost"]
    roles = {"ingestSummarizer": "summarizer", "reader": "reader", "judge": "judge"}
    parts = []
    for stage, role in roles.items():
        block = cost["stages"][stage]
        prompt, completion = block["promptTokens"]["value"], block["completionTokens"]["value"]
        shown_usd, price = block["usd"]["value"], cost["pricePerMillion"][role]
        parts.append(shown_usd)
        if shown_usd is None or prompt is None or completion is None:
            continue
        if prompt == completion == 0:
            expected = 0.0
        elif price:
            expected = (prompt * price[0] + completion * price[1]) / 1_000_000
        else:
            problems.append(f"{name}: metrics.json cost.{stage}.usd has no price to rest on")
            continue
        if abs(shown_usd - expected) > COST_ROUNDING:
            problems.append(
                f"{name}: metrics.json cost.{stage}.usd is {shown_usd}, the tokens give "
                f"{expected:.6f}"
            )
    total = cost["totalUsd"]["value"]
    if None not in parts and total is not None and abs(total - sum(parts)) > COST_ROUNDING * 3:
        problems.append(f"{name}: metrics.json cost.totalUsd is not the sum of the stages")


def verify_metrics(directory: Path, rows: dict[str, dict[str, Any]], problems: list[str]) -> None:
    """Validate metrics.json against the schema and recompute the scores from the rows."""
    name = directory.name
    try:
        metrics = tables.load_metrics(directory)
    except ValueError as exc:
        problems.append(f"{name}: metrics.json is not valid JSON ({exc})")
        return
    if metrics is None:
        problems.append(f"{name}: metrics.json is missing")
        return
    if found := metrics_schema.metrics_problems(metrics):
        problems += [f"{name}: metrics.json {problem}" for problem in found[:10]]
        return
    flat = list(rows.values())
    try:
        recompute_scores(metrics, flat, directory, problems)
    except (KeyError, TypeError) as exc:
        problems.append(f"{name}: metrics.json is malformed (missing key {exc})")


def recompute_scores(
    metrics: dict[str, Any], flat: list[dict[str, Any]], directory: Path, problems: list[str]
) -> None:
    name = directory.name
    profile, kind = profile_of(directory), run_kind_of(directory)
    held = stats.load_abstention(directory)
    derived = metrics_build.scores_section(
        flat,
        {},
        {},
        [],
        profile.abstention_reason,
        kind=kind,
        held=len(held),
        abstention_bucket=profile.abstention_bucket,
    )
    settings = {key: metrics["retrieval"][key]["value"] for key in ("k", "hitK")}
    expected = {
        "overall": metrics_build.score(sum(bool(r["correct"]) for r in flat), len(flat)),
        "byCategory": metrics_build.group_scores(flat, "category"),
        "bySplit": metrics_build.group_scores(flat, "split"),
        "abstention": derived["abstention"],
        "answerable": derived["answerable"],
        "taskAveraged": derived["taskAveraged"],
    }
    if metrics["retrieval"] != metrics_build.retrieval_section(
        flat, held, {"settings": settings}, kind=kind
    ):
        problems.append(f"{name}: metrics.json retrieval does not match the committed rows")
    for key, value in expected.items():
        if metrics["scores"][key] != value:
            problems.append(f"{name}: metrics.json scores.{key} does not match questions.jsonl")
    if metrics["run"]["runId"] != name or metrics["reproducibility"]["runId"] != name:
        problems.append(f"{name}: metrics.json names another run id")
    check_run_record(directory, metrics, problems)
    check_twin(directory, metrics, problems)
    check_reuse(directory, metrics, problems)
    check_partial(directory, metrics, problems)
    check_deadline(directory, metrics, problems)
    check_resources(name, metrics, problems)
    check_cost(name, metrics, problems)


def check_not_shard(directory: Path, problems: list[str]) -> bool:
    """Report a manifest of one shard. A shard holds part of the questions, so it is no result."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(manifest, dict) or "shard" not in manifest:
        return False
    problems.append(
        f"{directory.name}: manifest.json is a shard of a run: join the shards with "
        "python -m memtrunk_benchmarks.merge_shards"
    )
    return True


def verify_run(directory: Path, problems: list[str]) -> None:
    if check_not_shard(directory, problems):
        return
    try:
        rows = stats.load_questions(directory)
    except (OSError, ValueError, KeyError) as exc:
        problems.append(f"{directory.name}: questions.jsonl cannot be read ({exc})")
        return
    text = (directory / stats.QUESTIONS_NAME).read_text(encoding="utf-8")
    if len(stats.jsonl_lines(text)) != len(rows):
        problems.append(f"{directory.name}: questions.jsonl holds a repeated question id")
    for row in rows.values():
        if missing := [key for key in REQUIRED_ROW_KEYS if key not in row]:
            problems.append(f"{directory.name}: the row {row.get('id')} lacks {', '.join(missing)}")
            return
    if reason := stats.empty_recall_reason(rows.values()):
        problems.append(
            f"{directory.name}: invalid run: {reason}, so its store was empty and its score "
            "does not measure the memory"
        )
        return
    bad = [
        f"{directory.name}: the row {str(row.get('id'))[:40]} {problem}"
        for row in rows.values()
        for problem in stats.row_problems(row, profile_of(directory))
    ]
    problems += bad[:5]
    if bad:
        problems.append(f"{directory.name}: {len(bad)} problem(s) in the rows of questions.jsonl")
        return
    size = sum(path.stat().st_size for path in files_of(directory))
    if size > stats.RESULT_MAX_BYTES:
        problems.append(f"{directory.name}: {size} bytes, above the budget of 2 MB")
    verify_sums(directory, problems)
    verify_summary(directory, rows, problems)
    verify_metrics(directory, rows, problems)


def result_directories(results: Path) -> list[Path]:
    if not results.is_dir():
        return []
    return [path for path in sorted(results.iterdir()) if (path / stats.QUESTIONS_NAME).is_file()]


def markdown_files(root: Path) -> list[Path]:
    return [
        path
        for path in sorted(root.rglob("*.md"))
        if not SKIPPED_DIRECTORIES & set(path.relative_to(root).parts)
    ]


def check_markdown(markdown: Sequence[Path], results: Path, problems: list[str]) -> int:
    """Verify the marked blocks of the files. Returns the number of verified blocks."""
    checked = 0
    for path in markdown:
        blocks, marker_problems = parse_blocks(path.read_text(encoding="utf-8"), path.name)
        problems.extend(marker_problems)
        for block in blocks:
            if (verifier := VERIFIERS.get(block.kind)) is None:
                problems.append(f"{block.source}:{block.line}: unknown block kind {block.kind!r}")
                continue
            try:
                verifier(block, results, problems)
            except history_tables.MissingRun as exc:
                problems.append(f"{block.source}:{block.line}: {exc}")
            except FileNotFoundError as exc:
                problems.append(f"{block.source}:{block.line}: {tables.missing_file_message(exc)}")
            except (KeyError, TypeError, ValueError) as exc:
                problems.append(
                    f"{block.source}:{block.line}: a metrics.json is malformed ({type(exc).__name__}: {exc})"
                )
            checked += 1
    return checked


def verify(results: Path, markdown: Sequence[Path]) -> tuple[list[str], int, int]:
    """The problems, the number of result directories and the number of verified blocks."""
    problems: list[str] = []
    directories = result_directories(results)
    for directory in directories:
        verify_run(directory, problems)
    try:
        problems += history_tables.notes_problems(results, PROFILES["locomo"])
        page = results / "HISTORY.md"
        if page.is_file() and page.read_text(encoding="utf-8") != history_tables.history_page(
            results, PROFILES["locomo"]
        ):
            problems.append("HISTORY.md is out of date: run render_results.py to write it again")
    except history_tables.MissingRun as exc:
        problems.append(f"HISTORY.md: {exc}")
    return problems, len(directories), check_markdown(markdown, results, problems)


def main(argv: Sequence[str] | None = None, default_benchmark: str = "locomo") -> int:
    parser = argparse.ArgumentParser(description="Verify the committed results of a benchmark.")
    parser.add_argument("--benchmark", choices=sorted(PROFILES), default=default_benchmark)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--markdown", type=Path, nargs="+", help="Markdown files to check")
    parser.add_argument("--run", type=Path, help="check one result directory and its RESULTS.md")
    args = parser.parse_args(argv)
    folder = PROFILES[args.benchmark].folder
    args.results = args.results or folder / "results"
    try:
        if args.run is not None:
            problems: list[str] = []
            verify_run(args.run, problems)
            own = [path for path in (args.run / "RESULTS.md",) if path.is_file()]
            count, checked = 1, check_markdown(own, args.run.parent, problems)
        else:
            markdown = args.markdown or [*markdown_files(folder), BENCHMARK_DOCUMENT]
            problems, count, checked = verify(args.results, markdown)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(
            f"verify_results: a result file is malformed ({type(exc).__name__}: {shown(exc)})",
            file=sys.stderr,
        )
        return 1
    for problem in problems:
        print(f"mismatch: {problem}", file=sys.stderr)
    if problems:
        print(f"verify_results: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print(f"verify_results: ok ({count} result director(ies), {checked} marked block(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
