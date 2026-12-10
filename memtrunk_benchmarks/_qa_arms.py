"""Arms that share one corpus: the copy of a finished run and the grid of arms.

A selector-off arm and a selector-on arm must differ only in the recall stage, so the corpus is
built once. Each arm then gets its own copy of the store, because the recall stage writes
telemetry into the store that it reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import stat
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from . import _qa_embedding_cache, _qa_reuse_run, _qa_selection, _qa_store

PACKER_MODE_KEY: Final = _qa_selection.RECALL_SETTING_KEYS["memory_packer_mode"]
ALLOWED_SETTINGS: Final = frozenset(
    {
        "k",
        "selection",
        "maxChars",
        "timings",
        _qa_selection.RENDER_KEY,
        *_qa_selection.RECALL_SETTING_KEYS.values(),
    }
)
ALLOWED_READER_FIELDS: Final = frozenset({"prompt_version", "prompt_sha256", "effort"})
ALLOWED_JUDGE_FIELDS: Final = frozenset({"effort"})
ALLOWED_FIELDS: Final = {
    "settings": ALLOWED_SETTINGS,
    "reader": ALLOWED_READER_FIELDS,
    "judge": ALLOWED_JUDGE_FIELDS,
}
MODEL_FIELDS: Final = frozenset({"model", "max_tokens"})
ALLOWED_FIELDS_WITH_MODELS: Final = {
    "settings": ALLOWED_SETTINGS,
    "reader": ALLOWED_READER_FIELDS | MODEL_FIELDS,
    "judge": ALLOWED_JUDGE_FIELDS | MODEL_FIELDS,
}
MODEL_DIFFERENCE_KEY: Final = "modelDifference"
TWIN_IGNORED: Final = frozenset(
    {
        "timing",
        "throughput",
        "preflight",
        "write_path",
        "corpus_result",
        "from_run",
        _qa_embedding_cache.KEY,
        _qa_reuse_run.KEY,
        MODEL_DIFFERENCE_KEY,
    }
)
STORE_DIRECTORY: Final = "store"
DATABASE: Final = "benchmark.db"
MASTER: Final = "master"
GRID_NAME: Final = "grid.json"
CELL_STAGES: Final = "recall,read,judge,report"
SELECTORS: Final = ("off", "on")
_REQUIRED: Final = (f"{STORE_DIRECTORY}/{DATABASE}", "ingest.jsonl")
_OPTIONAL: Final = (
    f"{STORE_DIRECTORY}/{DATABASE}-wal",
    f"{STORE_DIRECTORY}/{DATABASE}-shm",
    f"{_qa_selection.GOLD_STAGE}.jsonl",
)
_PRIVATE: Final = ("resume.key", "preflight.json")
_GRID_OPTIONS_WITH_VALUE: Final = ("--grid-selector", "--grid-k", "--out", "--packer-mode")
_MISSING: Final = object()


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping) and value:
        return {
            path: leaf
            for key, part in value.items()
            for path, leaf in _leaves(part, f"{prefix}{key}.").items()
        }
    return {prefix.removesuffix("."): value}


GATE_SETTINGS: Final = frozenset({"selection", PACKER_MODE_KEY})


def _comparable(manifest: Mapping[str, Any]) -> dict[str, Any]:
    settings = {k: v for k, v in (manifest.get("settings") or {}).items() if k not in GATE_SETTINGS}
    kept = {key: value for key, value in manifest.items() if key not in TWIN_IGNORED}
    return _leaves({**kept, "settings": settings})


def twin_differences(stored: Mapping[str, Any], manifest: Mapping[str, Any]) -> list[str]:
    """The settings of *manifest* that differ from the source run, besides the gate.

    A twin must differ from its source in the recall gate only. The packer mode is a setting of
    the gate, so it may differ. The time, the throughput, the preflight, the write path and the
    result of the source are the identity of a run, not settings."""
    old, new = _comparable(stored), _comparable(manifest)
    if "recall_deadline" not in stored:
        new = {k: v for k, v in new.items() if not k.startswith("recall_deadline")}
    return sorted(
        name
        for name in old.keys() | new.keys()
        if old.get(name, _MISSING) != new.get(name, _MISSING)
    )


def twin_write_path_problem(stored: Mapping[str, Any], twin_mode: str) -> str | None:
    """A reason when the write path of the source run is not the one of the twin.

    A twin copies a corpus. The corpus is the same only when the source made no summarizer call
    and its write path mode equals the mode of the twin. A source with calls, or a source that
    does not state its write path, cannot be a twin source."""
    source = stored.get("write_path")
    count = source.get("summarizerCalls") if isinstance(source, Mapping) else None
    if not isinstance(source, Mapping) or type(count) is not int or count != 0:
        return (
            "the source run did not record that its write path made no summarizer call "
            f"(summarizerCalls is {count!r})"
        )
    if source.get("mode") != twin_mode:
        return (
            f"the write path mode of the source run is {source.get('mode')!r}, "
            f"the mode of the new run is {twin_mode!r}"
        )
    return None


def check_paths(source: Path, target: Path) -> None:
    """Refuse a target inside the source and a source inside the target, after links are resolved."""
    resolved_source, resolved_target = source.resolve(), target.resolve()
    if (
        resolved_source == resolved_target
        or resolved_source in resolved_target.parents
        or resolved_target in resolved_source.parents
    ):
        raise _qa_store.StoreError(
            f"--from-run {source}: the source and the target {target} must not contain each other"
        )


def check_target(target: Path) -> None:
    if target.exists() and not (target.is_dir() and not any(target.iterdir())):
        raise _qa_store.StoreError(f"{target}: the target of --from-run must be new and empty")


def _copy(source: Path, destination: Path) -> str:
    """Copy *source* and return its SHA-256, in one pass.

    The copy is created with the permission bits of the source. The umask can only narrow them.
    A key or a store of mode 0600 never exists with a wider mode, not even for a moment.
    """
    digest = hashlib.sha256()
    mode = stat.S_IMODE(source.stat().st_mode)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with source.open("rb") as reader, os.fdopen(descriptor, "wb") as writer:
        while chunk := reader.read(1 << 20):
            digest.update(chunk)
            writer.write(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    return digest.hexdigest()


def _copy_corpus(source: Path, temporary: Path) -> dict[str, str]:
    """Copy the store and the rows of the corpus. Return the SHA-256 of each file."""
    (temporary / STORE_DIRECTORY).mkdir()
    return {
        name: _copy(source / name, temporary / name)
        for name in (*_REQUIRED, *_OPTIONAL)
        if (source / name).is_file()
    }


def derive(
    source: Path,
    target: Path,
    *,
    case_ids: Collection[str],
    manifest_for: Callable[[_qa_store.RunDir, Mapping[str, Any]], dict[str, Any]],
) -> None:
    """Make the run directory *target* from the finished run *source*. The source stays as it is.

    The run lock proves that no runner has the store open, and DONE proves that the run ended.
    A store that no connection holds is a set of plain files. A write-ahead log file then holds
    committed frames that no checkpoint has moved into the database file yet. After a kill it can
    also hold frames of an unfinished transaction, and SQLite ignores those. SQLite applies the
    committed frames when it opens the copy. So the copy takes the database file and its log and
    index files together, and it never opens the source with SQLite.
    The copy is built in a temporary directory beside *target* and renamed in one step.
    """
    check_paths(source, target)
    if not (source / _qa_store.LOCK_NAME).is_file():
        raise _qa_store.StoreError(f"--from-run {source}: this is not a run directory")
    check_target(target)
    with _qa_store.RunDir(source) as run:
        if not run.path("DONE").is_file():
            raise _qa_store.StoreError(f"--from-run {source}: the run has no DONE file")
        if (stored := run.read_json("manifest.json")) is None:
            raise _qa_store.StoreError(f"--from-run {source}: the run has no manifest.json")
        for name in _REQUIRED:
            if not (source / name).is_file():
                raise _qa_store.StoreError(f"--from-run: the source run has no {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.parent / f".{target.name}.from-run-{secrets.token_hex(4)}"
        temporary.mkdir()
        try:
            for name in _PRIVATE:
                if (source / name).is_file():
                    _copy(source / name, temporary / name)
            copy = _qa_store.RunDir(temporary)
            manifest = manifest_for(copy, stored)
            if (ingested := set(run.rows("ingest"))) != set(case_ids):
                raise _qa_store.StoreError(
                    f"--from-run {source}: the ingest holds {len(ingested)} cases and the plan "
                    f"holds {len(case_ids)}"
                )
            hashes = _copy_corpus(source, temporary)
            origin = {
                "runId": source.name,
                "manifestSha256": hashlib.sha256(
                    (source / "manifest.json").read_bytes()
                ).hexdigest(),
            }
            copy.write_json("manifest.json", {**manifest, "from_run": {"files": hashes, **origin}})
            try:
                os.rename(temporary, target)
            except OSError as exc:
                raise _qa_store.StoreError(
                    f"{target}: the target of --from-run must be new and empty ({exc.strerror})"
                ) from None
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise


@dataclass(frozen=True, slots=True)
class Cell:
    selection: str
    k: int | None

    @property
    def k_text(self) -> str:
        return _qa_selection.K_NONE if self.k is None else str(self.k)

    @property
    def name(self) -> str:
        return f"{self.selection}-k{self.k_text}"


def selectors_option(text: str) -> tuple[str, ...]:
    names = tuple(text.split(","))
    if not set(names) <= set(SELECTORS) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError("a comma list of off and on, each at most once")
    return names


def grid_k_option(text: str) -> tuple[int | None, ...]:
    values = tuple(_qa_selection.k_option(part) for part in text.split(","))
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("each k at most once")
    return values


def cells(selectors: Sequence[str], ks: Sequence[int | None]) -> list[Cell]:
    """The cells in the order of the run: each count with each selector, then no count."""
    counted = [Cell(selection, k) for k in ks if k is not None for selection in selectors]
    return [*counted, *([Cell("on", None)] if None in ks and "on" in selectors else [])]


def base_argv(argv: Sequence[str]) -> list[str]:
    """The arguments of a grid command without the grid options and the output directory."""
    kept: list[str] = []
    skip = False
    for token in argv:
        if skip:
            skip = False
        elif (name := token.partition("=")[0]) == "--grid":
            continue
        elif name in _GRID_OPTIONS_WITH_VALUE:
            skip = "=" not in token
        else:
            kept.append(token)
    return kept


def given(argv: Sequence[str], *names: str) -> list[str]:
    """The options among *names* that the command line sets."""
    return [name for name in names if any(token.partition("=")[0] == name for token in argv)]


async def run_grid(
    argv: Sequence[str],
    root: Path,
    grid: Sequence[Cell],
    run: Callable[[list[str]], Awaitable[int]],
    say: Callable[[str], None],
    *,
    packer_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Build the master corpus, then run each cell. A cell that fails does not stop the others.

    *packer_mode* goes to the cells with the gate on. The master and the cells with the gate off
    get none."""
    base, master = base_argv(argv), root / MASTER
    root.mkdir(parents=True, exist_ok=True)
    states: list[dict[str, Any]] = [
        {"cell": cell.name, "selection": cell.selection, "k": cell.k} | _known_state(root, cell)
        for cell in grid
    ]
    resume = ["--resume"] if (master / "manifest.json").exists() else []
    say(f"grid: building the corpus in {master}")
    if await run([*base, "--out", str(master), "--stages", "ingest", *resume]):
        say("grid: the corpus did not finish: no cell can start")
        _write_report(root, master, states)
        return states
    (master / "DONE").write_text("done\n", encoding="utf-8")
    for cell, state in zip(grid, states, strict=True):
        directory = root / cell.name
        state["path"] = str(directory)
        say(f"grid: cell {cell.name}")
        state["state"] = await _run_cell(base, master, directory, cell, run, say, packer_mode)
        _write_report(root, master, states)
    return states


def _known_state(root: Path, cell: Cell) -> dict[str, str]:
    """A cell with a DONE file stays done, whatever happens to the corpus on a rerun."""
    if (root / cell.name / "DONE").exists():
        return {"state": "done", "path": str(root / cell.name)}
    return {"state": "not started"}


async def _run_cell(
    base: Sequence[str],
    master: Path,
    directory: Path,
    cell: Cell,
    run: Callable[[list[str]], Awaitable[int]],
    say: Callable[[str], None],
    packer_mode: str | None,
) -> str:
    options = [
        "--k",
        cell.k_text,
        "--selection",
        cell.selection,
        *(["--packer-mode", packer_mode] if cell.selection == "on" and packer_mode else []),
        "--out",
        str(directory),
    ]
    if (directory / "DONE").exists():
        return "done"
    try:
        if not (directory / "manifest.json").exists() and await run(
            [*base, "--from-run", str(master), *options]
        ):
            return "failed: the copy of the corpus"
        failed = await run([*base, *options, "--stages", CELL_STAGES, "--resume"])
    except Exception as exc:
        say(f"grid: cell {cell.name} stopped with an unexpected error: {exc!r}")
        return f"failed: {type(exc).__name__}"
    return "failed: see the messages above" if failed else "done"


def _write_report(root: Path, master: Path, states: list[dict[str, Any]]) -> None:
    report = {"master": str(master), "cells": states}
    (root / GRID_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def format_states(states: Sequence[Mapping[str, Any]]) -> str:
    width = max([4, *(len(state["cell"]) for state in states)])
    return "\n".join(
        [
            f"{'cell':<{width}}  {'state':<30}  path",
            *(
                f"{state['cell']:<{width}}  {state['state']:<30}  {state.get('path', '-')}"
                for state in states
            ),
        ]
    )


def _range(low_high: Sequence[float]) -> str:
    return f"{low_high[0]:,} to {low_high[1]:,}"


def format_estimate(rows: Sequence[Mapping[str, Any]]) -> str:
    """The estimate table of a grid: the corpus first, then one row for each cell."""
    width = max(len(row["cell"]) for row in rows) + 2
    costs = [row["cost"] for row in rows]
    total_cost = (
        "-"
        if None in costs
        else f"{sum(c[0] for c in costs):.2f} to {sum(c[1] for c in costs):.2f}"
    )
    lines = [
        "grid estimate (the token counts rest on the ratio under assumptions)",
        f"{'cell':<{width}}{'k':>6}{'llm calls':>12}  {'input tokens':<28}{'output tokens':<26}cost",
        *(
            f"{row['cell']:<{width}}{row['k_assumed'] or '-':>6}{row['llm_calls']:>12,}  "
            f"{_range(row['input_tokens']):<28}{_range(row['output_tokens']):<26}"
            + ("-" if row["cost"] is None else f"{row['cost'][0]:.2f} to {row['cost'][1]:.2f}")
            for row in rows
        ),
        f"{'total':<{width}}{'':>6}{sum(row['llm_calls'] for row in rows):>12,}  "
        f"{_range([sum(r['input_tokens'][0] for r in rows), sum(r['input_tokens'][1] for r in rows)]):<28}"
        f"{_range([sum(r['output_tokens'][0] for r in rows), sum(r['output_tokens'][1] for r in rows)]):<26}"
        f"{total_cost}",
        f"Each cell assumes exactly k memories for each question ({_qa_selection.estimate_k(None)} "
        f"when k is {_qa_selection.K_NONE}).",
        "The numbers are an upper bound for the on cells and may undercount the off cells.",
        "The master row holds the ingest. The cells share it.",
    ]
    return "\n".join(lines)
