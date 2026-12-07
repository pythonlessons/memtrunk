"""Shared helpers for the tests of the LoCoMo benchmark folder (``benchmarks/locomo/``).

The folder sits in the repository root beside ``memory/``. A ``memory/`` that is lifted out on its
own has no such folder, so the tests that use these helpers skip.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import stat
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import memtrunk_benchmarks
import pytest

REPOSITORY = Path(memtrunk_benchmarks.__file__).resolve().parent.parent
DOCS = REPOSITORY / "docs"
BENCHMARK_DOC = DOCS / "benchmarks.md"
LOCOMO = REPOSITORY / "benchmarks" / "locomo"
SCRIPTS = LOCOMO / "scripts"
SHARED = REPOSITORY / "benchmarks" / "_shared"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def require_folder() -> None:
    if not SCRIPTS.is_dir():
        pytest.skip(
            "the benchmarks folder ships beside memory/, not in it", allow_module_level=True
        )


def load_script(name: str) -> ModuleType:
    """Import a shared script of ``benchmarks/_shared`` by its module name."""
    if str(SHARED) not in sys.path:
        sys.path.insert(0, str(SHARED))
    return importlib.import_module(name)


def load_pairs() -> dict[str, Any]:
    """The pairs fixture. Each run is stored as chunks of 8 flags and is joined here."""
    pairs = json.loads((FIXTURES / "locomo_pairs.json").read_text(encoding="utf-8"))
    pairs["runs"] = {name: "".join(chunks) for name, chunks in pairs["runs"].items()}
    return pairs


def pair_rows(name: str) -> list[dict[str, Any]]:
    """The rows of one recorded cell of the pairs fixture, in the form of ``questions.jsonl``."""
    pairs = load_pairs()
    split_of = load_script("bench_profile").LOCOMO.split_of
    return [
        {"id": question, "category": category, "split": split_of(question), "correct": flag == "1"}
        for question, category, flag in zip(
            pairs["ids"], pairs["categories"], pairs["runs"][name], strict=True
        )
    ]


def write_questions(directory: Path, rows: list[dict[str, Any]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "questions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return directory


TURNS = (
    "I adopted a grey rescue greyhound named Pepper after the shelter closed in March.",
    "That sounds wonderful, how does Pepper get along with the other animals at home?",
    "Pepper chases the cat around the garden every evening before dinner, it is hilarious.",
    "We should plan a weekend trip to the lake district with Pepper before the autumn rain.",
)
SHORT_TURN = "Pepper loves the garden now."
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def mini_dataset(path: Path) -> Path:
    """A small file in the LoCoMo format: one dev and one held-out conversation."""
    samples = []
    for sample_id in ("conv-26", "conv-30"):
        turns = [
            {"speaker": "Maya" if i % 2 == 0 else "Noor", "dia_id": f"D1:{i + 1}", "text": text}
            for i, text in enumerate((*TURNS, SHORT_TURN))
        ]
        samples.append(
            {
                "sample_id": sample_id,
                "conversation": {
                    "speaker_a": "Maya",
                    "speaker_b": "Noor",
                    "session_1": turns,
                    "session_1_date_time": "1:56 pm on 8 May, 2023",
                },
                "qa": [
                    {
                        "question": f"Question number {category} about the rescue greyhound Pepper?",
                        "answer": f"A gold answer number {category} for the greyhound question.",
                        "evidence": ["D1:1"],
                        "category": category,
                    }
                    for category in (1, 2, 3, 4)
                ]
                + [
                    {
                        "question": "An unsupported question for the adversarial category?",
                        "evidence": [],
                        "category": 5,
                    }
                ],
            }
        )
    path.write_text(json.dumps(samples), encoding="utf-8")
    return path


def synthetic_run(
    directory: Path, dataset: Path, *, log: str = "== stage ingest\n== done\n"
) -> Path:
    """A finished run directory with the files that the export reads. The rows hold text on purpose."""
    plan = [
        (f"locomo-{sample['sample_id']}#{number}", CATEGORY_NAMES[qa["category"]])
        for sample in json.loads(dataset.read_text(encoding="utf-8"))
        for number, qa in enumerate(sample["qa"])
        if qa["category"] in CATEGORY_NAMES
    ]
    directory.mkdir(parents=True, exist_ok=True)
    judge, read, recall = [], [], []
    for index, (identifier, _) in enumerate(plan):
        judge.append(
            {
                "id": identifier,
                "correct": index % 3 != 0,
                "verdict": "CORRECT, the answer says Pepper",
                "prompt_tokens": 300,
                "completion_tokens": 5,
            }
        )
        read.append(
            {
                "id": identifier,
                "answer": "Pepper is a grey greyhound",
                "prompt_tokens": 900,
                "completion_tokens": 20,
            }
        )
        recall.append(
            {
                "id": identifier,
                "memories": [{"content": TURNS[0]}],
                "deliveredIds": [index, index + 5],
                "deliveredCount": 2,
                "poolSize": 9,
                "keptCount": 7,
                "formattedChars": 800,
                "readerChars": 700,
                "scorerMs": 1.5,
                "goldTotal": 1,
                "goldKept": 1,
            }
        )
    for name, rows in (("judge", judge), ("read", read), ("recall", recall)):
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    by_category: dict[str, list[int]] = {}
    for (_, category), row in zip(plan, judge, strict=True):
        entry = by_category.setdefault(category, [0, 0])
        entry[0] += 1
        entry[1] += row["correct"]
    total = len(plan)
    summary = {
        "benchmark": "locomo",
        "smoke": False,
        "complete": True,
        "overall": {"questions": total, "correct": sum(e[1] for e in by_category.values())},
        "by_category": {c: {"questions": n, "correct": k} for c, (n, k) in by_category.items()},
        "usage": {
            role: {"calls": total, "prompt_tokens": 1_000_000, "completion_tokens": 100_000}
            for role in ("reader", "judge")
        },
    }
    manifest = {
        "write_path": {"mode": "llm", "summarizerCalls": 0},
        "reader": {"model": "reader-model"},
        "judge": {"model": "judge-model"},
        "dataset": {
            "name": "locomo10.json",
            "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        },
        "timing": {
            "started_at": "2026-11-23T10:00:00+00:00",
            "finished_at": "2026-11-23T11:00:00+00:00",
        },
    }
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "run_qa.log").write_text(log, encoding="utf-8")
    (directory / "DONE").write_text("", encoding="utf-8")
    return directory


def write_result_dir(
    directory: Path, rows: list[dict[str, Any]], *, preset: str = "d2v3-llm"
) -> Path:
    """A result directory that holds what ``verify_results.py`` checks, with a valid metrics.json."""
    stats = load_script("bench_stats")
    tables = load_script("tables")
    build = load_script("metrics_build")
    write_questions(directory, rows)
    counts = stats.accuracy_rows(rows)
    summary = {
        "overall": {"questions": counts["overall"][0], "correct": counts["overall"][1]},
        "by_category": {
            c: {"questions": n, "correct": k} for c, (n, k) in counts.items() if c != "overall"
        },
    }
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    metrics = build.build_metrics(
        directory, rows, run_id=directory.name, benchmark="locomo",
        mode=tables.mode_of_preset(preset), preset=preset, env={}, prices={},
        abstention_reason="LoCoMo category 5 is excluded by default",
    )  # fmt: skip
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    record = {
        "run_id": directory.name, "preset": preset, "mode": tables.mode_of_preset(preset),
        "smoke": False, "historical": False,
    }  # fmt: skip
    (directory / "run.json").write_text(json.dumps(record), encoding="utf-8")
    lines = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in sorted(directory.iterdir())
        if path.name != "SHA256SUMS"
    ]
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def isolated_bin(directory: Path, python_script: str) -> str:
    """A PATH that holds a stub ``python3`` and the few tools of ``run.sh``, and nothing else.

    A runner can have a real ``python3.12`` in ``/usr/bin``. The stub must be the only interpreter."""
    bin_dir = directory / "bin"
    bin_dir.mkdir()
    for tool in ("bash", "dirname", "cat"):
        (bin_dir / tool).symlink_to(shutil.which(tool) or f"/bin/{tool}")
    stub = bin_dir / "python3"
    stub.write_text("#!/bin/sh\n" + python_script, encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return str(bin_dir)


TOO_OLD = "exit 1\n"
VERSION_OK_NO_PACKAGES = 'case "$*" in *version_info*) exit 0 ;; *) exit 1 ;; esac\n'
REACHED = 'case "$*" in *version_info*) exit 0 ;; *import*) exit 1 ;; *) echo reached ;; esac\n'


STAGE_NAMES = (
    "total", "gather_wall", "lexical", "query_embed", "dense_parent", "dense_chunk", "concept",
    "fusion", "fetch_memories", "rerank", "reselect_embeddings", "finalize", "session_vote",
    "temporal_boost", "gate_score", "render",
)  # fmt: skip


def instrument_run(
    directory: Path, *, mode: str = "llm", load1: float = 0.5, cores: int = 4
) -> Path:
    """Add the timing files of the runner to a synthetic run. The host values are arguments.

    Nothing here reads the host: the tests stub the CPU count and the load average."""

    def rewrite(name: str, change: Any) -> list[dict[str, Any]]:
        rows = [json.loads(line) for line in (directory / name).read_text("utf-8").splitlines()]
        for index, row in enumerate(rows):
            change(index, row)
        (directory / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return rows

    def recall(index: int, row: dict[str, Any]) -> None:
        row["recallMs"] = 10.0 + index
        row["timings"] = {name: 0.1 * index for name in STAGE_NAMES} | {
            "total": 5.0 + index, "gate_score": 1.0, "render": 0.5,
        }  # fmt: skip
        row["poolSize"], row["keptCount"] = 100 + index, 80 + index

    def timed(index: int, row: dict[str, Any]) -> None:
        row["ms"] = 100.0 + 10 * index
        row["attempts"] = 2 if index == 0 else 1
        row["wait_ms"] = 0.0

    rewrite("recall.jsonl", recall)
    rewrite("read.jsonl", timed)
    rewrite("judge.jsonl", timed)
    figures = {"count": 5, "mean": 2.0, "p50": 1.5, "p90": 3.0, "p95": 3.5, "p99": 3.9, "max": 4.0}
    ingest = [
        {
            "id": f"locomo-{conversation}", "turns": 5, "sessions": 1,
            "timings": {"capture": figures, "remember": figures, "consolidate": figures | {"count": 1}},
            "dbBytes": 1000 * (index + 1), "rowsByTier": {"episodic": 5 if mode == "raw" else 11, "semantic": 0 if mode == "raw" else 2},
            "rowsByRole": {"user": 5}, "digestRows": 0 if mode == "raw" else 1, "factRows": 0 if mode == "raw" else 2,
            "procedureRows": 0, "embedding": {"provider": "local", "dim": 384, "modelHash": "0123456789abcdef"},
            "embedRowsPerSec": 50.0, "ingestWallS": 2.0, "consolidateWallS": 1.0,
        }
        for index, conversation in enumerate(("conv-26", "conv-30"))
    ]  # fmt: skip
    (directory / "ingest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in ingest), encoding="utf-8"
    )
    if mode == "llm":
        calls = [
            {"id": f"c{i}", "case": "x", "role": role, "ms": 1000.0 * (i + 1), "prompt_tokens": 1000, "completion_tokens": 200, "attempts": attempts, "truncated": attempts > 1, "ok": True}
            for i, (role, attempts) in enumerate((("consolidation", 1), ("consolidation", 2), ("adjudicator", 1)))
        ]  # fmt: skip
        (directory / "summarizer_calls.jsonl").write_text(
            "".join(json.dumps(c) + "\n" for c in calls), encoding="utf-8"
        )
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    manifest["write_path"] = {"mode": mode, "summarizerCalls": 3 if mode == "llm" else 0}
    manifest["settings"] = {"seed": 0, "limit": None}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    load = {"value": [load1, 1.0, 1.0], "nullReason": None}
    run = {"startUtc": "2026-11-23T10:00:00.000Z", "endUtc": "2026-11-23T10:01:00.000Z", "wallSeconds": 60.0,
           "loadAverageStart": load, "loadAverageEnd": load, "concurrentRunners": {"value": 0, "nullReason": None},
           "peakRssBytes": {"value": 200 * 1024 * 1024, "nullReason": None}, "completed": True}  # fmt: skip
    stages = {
        "schema": 1,
        "environment": {"cpuCount": {"value": cores, "nullReason": None}, "cpuModel": {"value": "Test CPU", "nullReason": None},
                        "os": "TestOS 1.0", "python": "3.12.0", "packages": {"memtrunk": "0.0.0"}},  # fmt: skip
        "stages": {name: {"wallSeconds": 60.0, "runs": [run]} for name in ("ingest", "recall", "read", "judge")},
    }  # fmt: skip
    (directory / "stages.json").write_text(json.dumps(stages), encoding="utf-8")
    return directory
