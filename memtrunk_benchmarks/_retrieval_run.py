"""Run a retrieval benchmark into a run directory that holds ids, flags and numbers only.

The plain bench prints one report. A run with ``--out RUN_DIR`` also writes these files:

* ``manifest.json``: the settings, the hashes of the dataset, the embedding model file and the gate
  weights, and the versions.
* ``ingest.jsonl``: one row for each case, with the store facts and the ingest timers.
* ``recall.jsonl``: one row for each question, with the recall timers and the delivery counts.
* ``retrieval.jsonl``: one row for each question, with the ranked references and the hit flags.
* ``summarizer_calls.jsonl``: one row for each LLM call of the write path. A raw run has none.
* ``stages.json``, ``summary.json`` and ``DONE``.

A row holds no text of the dataset. A rerun with ``--resume`` skips the cases that have rows.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import importlib.metadata
import os
import secrets
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from memtrunk_memory.hooks_cli import (
    MemorySettings,
    collect_summarizer_calls,
    local_engine_recall_changes,
    local_memory,
    local_transport,
)

from . import _common, _qa_consolidate, _qa_guard, _qa_selection, _qa_stages, _qa_store
from ._common import Benchmark, Case, Measured

SCHEMA: Final = 1
PACKAGES: Final = ("memtrunk", "memtrunk-memory", "memtrunk-embedder")
_VOLATILE: Final = frozenset({"timing", "write_path"})
_RECALL_KEYS: Final = {
    "memory_injection_max_chars": "injectionMaxChars",
    "memory_max_per_session": "maxPerSession",
    "memory_fusion_rrf_k": "fusionRrfK",
}


class RunRefused(Exception):
    """The run cannot start or resume. The message is safe to print."""


def say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _dataset_entry(path: Path | None, cases: Sequence[Case]) -> dict[str, Any]:
    if path is None:
        listing = "\n".join(f"{c.user_id}:{len(c.sessions)}:{len(c.questions)}" for c in cases)
        return {"name": "smoke", "sha256": hashlib.sha256(listing.encode()).hexdigest()}
    with open(path, "rb") as handle:
        return {"name": path.name, "sha256": hashlib.file_digest(handle, "sha256").hexdigest()}


def build_manifest(
    benchmark: Benchmark, args: argparse.Namespace, cases: Sequence[Case]
) -> dict[str, Any]:
    embedding = "none" if args.smoke else os.environ.get("MEMORY_EMBEDDING_PROVIDER", "remote")
    reranker = "none" if args.smoke else os.environ.get("MEMORY_RERANKER_PROVIDER", "none")
    changes = local_engine_recall_changes()
    keep_floor = MemorySettings().memory_selection_keep_floor if args.selection == "on" else 0
    return {
        "schema": SCHEMA,
        "kind": "retrieval",
        "benchmark": benchmark.name,
        "dataset": _dataset_entry(None if args.smoke else args.dataset, cases),
        "questions": sum(len(case.questions) for case in cases),
        "settings": {
            "smoke": args.smoke,
            "k": _common.RECALL_K,
            "hitK": _common.HIT_K,
            "seed": None,
            "limit": None,
            "unit": "session",
            **(
                {"selection": {"mode": "on", "artifactSha256": args.artifact_sha256}}
                if args.selection == "on"
                else {"selection": {"mode": args.selection or "environment"}}
            ),
            **{key: changes[name] for name, key in _RECALL_KEYS.items() if name in changes},
            **({"selectionKeepFloor": keep_floor} if keep_floor else {}),
            **({"packerMode": args.packer_mode} if args.selection == "on" else {}),
        },
        "memory": {
            "embedding_provider": embedding,
            "reranker_provider": reranker,
            "consolidation": "on" if args.consolidate else "off",
            "corpus": "consolidated" if args.consolidate else "raw turns only",
            **({"embedding_model": model} if (model := _common.pinned_encoder(embedding)) else {}),
        },
        "recall_deadline": _common.recall_deadline_record(),
        "versions": {
            "python": ".".join(map(str, sys.version_info[:3])),
            **{name: _version(name) for name in PACKAGES},
        },
        "write_path": {
            "mode": "llm" if args.consolidate else "raw",
            "summarizerCalls": 0,
            "summarizerEnv": args.summarizer_env,
        },
        "timing": {"started_at": _now(), "finished_at": None},
    }


def _start(run: _qa_store.RunDir, manifest: dict[str, Any], *, resume: bool) -> dict[str, Any]:
    stored = run.read_json("manifest.json")
    if stored is None and not run.has_rows():
        run.write_json("manifest.json", manifest)
        return manifest
    if not resume:
        raise RunRefused("the run directory holds a run: pass --resume or choose a new --out")
    if stored is None:
        raise RunRefused("--resume: the run directory has rows but no manifest.json")
    for key in sorted(manifest.keys() - _VOLATILE):
        if stored.get(key) != manifest[key]:
            raise RunRefused(f"--resume: the setting {key!r} differs from the stored run")
    return stored


def retrieval_row(item_id: str, measured: Measured) -> dict[str, Any]:
    """The scoring row of one question. An abstention question gets the support proxy only."""
    hits = set(measured.ranked[: _common.HIT_K])
    row: dict[str, Any] = {
        "id": item_id,
        "bucket": measured.bucket,
        "abstain": measured.abstain,
        "ranked": list(measured.ranked),
        "recalledTokens": measured.recalled_tokens,
        "haystackTokens": measured.haystack_tokens,
    }
    if measured.abstain:
        return row | {"unsupported": _common.abstention_held(measured)}
    return row | {
        "goldTotal": len(measured.gold),
        "hit5": bool(measured.gold & hits),
        "all5": measured.gold <= hits,
        "rr": round(_common.reciprocal_rank(measured.ranked, measured.gold), 6),
        "ndcg10": round(_common.ndcg(measured.ranked, measured.gold, _common.RECALL_K), 6),
    }


def recall_row(
    item_id: str, content: Mapping[str, Any], measures: Mapping[str, Any]
) -> dict[str, Any]:
    selection = content.get("selection")
    return {
        "id": item_id,
        **measures,
        "poolSize": selection["pool"] if selection else None,
        "keptCount": selection["kept"] if selection else None,
        "deliveredCount": len(content["items"]),
        "scorerMs": selection["scoreMs"] if selection else None,
        "selectionReason": selection["reason"] if selection else None,
        "selectionApplied": selection["applied"] if selection else None,
        "formattedChars": len(content["formatted"]),
    }


async def _run_case(
    run: _qa_store.RunDir, clock: _qa_stages.Recorder, case: Case, args: argparse.Namespace
) -> None:
    store_user = f"{case.user_id}~{secrets.token_hex(4)}"
    stored = dataclasses.replace(case, user_id=store_user)
    client = _common.McpClient(local_transport(store_user))
    timer = _common.IngestTimer()
    with clock.stage("ingest"), collect_summarizer_calls() as calls:
        started = time.perf_counter()
        ref_by_id = await _common.ingest(client, stored, consolidate=args.consolidate, timer=timer)
        wall_s = time.perf_counter() - started
    for number, call in enumerate(calls):
        run.append(
            "summarizer_calls",
            {"id": f"{store_user}:{number}", "case": case.user_id} | call.as_row(),
        )
    facts = await _common.store_facts(store_user)
    turns = sum(len(s.turns) for s in case.sessions)
    if reason := _qa_guard.empty_ingest_reason(
        case.user_id, turns, facts | {"fileRows": _common.file_rows(store_user)}
    ):
        raise _qa_guard.EmptyStore(reason)
    recalls: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    def observe(
        number: int, measured: Measured, content: Mapping[str, Any], measures: Mapping[str, Any]
    ) -> None:
        item_id = f"{case.user_id}#{number}"
        recalls.append(recall_row(item_id, content, measures))
        rows.append(retrieval_row(item_id, measured))

    with clock.stage("recall"):
        await _common.evaluate(client, stored, ref_by_id, on_recall=observe)
    for recalled, scored in zip(recalls, rows, strict=True):
        run.append("recall", recalled)
        run.append("retrieval", scored)
    run.append(
        "ingest",
        {
            "id": case.user_id,
            "store_user": store_user,
            "sessions": len(case.sessions),
            "turns": sum(len(s.turns) for s in case.sessions),
            "summarizer_calls": len(calls),
            **facts,
            **_common.ingest_timings(timer, wall_s, facts["embedding"]["provider"]),
            **({"corpus": cut} if (cut := _common.truncation_record(case.sessions)) else {}),
        },
    )


def summary_of(rows: Mapping[str, Mapping[str, Any]], *, smoke: bool) -> dict[str, Any]:
    """The summary of a finished run, recomputed from the scoring rows."""
    scored = [r for r in rows.values() if not r["abstain"]]
    held = [r for r in rows.values() if r["abstain"]]
    by_bucket: dict[str, list[Mapping[str, Any]]] = {}
    for row in scored:
        by_bucket.setdefault(row["bucket"], []).append(row)

    def share(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        correct = sum(bool(r["hit5"]) for r in group)
        return {
            "questions": len(group),
            "correct": correct,
            "accuracy": round(correct / len(group), 6) if group else None,
        }

    return {
        "complete": True,
        "smoke": smoke,
        "kind": "retrieval",
        "overall": share(scored),
        "by_category": {name: share(group) for name, group in sorted(by_bucket.items())},
        "abstention": {
            "questions": len(held),
            "unsupported": sum(bool(r["unsupported"]) for r in held),
        },
        "errors": {"read": 0, "judge": 0},
    }


async def run_into(
    benchmark: Benchmark,
    cases: Sequence[Case],
    args: argparse.Namespace,
    run: _qa_store.RunDir,
    manifest: dict[str, Any],
) -> None:
    done = run.rows("ingest")
    todo = [case for case in cases if case.user_id not in done]
    partial = {case.user_id for case in todo}
    dropped = run.discard("recall", lambda row: str(row["id"]).split("#")[0] in partial)
    dropped += run.discard("retrieval", lambda row: str(row["id"]).split("#")[0] in partial)
    dropped += run.discard("summarizer_calls", lambda row: row.get("case") in partial)
    if dropped:
        say(f"retrieval: dropped {dropped} rows of cases that did not finish")
    say(f"retrieval: {len(todo)} of {len(cases)} cases to do")
    clock = _qa_stages.Recorder(run, enabled=True)
    with tempfile.TemporaryDirectory(prefix="memtrunk-bench-") as state:
        _common.isolated_environment(Path(state), offline=args.smoke)
        _common.use_local_engine_recall_defaults()
        async with local_memory():
            _common.check_engine()
            _common.apply_selection(args.selection, args.packer_mode)
            for number, case in enumerate(todo, 1):
                await _run_case(run, clock, case, args)
                if number % 10 == 0 or number == len(todo):
                    say(f"retrieval: {number} of {len(todo)} cases done")
    if reason := _qa_guard.empty_recall_reason(run.rows("recall").values()):
        raise _qa_guard.EmptyStore(reason)
    manifest["write_path"] = {
        **manifest["write_path"],
        "summarizerCalls": len(run.rows("summarizer_calls")),
    }
    manifest["timing"]["finished_at"] = _now()
    run.write_json("manifest.json", manifest)
    run.write_json("summary.json", summary_of(run.rows("retrieval"), smoke=args.smoke))
    run.path("DONE").write_text("done\n", encoding="utf-8")


def build_parser(benchmark: Benchmark, *, with_out: bool = True) -> argparse.ArgumentParser:
    parser = _common.build_parser(benchmark)
    parser.add_argument(
        "--allow-summarizer-env",
        action="store_true",
        help="start a raw run although a MEMORY_SUMMARIZER_* variable is set. "
        "The run is raw only when summarizer_calls.jsonl stays empty",
    )
    if with_out:
        parser.add_argument("--out", type=Path, help="write the evidence files into this directory")
        parser.add_argument(
            "--resume", action="store_true", help="continue the run of --out (skips finished cases)"
        )
    return parser


def main(benchmark: Benchmark, argv: Sequence[str] | None = None, *, with_out: bool = True) -> int:
    """Run the bench. A run with ``--out`` writes the evidence files, a run without it prints.

    Both modes refuse a raw run when a MEMORY_SUMMARIZER_* variable is set and a gate that cannot
    run, before the first memory is stored."""
    args = build_parser(benchmark, with_out=with_out).parse_args(argv)
    out = getattr(args, "out", None)
    args.artifact_sha256 = None
    try:
        if problem := _qa_selection.packer_mode_problem(args.selection, args.packer_mode):
            raise RunRefused(problem)
        args.summarizer_env = (
            None
            if args.consolidate
            else _qa_consolidate.check_summarizer_env(os.environ, allow=args.allow_summarizer_env)
        )
        asyncio.run(_qa_selection.preflight(args, ("recall",)))
        if out is None:
            return _common.run(benchmark, args)
        cases = benchmark.smoke() if args.smoke else benchmark.load(args.dataset)
        with _qa_store.RunDir(out) as run:
            run.path("DONE").unlink(missing_ok=True)
            manifest = _start(run, build_manifest(benchmark, args, cases), resume=args.resume)
            asyncio.run(run_into(benchmark, cases, args, run, manifest))
    except _qa_store.StoreError as failure:
        say(f"error: {failure}")
        return 1
    except (
        RunRefused,
        _qa_selection.SelectionRefused,
        _qa_consolidate.ConsolidationError,
    ) as refusal:
        say(f"refused: {refusal}")
        return 2
    return 0
