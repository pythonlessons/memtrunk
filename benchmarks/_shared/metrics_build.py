"""Build ``metrics.json`` from the files of a run directory.

The builder reads files only. It never probes the host, so the same files give the same bundle on
every machine. A value that a run did not record is null with a reason: the builder never fills
one in.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import bench_stats
import run_addendum
import stats_util as su
from metrics_schema import RECALL_STAGES, ROLES, SCHEMA_VERSION

BOOTSTRAP_SEED = 7
MIB = 1024 * 1024
NOT_RECORDED = "not recorded: the run predates this measurement"
NO_UNDIGESTED_COUNT = (
    "the run holds no consolidation check: a raw run writes no digest, and an older run did not "
    "record the count"
)
NO_QA_CALL = "a retrieval run makes no reader and no judge call"
RETRIEVAL_BASIS = (
    "Retrieval of the session that holds the answer, on the questions that name gold evidence. "
    "A hit means a gold session is among the first 5 recalled sessions. ndcg@10 and mrr use "
    "the first 10 recalled sessions."
)
NOT_RUN = "the stage did not run in this run: the runner records 0 for a stage that did not run"
LATENCY_BASIS = (
    "In-process timers on the machine of the run. The LLM host latency of the reader, the judge and "
    "the summarizer is network-bound. mcpOverhead is recallMs minus total, gateScore and render, "
    "floored at 0. A stage that did not run is left out of its own block. The ingest percentiles of a "
    "run with several cases come from a log-bucket histogram: they are approximate, with a bucket "
    "resolution of 5 percent. Their mean and max are exact."
)
SOURCE_HASH_LENGTH = 16
SOURCE_SHARDS_FIELD = "from_run_shards"
REUSE_FIELD = "reuse"
REUSED_TEXT = re.compile(r"this run loads (\d+) of (\d+) cases from finished stores")
QUIET_RULE = (
    "quietHost is true when the load average over 1 minute at the start of ingest and of recall is "
    "below half of the CPU count and no other runner was running."
)
CAMEL = {"gate_score": "gateScore", "gather_wall": "gatherWall", "query_embed": "queryEmbed", "dense_parent": "denseParent", "dense_chunk": "denseChunk", "fetch_memories": "fetchMemories", "reselect_embeddings": "reselectEmbeddings", "session_vote": "sessionVote", "temporal_boost": "temporalBoost"}  # fmt: skip


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in bench_stats.jsonl_lines(path.read_text(encoding="utf-8"))]


def read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def split_carried(
    calls: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]
) -> tuple[list[Mapping[str, Any]], int]:
    """Split the summarizer calls into the calls of this run and the count of carried calls.

    A run that loaded cases from finished stores holds their calls in its call file. An earlier
    run paid for them, so the cost of this run leaves them out. A call belongs to a loaded case
    when its ``case`` is in ``reuse.reused``."""
    loaded = {item["case"] for item in (manifest.get(REUSE_FIELD) or {}).get("reused") or ()}
    own = [call for call in calls if call.get("case") not in loaded]
    return own, len(calls) - len(own)


def write_path_reason(
    manifest: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
    stages: Mapping[str, Any] | None,
) -> str | None:
    """Why the write-path call data cannot be trusted, or None when it can.

    A run with no call writes no call file. That is true only when the manifest counts 0 calls."""
    write_path = manifest.get("write_path")
    if write_path is None:
        return NOT_RECORDED
    declared = write_path.get("summarizerCalls")
    if not isinstance(declared, int):
        return "the manifest does not state the number of summarizer calls"
    if declared != len(calls):
        return (
            f"summarizer_calls.jsonl holds {len(calls)} rows but the manifest counts {declared} calls: "
            "the file is missing or short"
        )
    # A raw run makes no call. An open stage entry cannot hide a call, so it keeps its 0.
    if write_path.get("mode") == "llm" and any(
        r.get("completed") is False for r in stage_runs(stages, "ingest")
    ):
        return "an ingest run of this result did not complete: some summarizer calls may be missing"
    return None


def score(correct: int, total: int) -> dict[str, Any]:
    if not total:
        return {"questions": 0, "correct": 0, "accuracy": None, "ci95": None}
    low, high = su.wilson(correct, total)
    return {
        "questions": total,
        "correct": correct,
        "accuracy": round(correct / total, su.DIGITS),
        "ci95": {"method": "wilson", "low": round(low, su.DIGITS), "high": round(high, su.DIGITS)},
    }


def group_scores(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[bool]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(bool(row["correct"]))
    return {name: score(sum(flags), len(flags)) for name, flags in sorted(groups.items())}


def scores_section(
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    manifest: Mapping[str, Any],
    read: Sequence[Mapping[str, Any]],
    abstention_reason: str,
    *,
    kind: str = "qa",
    held: int = 0,
    abstention_bucket: str | None = None,
) -> dict[str, Any]:
    usage = summary.get("usage") or {}
    planned = manifest.get("questions")
    errors = summary.get("errors") or {}
    in_bucket = [r for r in rows if abstention_bucket and r["category"] == abstention_bucket]
    answerable = [r for r in rows if r not in in_bucket] if in_bucket else []
    if kind == "retrieval":
        abstention = su.scalar(None, "the abstention proxy is retrieval.abstentionProxy")
        scored = su.scalar(
            None, "a retrieval run scores only the questions that name gold evidence"
        )
    else:
        abstention = (
            su.scalar(round(sum(bool(r["correct"]) for r in in_bucket) / len(in_bucket), su.DIGITS))
            if in_bucket
            else su.scalar(None, abstention_reason)
        )
        scored = (
            su.scalar(score(sum(bool(r["correct"]) for r in answerable), len(answerable)))
            if in_bucket
            else su.scalar(None, "this benchmark has no abstention bucket")
        )
    average = bench_stats.task_averaged(rows)
    return {
        "overall": score(sum(bool(r["correct"]) for r in rows), len(rows)),
        "byCategory": group_scores(rows, "category"),
        "bySplit": group_scores(rows, "split"),
        "abstention": abstention,
        "answerable": scored,
        "taskAveraged": su.scalar(
            None if average is None else round(average / 100, su.DIGITS),
            "the rows name no question type",
        ),
        "errors": {
            "read": int(errors.get("read", 0)),
            "judge": int(errors.get("judge", 0)),
            "judgeUnparsed": int(summary.get("judge_unparsed", 0)),
            "truncated": sum(
                int((usage.get(r) or {}).get("truncated", 0)) for r in ("reader", "judge")
            ),
            "refused": sum(bool(r.get("refused")) for r in read),
            "incomplete": (
                max(int(planned) - len(rows) - held, 0) if isinstance(planned, int) else 0
            ),
        },
    }


def retrieval_section(
    rows: Sequence[Mapping[str, Any]],
    held: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    kind: str,
) -> dict[str, Any]:
    """The measures of the retrieval arm. A QA run has none: every value is null with a reason."""
    if kind != "retrieval":
        none = "a QA run reports the answer score: see scores"
        return {
            "basis": none,
            "k": su.scalar(None, none),
            "hitK": su.scalar(None, none),
            "recallAny5": su.scalar(None, none),
            "recallAll5": su.scalar(None, none),
            "ndcg10": su.scalar(None, none),
            "mrr": su.scalar(None, none),
            "abstentionProxy": su.scalar(None, none),
        }
    settings = manifest.get("settings") or {}
    counts = bench_stats.retrieval_counts(rows, held)
    means = bench_stats.retrieval_means(rows)
    return {
        "basis": RETRIEVAL_BASIS,
        "k": su.scalar(settings.get("k"), NOT_RECORDED),
        "hitK": su.scalar(settings.get("hitK"), NOT_RECORDED),
        "recallAny5": su.scalar(score(sum(bool(r["correct"]) for r in rows), len(rows))),
        "recallAll5": su.scalar(score(counts["recall_all@5"][1], len(rows))),
        "ndcg10": su.scalar(round(means["ndcg@10"], su.DIGITS) if means else None, "no scored row"),
        "mrr": su.scalar(round(means["mrr"], su.DIGITS) if means else None, "no scored row"),
        "abstentionProxy": su.scalar(
            score(counts["abstention proxy"][1], len(held)) if held else None,
            "the run has no abstention question",
        ),
    }


def values(rows: Sequence[Mapping[str, Any]], key: str, inner: str | None = None) -> list[Any]:
    """One value of each row. With ``inner``, the value of that key inside a nested mapping."""
    if inner is None:
        return [row.get(key) for row in rows]
    return [row[key].get(inner) if isinstance(row.get(key), Mapping) else None for row in rows]


def recall_has_timings(recall: Sequence[Mapping[str, Any]]) -> bool:
    return any(isinstance(r.get("timings"), Mapping) for r in recall)


def ingest_step(ingest: Sequence[Mapping[str, Any]], step: str) -> dict[str, Any]:
    """The stat of one ingest step over all cases. Several cases pool their histograms."""
    cases = [(row.get("timings") or {}).get(step) for row in ingest]
    histograms = [
        ((row.get("timingHistograms") or {}).get("steps") or {}).get(step) for row in ingest
    ]
    meta: Mapping[str, Any] = next(
        (row["timingHistograms"] for row in ingest if row.get("timingHistograms")), {}
    )
    return su.merge_case_stats(
        cases, NOT_RECORDED, histograms, ratio=meta.get("ratio"), floor_ms=meta.get("floorMs")
    )


def latency_section(
    recall: Sequence[Mapping[str, Any]],
    read: Sequence[Mapping[str, Any]],
    judge: Sequence[Mapping[str, Any]],
    ingest: Sequence[Mapping[str, Any]],
    calls: Sequence[Mapping[str, Any]],
    *,
    write_path_problem: str | None,
) -> dict[str, Any]:
    missing = NOT_RECORDED
    stages: dict[str, Any] = {}
    for name in RECALL_STAGES:
        if name == "mcpOverhead":
            continue
        snake = next((k for k, v in CAMEL.items() if v == name), name)
        measured = [v for v in values(recall, "timings", snake) if v is None or v != 0]
        stages[name] = su.stat(measured, NOT_RUN if recall_has_timings(recall) else missing)
    residuals = [
        max(
            0.0,
            float(r["recallMs"])
            - float(t["total"])
            - float(t.get("gate_score") or 0)
            - float(t.get("render") or 0),
        )
        for r in recall
        if isinstance(r.get("recallMs"), (int, float))
        and isinstance(t := r.get("timings"), Mapping)
        and isinstance(t.get("total"), (int, float))
    ]
    stages["mcpOverhead"] = su.stat(residuals, missing)
    none_reason = write_path_problem or "no call of this role in this run"
    chain = {r["id"]: [r.get("recallMs")] for r in recall}
    for rows_, index in ((read, 1), (judge, 2)):
        for r in rows_:
            chain.setdefault(r["id"], [None])
            slot = chain[r["id"]]
            slot.extend([None] * (index - len(slot)))
            slot.append(r.get("ms"))
    totals = [
        sum(float(p) for p in parts if p is not None)
        for parts in chain.values()
        if len(parts) == 3 and all(isinstance(p, (int, float)) for p in parts)
    ]
    return {
        "basis": LATENCY_BASIS,
        "recallEndToEnd": su.stat(values(recall, "recallMs"), missing),
        "recallStages": stages,
        "ingestPerTurn": {step: ingest_step(ingest, step) for step in ("capture", "remember")},
        "ingestConsolidatePerSession": ingest_step(ingest, "consolidate"),
        "consolidationCall": {
            role: (
                su.null_stat(write_path_problem)
                if write_path_problem
                else su.stat([c.get("ms") for c in calls if c.get("role") == role], none_reason)
            )
            for role in ROLES
        },
        "reader": su.stat(values(read, "ms"), missing),
        "judge": su.stat(values(judge, "ms"), missing),
        "chainPerQuestion": su.stat(totals, missing),
    }


def size_section(
    recall: Sequence[Mapping[str, Any]],
    read: Sequence[Mapping[str, Any]],
    judge: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    no_selection = "the run records no delivery fields: it used no selection option"
    sources = {
        "poolRows": (recall, "poolSize", no_selection),
        "keptRows": (recall, "keptCount", no_selection),
        "deliveredRows": (recall, "deliveredCount", no_selection),
        "deliveredChars": (recall, "formattedChars", no_selection),
        "readerChars": (recall, "readerChars", no_selection),
        "readerPromptTokens": (read, "prompt_tokens", NOT_RECORDED),
        "readerCompletionTokens": (read, "completion_tokens", NOT_RECORDED),
        "readerThinkingTokens": (
            read,
            "thinking_tokens",
            "the endpoint does not report thinking tokens",
        ),
        "judgePromptTokens": (judge, "prompt_tokens", NOT_RECORDED),
        "judgeCompletionTokens": (judge, "completion_tokens", NOT_RECORDED),
        "judgeThinkingTokens": (
            judge,
            "thinking_tokens",
            "the endpoint does not report thinking tokens",
        ),
    }
    return {
        name: su.stat(values(rows, key), reason) for name, (rows, key, reason) in sources.items()
    }


def total_reason(stages: Mapping[str, Mapping[str, Any]]) -> str:
    """Name the stages that have no cost, so a total of null explains itself."""
    names = [name for name, stage in stages.items() if stage["usd"]["value"] is None]
    return "no cost for: " + ", ".join(
        f"{name} ({stages[name]['usd']['nullReason']})" for name in names
    )


def usd(
    prompt: int | None,
    completion: int | None,
    price: Sequence[float] | None,
    missing: str = "the token counts are not recorded",
) -> dict[str, Any]:
    if prompt is None or completion is None:
        return su.scalar(None, missing)
    if prompt == completion == 0:
        return su.scalar(0.0)
    if not price:
        return su.scalar(None, "no price for this role in the config")
    return su.scalar(round((prompt * price[0] + completion * price[1]) / 1_000_000, su.DIGITS))


def cost_section(
    summary: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
    prices: Mapping[str, Sequence[float]],
    *,
    write_path_problem: str | None,
    kind: str = "qa",
    carried: int = 0,
) -> dict[str, Any]:
    usage = summary.get("usage") or {}
    prices = dict(prices)
    if "summarizer" not in prices and prices.get("reader"):
        prices["summarizer"] = prices["reader"]
    summarizer = (
        (None, None)
        if write_path_problem
        else (
            sum(int(c.get("prompt_tokens") or 0) for c in calls),
            sum(int(c.get("completion_tokens") or 0) for c in calls),
        )
    )
    stage_tokens = {
        "ingestSummarizer": summarizer,
        "reader": tuple(
            (usage.get("reader") or {}).get(k) for k in ("prompt_tokens", "completion_tokens")
        ),
        "judge": tuple(
            (usage.get("judge") or {}).get(k) for k in ("prompt_tokens", "completion_tokens")
        ),
    }
    role_of = {"ingestSummarizer": "summarizer", "reader": "reader", "judge": "judge"}
    stages = {}
    for stage, (prompt, completion) in stage_tokens.items():
        reason = (
            (write_path_problem or NOT_RECORDED) if stage == "ingestSummarizer" else NOT_RECORDED
        )
        if kind == "retrieval" and stage != "ingestSummarizer":
            stages[stage] = {
                name: su.scalar(None, NO_QA_CALL)
                for name in ("promptTokens", "completionTokens", "usd")
            }
            continue
        stages[stage] = {
            "promptTokens": su.scalar(prompt, reason),
            "completionTokens": su.scalar(completion, reason),
            "usd": usd(prompt, completion, prices.get(role_of[stage]), reason),
        }
    parts = [s["usd"]["value"] for s in stages.values()]
    total = (
        su.scalar(round(sum(parts), su.DIGITS))
        if None not in parts
        else su.scalar(None, NO_QA_CALL if kind == "retrieval" else total_reason(stages))
    )
    return {
        "basis": (
            "Tokens times the price per million tokens of the config. The completion tokens include "
            "thinking tokens. The summarizer calls use the reader endpoint and the reader model, so "
            "the summarizer price defaults to the reader price."
            + (
                f" {carried} summarizer calls came with cases that this run loaded from finished "
                "stores. An earlier run paid for them, so this cost leaves them out."
                if carried
                else ""
            )
        ),
        "pricePerMillion": {
            role: list(prices[role]) if prices.get(role) else None
            for role in ("reader", "judge", "summarizer")
        },
        "stages": stages,
        "totalUsd": total,
        "meterUsd": su.scalar(None, "the bundle does not read the loopback meter"),
        **({"carriedSummarizerCalls": carried} if carried else {}),
    }


def retry_count(rows: Sequence[Mapping[str, Any]]) -> int:
    return sum(max(int(r.get("attempts") or 1) - 1, 0) for r in rows)


def calls_section(
    summary: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
    read: Sequence[Mapping[str, Any]],
    judge: Sequence[Mapping[str, Any]],
    *,
    write_path_problem: str | None,
    kind: str = "qa",
) -> dict[str, Any]:
    usage = summary.get("usage") or {}
    errors = summary.get("errors") or {}

    def count(value: int | None) -> dict[str, Any]:
        return su.scalar(value, NOT_RECORDED)

    def asked(value: int | None) -> dict[str, Any]:
        return su.scalar(value, NO_QA_CALL if kind == "retrieval" else NOT_RECORDED)

    def write_path(value: int) -> dict[str, Any]:
        """A count of the write path. Null with the reason when the call file cannot be trusted."""
        return su.scalar(None, write_path_problem) if write_path_problem else su.scalar(value)

    by_role = {role: write_path(sum(c.get("role") == role for c in calls)) for role in ROLES}
    by_role |= {role: asked((usage.get(role) or {}).get("calls")) for role in ("reader", "judge")}
    attempts_known = all("attempts" in r for r in (*read, *judge)) and bool(read or judge)
    return {
        "byRole": by_role,
        "writePathLlmCalls": write_path(len(calls)),
        "retries": {
            "reader": asked(retry_count(read) if attempts_known else None),
            "judge": asked(retry_count(judge) if attempts_known else None),
            "summarizer": write_path(retry_count(calls)),
        },
        "failures": {
            "reader": asked(errors.get("read")),
            "judge": asked(errors.get("judge")),
            "summarizer": write_path(sum(not c.get("ok", True) for c in calls)),
        },
    }


def sum_counts(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int] | None:
    found = [r[key] for r in rows if isinstance(r.get(key), Mapping)]
    if not found:
        return None
    total: dict[str, int] = {}
    for part in found:
        for name, value in part.items():
            total[name] = total.get(name, 0) + int(value)
    return dict(sorted(total.items()))


def wall_total(ingest: Sequence[Mapping[str, Any]], key: str, reason: str) -> dict[str, Any]:
    found = [r[key] for r in ingest if isinstance(r.get(key), (int, float))]
    return su.scalar(round(sum(found), 3) if found else None, reason)


def undigested_sessions(ingest: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The sessions that a consolidated run left with raw rows only, from the ingest rows."""
    counts = [
        found["count"]
        for row in ingest
        if isinstance(corpus := row.get("corpus"), Mapping)
        and isinstance(found := corpus.get("undigested_sessions"), Mapping)
    ]
    return su.scalar(sum(counts) if counts else None, NO_UNDIGESTED_COUNT)


def store_section(
    ingest: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    reason = NOT_RECORDED
    tiers = sum_counts(ingest, "rowsByTier")
    if tiers is None:
        tiers = sum_counts(
            [
                {"t": r["corpus"]["tier_counts"]}
                for r in ingest
                if isinstance(r.get("corpus"), Mapping) and r["corpus"].get("tier_counts")
            ],
            "t",
        )

    def total(key: str) -> dict[str, Any]:
        found = [r[key] for r in ingest if isinstance(r.get(key), (int, float))]
        return su.scalar(int(sum(found)) if found else None, reason)

    embeddings = [r["embedding"] for r in ingest if isinstance(r.get("embedding"), Mapping)]
    first = embeddings[0] if embeddings else {}
    pinned = ((manifest or {}).get("memory") or {}).get("embedding_model") or {}
    model_hash = first.get("modelHash") or str(pinned.get("onnx_sha256") or "")[:16] or None
    rates = [
        (r["embedRowsPerSec"], r.get("turns", 0))
        for r in ingest
        if isinstance(r.get("embedRowsPerSec"), (int, float))
    ]
    weight = sum(w for _, w in rates)
    rate = round(sum(v * w for v, w in rates) / weight, su.DIGITS) if weight else None
    db_sizes = [r["dbBytes"] for r in ingest if isinstance(r.get("dbBytes"), int)]
    return {
        "turnsIngested": total("turns"),
        "rowsByTier": su.scalar(tiers, reason),
        "rowsByRole": su.scalar(sum_counts(ingest, "rowsByRole"), reason),
        "digestRows": total("digestRows"),
        "factRows": total("factRows"),
        "procedureRows": total("procedureRows"),
        "databaseBytes": su.scalar(max(db_sizes) if db_sizes else None, reason),
        "embedding": {
            "provider": first.get("provider"),
            "dimension": su.scalar(first.get("dim"), first.get("nullReason") or reason),
            "modelHash": su.scalar(model_hash, first.get("nullReason") or reason),
        },
        "embeddingRowsPerSecond": su.scalar(
            rate,
            "the run records no embedding rate: no embedding provider was set or the run predates it",
        ),
        "ingestWallSeconds": wall_total(ingest, "ingestWallS", reason),
        "consolidationWallSeconds": wall_total(ingest, "consolidateWallS", reason),
        "undigestedSessions": undigested_sessions(ingest),
    }


def stage_runs(stages: Mapping[str, Any] | None, name: str) -> list[Mapping[str, Any]]:
    return list(((stages or {}).get("stages") or {}).get(name, {}).get("runs", []))


def recorded(node: Any, reason: str = NOT_RECORDED) -> dict[str, Any]:
    """Pass on a scalar of ``stages.json``, or make a null one."""
    if isinstance(node, Mapping) and set(node) == {"value", "nullReason"}:
        return (
            su.scalar(node["value"], node["nullReason"])
            if node["value"] is not None
            else su.scalar(None, node["nullReason"] or reason)
        )
    return su.scalar(None, reason)


def quiet_host(
    cores: int | None, first_loads: Sequence[float], concurrent: int | None
) -> dict[str, Any]:
    """The ``quietHost`` value: the rule of ``QUIET_RULE``. The first loads are the 1 minute loads
    at the start of ingest and of recall."""
    if cores and len(first_loads) == 2 and concurrent is not None:
        return su.scalar(concurrent == 0 and all(v < cores / 2 for v in first_loads))
    return su.scalar(
        None, "the load average, the CPU count or the count of other runners is not recorded"
    )


def resources_section(stages: Mapping[str, Any] | None, env: Mapping[str, Any]) -> dict[str, Any]:
    environment = (stages or {}).get("environment") or {}
    system = env.get("system") or {}
    peaks = {}
    for name in ("ingest", "recall", "read", "judge"):
        found = [
            r["peakRssBytes"]["value"]
            for r in stage_runs(stages, name)
            if isinstance((r.get("peakRssBytes") or {}).get("value"), (int, float))
        ]
        peaks[name] = su.scalar(round(max(found) / MIB, 3) if found else None, NOT_RECORDED)

    def load(name: str, edge: str, pick: int) -> dict[str, Any]:
        runs = stage_runs(stages, name)
        return recorded(runs[pick].get(edge) if runs else None)

    cores = recorded(environment.get("cpuCount"))
    if cores["value"] is None and system.get("cpu_count"):
        cores = su.scalar(int(system["cpu_count"]))
    loads = {
        "ingestStart": load("ingest", "loadAverageStart", 0),
        "ingestEnd": load("ingest", "loadAverageEnd", -1),
        "recallStart": load("recall", "loadAverageStart", 0),
        "recallEnd": load("recall", "loadAverageEnd", -1),
    }
    runners = [
        r["concurrentRunners"]["value"]
        for n in ("ingest", "recall", "read", "judge")
        for r in stage_runs(stages, n)
        if isinstance((r.get("concurrentRunners") or {}).get("value"), int)
    ]
    first_loads = [
        loads[k]["value"][0] for k in ("ingestStart", "recallStart") if loads[k]["value"]
    ]
    concurrent = max(runners) if runners else None
    quiet = quiet_host(cores["value"], first_loads, concurrent)
    return {
        "peakRssMiB": peaks,
        "cpu": {"count": cores, "model": recorded(environment.get("cpuModel"))},
        "os": su.scalar(
            environment.get("os")
            or (f"{system.get('os')} {system.get('release')}" if system.get("os") else None),
            NOT_RECORDED,
        ),
        "python": su.scalar(environment.get("python") or env.get("python"), NOT_RECORDED),
        "packages": dict(
            environment.get("packages")
            or {k: v for k, v in (env.get("packages") or {}).items() if v}
        ),
        "loadAverage": loads,
        "concurrentJobs": su.scalar(concurrent, NOT_RECORDED),
        "quietHost": quiet,
        "quietHostRule": QUIET_RULE,
    }


def config_hash(
    preset_args: Sequence[str], preset_env: Mapping[str, str], manifest: Mapping[str, Any]
) -> str:
    """A hash of the settings that decide a score. It holds no secret: the manifest holds none."""
    payload = {
        "args": list(preset_args),
        "env": dict(preset_env),
        "memory": manifest.get("memory"),
        "settings": manifest.get("settings"),
        **(
            {"recall_deadline": manifest["recall_deadline"]}
            if "recall_deadline" in manifest
            else {}
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


DEADLINE_NOT_RECORDED = "not recorded: the run predates this field"


def recall_deadline(
    manifest: Mapping[str, Any], addendum: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The recall deadline of a run, if it is the shipped one, and where the number came from.

    The manifest comes first. The addendum of the run directory serves only when the manifest does
    not hold the deadline, and the key ``recallDeadlineSource`` names the source."""
    recorded = manifest.get("recall_deadline")
    if isinstance(recorded, Mapping) and type(recorded.get("effective_ms")) is int:
        milliseconds, shipped, source = (
            recorded["effective_ms"],
            recorded.get("shipped_ms"),
            "manifest",
        )
    elif addendum and "recallDeadlineMs" in addendum:
        milliseconds = addendum["recallDeadlineMs"]
        shipped, source = addendum.get("recallDeadlineDefaultMs"), "addendum"
    else:
        return {
            "recallDeadlineMs": su.scalar(None, DEADLINE_NOT_RECORDED),
            "recallDeadlineIsDefault": su.scalar(None, DEADLINE_NOT_RECORDED),
            "recallDeadlineSource": None,
        }
    return {
        "recallDeadlineMs": su.scalar(milliseconds),
        "recallDeadlineIsDefault": su.scalar(
            milliseconds == shipped if shipped is not None else None,
            "the shipped deadline is not recorded",
        ),
        "recallDeadlineSource": source,
    }


def gate_weights(
    manifest: Mapping[str, Any], hashes: Mapping[str, Any], preset_args: Sequence[str]
) -> tuple[str | None, str]:
    """The prefix of the hash of the gate weights that the run used, and a note on its source.

    The manifest names the hash of the installed artifact when the gate is on. A preset that turns
    the gate off uses no weights. An older run falls back to the bundled artifact files, and the
    note then says that the hash is inferred. With no hash the note is the reason."""
    selection = (manifest.get("settings") or {}).get("selection") or {}
    if sha := selection.get("artifactSha256"):
        return str(sha)[:16], "recorded in the manifest"
    args = list(preset_args)
    if (manifest.get("settings") or {}).get("smoke"):
        return None, "this is a smoke run: the gate does not run"
    off = selection.get("mode") == "off" or any(
        args[i : i + 2] == ["--selection", "off"] for i in range(len(args))
    )
    if off:
        return None, "the gate is off in this run: no weights file is used"
    bundled = list((hashes.get("gate_weights") or {}).values())
    if bundled:
        return bundled[0], "inferred from the bundled artifact: the manifest names no hash"
    return None, "the gate weights hash is not recorded"


def no_source_reason(manifest: Mapping[str, Any]) -> str:
    """Why a run names no source run: it joins source shards, loads reused cases or ingests alone."""
    if shards := manifest.get(SOURCE_SHARDS_FIELD):
        return (
            f"this run copies the corpus of {len(shards)} source shards: "
            f"manifest.json lists them in {SOURCE_SHARDS_FIELD}"
        )
    reuse = manifest.get(REUSE_FIELD) or {}
    if reused := reuse.get("reused"):
        return (
            f"this run loads {len(reused)} of {reuse['requested']} cases from finished stores: "
            f"manifest.json lists them in {REUSE_FIELD}"
        )
    return "this run does not copy the corpus of another run"


def reuse_counts(reason: str) -> tuple[int, int] | None:
    """The loaded and the requested cases that a reuse reason names, or None for another reason."""
    return (int(found[1]), int(found[2])) if (found := REUSED_TEXT.match(reason)) else None


def reproducibility_section(
    run_id: str,
    preset: str,
    manifest: Mapping[str, Any],
    env: Mapping[str, Any],
    preset_args: Sequence[str],
    preset_env: Mapping[str, str],
    addendum: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    git = env.get("git") or {}
    hashes = env.get("hashes") or {}
    weights, weights_reason = gate_weights(manifest, hashes, preset_args)
    dataset = str((manifest.get("dataset") or {}).get("sha256") or "")[:16]
    origin = manifest.get("from_run") or {}
    no_source = no_source_reason(manifest)
    render = (manifest.get("settings") or {}).get("render")
    row_cap = (manifest.get("settings") or {}).get("injectionMaxRowChars")
    row_excerpt = (manifest.get("settings") or {}).get("injectionRowExcerpt")
    exempt_rows = (manifest.get("settings") or {}).get("injectionRowCapExemptRows")
    keep_floor = (manifest.get("settings") or {}).get("selectionKeepFloor")
    packer_mode = (manifest.get("settings") or {}).get("packerMode")
    return {
        "treeSha": su.scalar(git.get("commit"), "the git commit is not recorded"),
        "dirty": su.scalar(git.get("dirty"), "the work tree state is not recorded"),
        "preset": preset,
        "configHash": config_hash(preset_args, preset_env, manifest),
        "datasetSha256": su.scalar(dataset or None, "the manifest holds no dataset hash"),
        "promptHashes": {
            k: v for k, v in (hashes.get("prompts") or {}).items() if isinstance(v, str)
        },
        "weightsHash": su.scalar(weights, weights_reason),
        "weightsHashSource": weights_reason,
        "sourceRunId": su.scalar(origin.get("runId"), no_source),
        "sourceManifestSha256": su.scalar(
            str(origin["manifestSha256"])[:SOURCE_HASH_LENGTH]
            if origin.get("manifestSha256")
            else None,
            no_source,
        ),
        **recall_deadline(manifest, addendum),
        **({"render": render} if render else {}),
        **({"injectionMaxRowChars": row_cap} if row_cap else {}),
        **({"injectionRowExcerpt": True} if row_excerpt else {}),
        **({"injectionRowCapExemptRows": exempt_rows} if exempt_rows else {}),
        **({"selectionKeepFloor": keep_floor} if keep_floor else {}),
        **({"packerMode": packer_mode} if packer_mode else {}),
        **({"missingShards": missing} if (missing := manifest.get("missing_shards")) else {}),
        **({"modelDifference": True} if manifest.get("modelDifference") is True else {}),
        "seeds": {
            "sample": (manifest.get("settings") or {}).get("seed"),
            "bootstrap": BOOTSTRAP_SEED,
        },
        "runId": run_id,
    }


def build_metrics(
    run_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
    benchmark: str,
    mode: str,
    preset: str,
    env: Mapping[str, Any],
    prices: Mapping[str, Sequence[float]],
    abstention_reason: str,
    preset_args: Sequence[str] = (),
    preset_env: Mapping[str, str] | None = None,
    abstention_bucket: str | None = None,
    historical: bool = False,
) -> dict[str, Any]:
    """The bundle of a run. ``rows`` are the rows of ``questions.jsonl``."""
    manifest = read_json(run_dir / "manifest.json") or {}
    summary = read_json(run_dir / "summary.json") or {}
    stages = read_json(run_dir / "stages.json")
    recall, read, judge, ingest = (
        read_jsonl(run_dir / f"{name}.jsonl") for name in ("recall", "read", "judge", "ingest")
    )
    calls = read_jsonl(run_dir / "summarizer_calls.jsonl")
    own_calls, carried = split_carried(calls, manifest)
    kind = "retrieval" if manifest.get("kind") == "retrieval" else "qa"
    held = [r for r in read_jsonl(run_dir / "retrieval.jsonl") if r.get("abstain")]
    write_path_problem = write_path_reason(manifest, calls, stages)
    settings = manifest.get("settings") or {}
    subset = (
        {"limit": settings["limit"], "seed": settings.get("seed")}
        if settings.get("limit")
        else su.selection_subset(manifest)
    )
    if label := su.partial_label(manifest):
        subset = {**(subset or {}), "partial": label}
    return {
        "schemaVersion": SCHEMA_VERSION,
        "run": {
            "runId": run_id,
            "benchmark": benchmark,
            "mode": mode,
            "preset": preset,
            "smoke": bool(summary.get("smoke")),
            "historical": historical,
            "subset": subset,
        },
        "scores": scores_section(
            rows,
            summary,
            manifest,
            read,
            abstention_reason,
            kind=kind,
            held=len(held),
            abstention_bucket=abstention_bucket,
        ),
        "latencyMs": latency_section(
            recall, read, judge, ingest, calls, write_path_problem=write_path_problem
        ),
        "size": size_section(recall, read, judge),
        "cost": cost_section(
            summary, own_calls, prices, write_path_problem=write_path_problem, kind=kind,
            carried=carried,
        ),
        "calls": calls_section(
            summary, calls, read, judge, write_path_problem=write_path_problem, kind=kind
        ),
        "retrieval": retrieval_section(
            rows, [{"unsupported": h["unsupported"]} for h in held], manifest, kind=kind
        ),
        "store": store_section(ingest, manifest),
        "resources": resources_section(stages, env),
        "reproducibility": reproducibility_section(
            run_id, preset, manifest, env, preset_args, preset_env or {}, run_addendum.load(run_dir)
        ),
    }
