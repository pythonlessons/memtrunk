"""Shared harness for the public memory benchmarks: MCP client, ingestion, metrics and the CLI.

Everything goes through the public MCP tools (``memory_capture_turn``, ``memory_remember``,
``memory_consolidate``, ``memory_recall``) over the in-process transport, so a number printed here
is what a coding agent calling ``memtrunk mcp`` would get. Each case runs as its own user, which
isolates its haystack from every other case without clearing the database.

Ingestion is the raw-turn floor: every turn is captured for consolidation and also stored verbatim
as an episodic memory, so recall works with consolidation off and no LLM is ever called. A default
run only queues each session with ``memory_consolidate`` (``wait=False``). With ``--consolidate`` the
call sends ``wait=True``, consolidation runs and the digests join the pool; a digest is credited to
the session it came from.

Without a reader LLM the metrics are retrieval-side:

* ``recall_any@5`` / ``recall_all@5`` / ``ndcg@10`` / ``mrr`` — over the questions that name gold
  evidence, on the ranked, de-duplicated evidence refs of the recalled memories.
* ``token_f1`` — the best token-level F1 between the gold answer and any answer-sized window of
  the top five recalled memories: an extractive upper bound, not a generated-answer score.
* ``abstention_accuracy`` — over the unanswerable questions, the share for which no top-five
  memory covers at least ``ANSWERABLE_COVERAGE`` of the question's content terms. A support proxy,
  not a judged refusal.
* ``context_token_reduction_pct`` — how much smaller the recalled memory payload (whitespace
  tokens, without the fixed instruction preamble) is than the whole haystack.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

import memtrunk_memory
from memtrunk_memory.hooks_cli import (
    ENCODER_NAME,
    ENCODER_ONNX_SHA256,
    MAX_TURN_BYTES,
    LocalSelectionMode,
    Transport,
    bound_turn_text,
    collect_recall_stages,
    effective_recall_deadline_ms,
    embedding_cache_stats,
    embedding_model,
    forget_summarizer_settings,
    get_memory_engine,
    get_memory_settings,
    local_memory,
    local_transport,
    store_rows,
    use_local_engine_recall_defaults,
)

from . import _qa_embedding_cache
from ._qa_store import StoreError

PROJECT: Final = "/benchmarks/memtrunk"
RECALL_K: Final = 10
HIT_K: Final = 5
ANSWERABLE_COVERAGE: Final = 0.6
_CAPTURE_BATCH: Final = 50
_WORD: Final = re.compile(r"[a-z0-9]+")
_ARTICLES: Final = frozenset({"a", "an", "the"})
_STOPWORDS: Final = frozenset(
    """what which who whom whose when where why how the and for are was were did does has have had
    you your she her his him its our their with that this from about into than then them they there
    been being will would could should can not but also any all many much""".split()
)

TransportFor = Callable[[str], Transport]
Speakers = Literal["role", "name"]


@dataclass(frozen=True, slots=True)
class Turn:
    ref: str
    role: str
    speaker: str
    text: str


@dataclass(frozen=True, slots=True)
class Session:
    id: str
    when: str
    ts: str | None
    turns: tuple[Turn, ...]


@dataclass(frozen=True, slots=True)
class Question:
    bucket: str
    text: str
    answer: str
    gold: frozenset[str]
    abstain: bool = False


@dataclass(frozen=True, slots=True)
class Case:
    user_id: str
    sessions: tuple[Session, ...]
    questions: tuple[Question, ...]


@dataclass(frozen=True, slots=True)
class Benchmark:
    name: str
    group_key: str
    buckets: tuple[str, ...]
    smoke: Callable[[], list[Case]]
    load: Callable[[Path], list[Case]]


@dataclass(frozen=True, slots=True)
class Measured:
    bucket: str
    gold: frozenset[str]
    ranked: tuple[str, ...]
    answer_tokens: tuple[str, ...]
    top_passages: tuple[tuple[str, ...], ...]
    question_terms: frozenset[str]
    abstain: bool
    recalled_tokens: int
    haystack_tokens: int
    latency_ms: float


def distribution_version(distribution: str) -> str | None:
    """The installed version of a distribution. For memtrunk-memory, the version of the code that runs.

    A root-only install bundles memtrunk_memory but has no memtrunk-memory metadata.
    """
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return memtrunk_memory.__version__ if distribution == "memtrunk-memory" else None


def tokens(text: str) -> tuple[str, ...]:
    return tuple(t for t in _WORD.findall(text.lower()) if t not in _ARTICLES)


def content_terms(text: str) -> frozenset[str]:
    return frozenset(t for t in tokens(text) if len(t) > 2 and t not in _STOPWORDS)


def reciprocal_rank(ranked: Sequence[str], gold: frozenset[str]) -> float:
    return next((1 / rank for rank, ref in enumerate(ranked, 1) if ref in gold), 0.0)


def ndcg(ranked: Sequence[str], gold: frozenset[str], k: int) -> float:
    dcg = sum(1 / math.log2(rank + 1) for rank, ref in enumerate(ranked[:k], 1) if ref in gold)
    return dcg / sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))


def span_f1(answer: Sequence[str], passages: Iterable[Sequence[str]]) -> float:
    """Best multiset F1 between *answer* and any window of ``len(answer)`` tokens in *passages*."""
    target, size, best = Counter(answer), len(answer), 0.0
    for passage in passages:
        for start in range(max(len(passage) - size, 0) + 1):
            window = passage[start : start + size]
            if common := sum((Counter(window) & target).values()):
                precision, recall = common / len(window), common / size
                best = max(best, 2 * precision * recall / (precision + recall))
    return best


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for no values."""
    return sorted(values)[max(math.ceil(pct / 100 * len(values)) - 1, 0)] if values else 0.0


def stat(values: Sequence[float]) -> dict[str, Any]:
    """The count, the mean, the p50, p90, p95 and p99 and the max of *values*, to a microsecond.

    Every figure but the count is ``None`` for no values."""
    if not values:
        return {"count": 0, **dict.fromkeys(("mean", "p50", "p90", "p95", "p99", "max"))}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 3),
        **{f"p{pct}": round(percentile(values, pct), 3) for pct in (50, 90, 95, 99)},
        "max": round(max(values), 3),
    }


HISTOGRAM_RATIO = 1.05
HISTOGRAM_FLOOR_MS = 0.01
HISTOGRAM_CEILING_MS = 100_000.0


def histogram_bucket(value_ms: float) -> int:
    """The log bucket of a time in milliseconds: ``floor(log(value / 0.01) / log(1.05))``.

    A value below 0.01 ms or above 100,000 ms counts in the first or the last bucket. The index is
    0 to 330, so a histogram holds 331 entries at most, whatever the size of the corpus. A NaN is an
    error. The reader side holds the same formula in ``benchmarks/_shared/stats_util.py``, because
    this package cannot import that folder. A test pins the two together."""
    if math.isnan(value_ms):
        raise ValueError("a time sample must be a number, not NaN")
    clipped = min(max(value_ms, HISTOGRAM_FLOOR_MS), HISTOGRAM_CEILING_MS)
    return int(math.log(clipped / HISTOGRAM_FLOOR_MS) / math.log(HISTOGRAM_RATIO))


class IngestTimer:
    """The time of each step of an ingest, in milliseconds, kept as one sample for each turn.
    The report holds the quantiles of the samples, never the samples.

    ``capture`` and ``remember`` hold one sample for each turn. ``consolidate`` holds one for each
    session. A capture batch of *n* turns adds *n* samples of its time divided by *n*.

    ``histograms`` holds the same samples as a sparse log-bucket histogram. Histograms of several
    cases add up, so a reader can pool them for the percentiles of a whole run."""

    KINDS = ("capture", "remember", "consolidate")

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {kind: [] for kind in self.KINDS}
        self.buckets: dict[str, dict[int, int]] = {kind: {} for kind in self.KINDS}
        self.cache_start = embedding_cache_stats()

    def record(self, kind: str, started: float, turns: int = 1) -> None:
        sample = (time.perf_counter() - started) * 1000 / turns
        self.samples[kind] += [sample] * turns
        index = histogram_bucket(sample)
        self.buckets[kind][index] = self.buckets[kind].get(index, 0) + turns

    def report(self) -> dict[str, Any]:
        return {kind: stat(values) for kind, values in self.samples.items()}

    def histograms(self) -> dict[str, Any]:
        """The ratio and the floor of the buckets, and the sparse counts of each step."""
        return {
            "ratio": HISTOGRAM_RATIO,
            "floorMs": HISTOGRAM_FLOOR_MS,
            "steps": {
                kind: {str(index): count for index, count in sorted(buckets.items())}
                for kind, buckets in self.buckets.items()
            },
        }


def _mean(values: Iterable[float]) -> float | None:
    """Mean to four places; None when the question population for the metric is empty."""
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def summarize(measured: Sequence[Measured]) -> dict[str, Any]:
    scored = [m for m in measured if m.gold]
    answered = [m for m in measured if m.answer_tokens and not m.abstain]
    abstaining = [m for m in measured if m.abstain]
    latencies = [m.latency_ms for m in measured]
    sized = [m for m in measured if m.haystack_tokens]
    return {
        "recall_any@5": _mean(bool(m.gold & set(m.ranked[:HIT_K])) for m in scored),
        "recall_all@5": _mean(m.gold <= set(m.ranked[:HIT_K]) for m in scored),
        "ndcg@10": _mean(ndcg(m.ranked, m.gold, RECALL_K) for m in scored),
        "mrr": _mean(reciprocal_rank(m.ranked, m.gold) for m in scored),
        "token_f1": _mean(span_f1(m.answer_tokens, m.top_passages) for m in answered),
        "abstention_accuracy": _mean(abstention_held(m) for m in abstaining),
        "context_token_reduction_pct": _mean(
            100 * (1 - m.recalled_tokens / m.haystack_tokens) for m in sized
        ),
        "p50_latency_ms": round(percentile(latencies, 50), 2),
        "p95_latency_ms": round(percentile(latencies, 95), 2),
        "avg_recalled_tokens": _mean(m.recalled_tokens for m in measured),
        "questions_evaluated": len(measured),
    }


def _coverage(terms: frozenset[str], passage: Sequence[str]) -> float:
    return len(terms & set(passage)) / len(terms) if terms else 0.0


def abstention_held(measured: Measured) -> bool:
    """The abstention proxy: no recalled passage covers enough of the question terms."""
    return not any(
        _coverage(measured.question_terms, passage) >= ANSWERABLE_COVERAGE
        for passage in measured.top_passages
    )


def build_report(
    benchmark: Benchmark, dataset: str, measured: Sequence[Measured]
) -> dict[str, Any]:
    groups: dict[str, list[Measured]] = {}
    for m in measured:
        groups.setdefault(m.bucket, []).append(m)
    order = [
        *(b for b in benchmark.buckets if b in groups),
        *sorted(groups.keys() - set(benchmark.buckets)),
    ]
    return {
        "benchmark": benchmark.name,
        "dataset": dataset,
        "overall": summarize(measured),
        benchmark.group_key: {bucket: summarize(groups[bucket]) for bucket in order},
    }


class McpClient:
    def __init__(self, send: Transport) -> None:
        self._send = send
        self._next_id = 0

    async def tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._next_id += 1
        message = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        _, reply = await self._send(message)
        if "error" in reply:
            raise RuntimeError(f"{name} failed: {reply['error']['message']}")
        return reply["result"]


def _memory_text(session: Session, turn: Turn) -> str:
    return f"[{session.when}] {turn.speaker}: {bound_turn_text(turn.text)}"


def _captured(turn: Turn, speakers: Speakers) -> dict[str, str]:
    """The ``role`` and ``content`` of the captured copy of *turn*, with the text of the turn cut
    to the bound of the capture hook.

    With ``speakers="name"`` the copy has the role ``user`` and the speaker name in front of the
    text, so the digest writer reads a person and not an assistant.
    """
    if speakers == "name":
        return {"role": "user", "content": f"{turn.speaker}: {bound_turn_text(turn.text)}"}
    return {"role": turn.role, "content": bound_turn_text(turn.text)}


def captured_chars(turn: Turn, speakers: Speakers) -> int:
    """The characters of the captured copy of *turn* as the memory package stores it.

    The package strips the content of a captured turn before it stores it, and it measures its
    enrichment floor on that stored text."""
    return len(_captured(turn, speakers)["content"].strip())


def truncation_record(sessions: Sequence[Session]) -> dict[str, Any]:
    """The ``truncated_turns`` label for the corpus block of a case, or an empty dict.

    A turn is cut when the text is above the bound of the capture hook. The refs hold the session
    id and the index of the turn in the session, never its text."""
    refs = [
        f"{session.id}:{index}"
        for session in sessions
        for index, turn in enumerate(session.turns)
        if bound_turn_text(turn.text) != turn.text
    ]
    if not refs:
        return {}
    return {
        "truncated_turns": {
            "count": len(refs),
            "refs": refs,
            "reason": f"turn above the {MAX_TURN_BYTES:,}-byte bound of the capture hook, "
            "cut to the bound",
        }
    }


async def _stored(
    client: McpClient, tool: str, arguments: dict[str, Any], *, case: Case, session: Session
) -> dict[str, Any]:
    """Call a tool that stores a turn. A refusal stops the run with the message of the tool."""
    result = await client.tool(tool, arguments)
    if result["isError"]:
        raise RuntimeError(
            f"{case.user_id}: {tool} refused a turn of session {session.id}: "
            f"{result['content'][0]['text']}"
        )
    return result


async def ingest(
    client: McpClient,
    case: Case,
    *,
    consolidate: bool = False,
    remember: bool = True,
    speakers: Speakers = "role",
    timer: IngestTimer | None = None,
    lookahead: int = 1,
) -> dict[int, str]:
    """Load every session of *case* through the public tools; the memory id -> evidence ref map.

    A session is only queued for consolidation unless *consolidate* is set, which waits on it.
    With *consolidate* and a *lookahead* above 1 the sessions are all queued first. Then
    ``memory_consolidate`` runs with ``wait`` until a tick consolidates nothing, so one tick holds
    many jobs of the user and the memory package can overlap their digest calls.
    With ``remember=False`` no ``memory_remember`` call runs and the map is empty: the caller
    reads the ids back from the store. The *speakers* mode changes the captured copy only: the
    remembered copy always starts with the speaker name. A *timer* records the time of each step.

    Each turn text is cut to the bound of the capture hook, so no turn reaches the cap of the
    memory package. A tool that refuses a turn raises ``RuntimeError`` with its message.
    """
    ref_by_id: dict[int, str] = {}
    queue_only = consolidate and lookahead > 1
    for session in case.sessions:
        for start in range(0, len(session.turns), _CAPTURE_BATCH):
            batch = session.turns[start : start + _CAPTURE_BATCH]
            began = time.perf_counter()
            await _stored(
                client,
                "memory_capture_turn",
                {
                    "session_id": session.id,
                    "project": PROJECT,
                    "turns": [
                        _captured(t, speakers)
                        | {"turn_id": f"{session.id}:{start + i}"}
                        | ({"ts": session.ts} if session.ts else {})
                        for i, t in enumerate(batch)
                    ],
                },
                case=case,
                session=session,
            )
            if timer:
                timer.record("capture", began, len(batch))
        for turn in session.turns if remember else ():
            began = time.perf_counter()
            stored = await _stored(
                client,
                "memory_remember",
                {
                    "content": _memory_text(session, turn),
                    "project": PROJECT,
                    "kind": "episodic",
                    "session_id": session.id,
                },
                case=case,
                session=session,
            )
            if timer:
                timer.record("remember", began)
            ref_by_id |= dict.fromkeys(stored["structuredContent"]["remembered_ids"], turn.ref)
        began = time.perf_counter()
        await client.tool(
            "memory_consolidate",
            {"session_id": session.id, "project": PROJECT, "wait": consolidate and not queue_only},
        )
        if timer:
            timer.record("consolidate", began)
    if queue_only:
        arguments = {"session_id": case.sessions[-1].id, "project": PROJECT, "wait": True}
        while True:
            began = time.perf_counter()
            result = await client.tool("memory_consolidate", arguments)
            if timer:
                timer.record("consolidate", began)
            if not result["structuredContent"]["consolidatedSessions"]:
                break
    return ref_by_id


@contextlib.contextmanager
def recall_clock(timed: bool = True) -> Iterator[dict[str, Any]]:
    """Yield a dict that holds the timing keys of the recall call inside the block.

    The dict stays empty when *timed* is false, so a row then has the keys that it always had."""
    measures: dict[str, Any] = {}
    if not timed:
        yield measures
        return
    started = time.perf_counter()
    with collect_recall_stages() as stages:
        yield measures
    measures |= {
        "recallMs": round((time.perf_counter() - started) * 1000, 3),
        "timings": stages.as_ms(),
        "denseSkipped": stages.dense_skipped,
        "rerankFailed": stages.rerank_failed,
    }


async def evaluate(
    client: McpClient,
    case: Case,
    ref_by_id: dict[int, str],
    *,
    on_recall: Callable[[int, Measured, Mapping[str, Any], Mapping[str, Any]], None] | None = None,
) -> list[Measured]:
    """Recall each question of *case* and score it. ``on_recall`` sees the question number, the
    measurement, the structured recall result and the timing keys of the recall call."""
    haystack = sum(len(t.text.split()) for s in case.sessions for t in s.turns)
    measured = []
    for number, question in enumerate(case.questions):
        started = time.perf_counter()
        with recall_clock(on_recall is not None) as measures:
            result = await client.tool(
                "memory_recall", {"query": question.text, "project": PROJECT, "k": RECALL_K}
            )
        latency_ms = (time.perf_counter() - started) * 1000
        content = result["structuredContent"]
        items = content["items"]
        measured.append(
            scored := Measured(
                bucket=question.bucket,
                gold=question.gold,
                ranked=tuple(dict.fromkeys(ref_by_id.get(i["id"], i["sessionId"]) for i in items)),
                answer_tokens=tokens(question.answer),
                top_passages=tuple(tokens(i["content"]) for i in items[:HIT_K]),
                question_terms=content_terms(question.text),
                abstain=question.abstain,
                recalled_tokens=sum(len(i["content"].split()) for i in items),
                haystack_tokens=haystack,
                latency_ms=latency_ms,
            )
        )
        if on_recall:
            on_recall(number, scored, content, measures)
    return measured


async def run_cases(
    cases: Sequence[Case], transport_for: TransportFor, *, consolidate: bool = False
) -> list[Measured]:
    """Ingest and evaluate each case as its own user, over the transport built for that user."""
    measured: list[Measured] = []
    for case in cases:
        client = McpClient(transport_for(case.user_id))
        measured += await evaluate(
            client, case, await ingest(client, case, consolidate=consolidate)
        )
    return measured


async def run_benchmark(
    benchmark: Benchmark,
    cases: Sequence[Case],
    transport_for: TransportFor,
    *,
    dataset: str,
    consolidate: bool = False,
) -> dict[str, Any]:
    measured = await run_cases(cases, transport_for, consolidate=consolidate)
    return build_report(benchmark, dataset, measured)


def format_report(report: dict[str, Any], group_key: str) -> str:
    def line(name: str, summary: dict[str, Any]) -> str:
        return f"{name:<26}" + " ".join(f"{key}={value}" for key, value in summary.items())

    rows = [f"{report['benchmark']} ({report['dataset']})", line("overall", report["overall"])]
    return "\n".join(rows + [line(name, summary) for name, summary in report[group_key].items()])


UNPARSEABLE_URL: Final = "<unparseable database URL>"


class StoreLocationError(StoreError):
    """The memory settings or the engine name a database other than the one that the run prepared."""


SENSITIVE_QUERY_PARTS: Final = (
    "pass", "pwd", "secret", "token", "key", "credential", "auth", "sas", "signature",
)  # fmt: skip


def _shown(url: Any) -> str:
    """A database URL for a message, with the password hidden.

    The password in the user part and the values of the query keys that name a secret are hidden.
    A text that does not parse as a URL, or that holds an unescaped @ in its user part, is never
    printed, not even in part."""
    text = str(url)
    if "://" in text and text.split("://", 1)[1].split("/", 1)[0].count("@") > 1:
        return UNPARSEABLE_URL
    try:
        parsed = make_url(url)
        hidden = {
            key: "hidden" if any(part in key.lower() for part in SENSITIVE_QUERY_PARTS) else value
            for key, value in parsed.query.items()
        }
        return parsed.set(query=hidden).render_as_string(hide_password=True)
    except (ArgumentError, ValueError, TypeError):
        return UNPARSEABLE_URL


def check_engine() -> None:
    """Refuse when the engine of the process holds another database than the run store.

    An engine that exists before ``isolated_environment`` keeps its database. The store of the run
    would stay empty while the ingest filled the old database."""
    expected, found = os.environ["MEMORY_DATABASE_URL"], get_memory_engine().url
    if make_url(expected) != found:
        raise StoreLocationError(
            "the memory engine of this process does not point at the store of the run: "
            f"expected {_shown(expected)!r}, found {_shown(found)!r}. Something created the "
            "engine before the run prepared its store"
        )


def isolated_environment(state: Path, *, offline: bool) -> None:
    """Point memory at a throwaway SQLite file, never at an operator's database."""
    database = f"sqlite+aiosqlite:///{state / 'benchmark.db'}"
    os.environ |= {
        "MEMTRUNK_CONFIG_DIR": str(state),
        "MEMORY_DATABASE_URL": database,
        "MEMORY_DATABASE_DIRECT_URL": database,
    }
    if offline:
        os.environ |= {"MEMORY_EMBEDDING_PROVIDER": "none", "MEMORY_RERANKER_PROVIDER": "none"}
    # Code that ran before this call can have cached settings that name another database. A run
    # that ingests there leaves an empty store behind it.
    forget_summarizer_settings()
    found = get_memory_settings().effective_memory_database_url
    forget_summarizer_settings()
    if found != database:
        raise StoreLocationError(
            "the memory settings do not point at the store of the run: "
            f"expected {_shown(database)!r}, found {_shown(found)!r}"
        )


def recall_deadline_record() -> dict[str, int]:
    """The recall deadline that this process uses, and the shipped deadline.

    A recall that misses the deadline falls back to the control ranking. The manifest of a run
    records both numbers, so a result states the deadline that it used."""
    shipped = type(get_memory_settings()).model_fields["memory_recall_deadline_ms"].default
    return {"effective_ms": effective_recall_deadline_ms(), "shipped_ms": int(shipped)}


def pinned_encoder(provider: str) -> dict[str, str] | None:
    """The embedding model and the hash of its file for the local provider, else None.

    The local provider loads one pinned model file, so the hash comes from the loader pin."""
    if provider != "local":
        return None
    return {"name": ENCODER_NAME, "onnx_sha256": ENCODER_ONNX_SHA256}


def database_bytes() -> int:
    """The size of the shared store file and of its write-ahead log."""
    database = Path(os.environ["MEMTRUNK_CONFIG_DIR"]) / "benchmark.db"
    return sum(
        path.stat().st_size
        for path in (database, database.with_name(f"{database.name}-wal"))
        if path.exists()
    )


class StoreFileError(StoreError):
    """The store file of the run exists and cannot be read."""


FILE_READ_TRIES: Final = 3


def file_rows(store_user: str) -> int:
    """The memory rows of one user that the store file holds, read without the engine.

    A missing file and a missing table count as 0 rows. A lock or another operational failure is
    tried 3 times. A file that is not a database fails at once. Both end in ``StoreFileError``, so
    a store that cannot be read is never reported as empty."""
    database = (Path(os.environ["MEMTRUNK_CONFIG_DIR"]) / "benchmark.db").resolve()
    if not database.is_file():
        return 0
    for attempt in range(1, FILE_READ_TRIES + 1):
        try:
            with contextlib.closing(
                sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
            ) as store:
                return int(
                    store.execute(
                        'select count(*) from session_memory where "userId" = ?', (store_user,)
                    ).fetchone()[0]
                )
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc):
                return 0
            if attempt == FILE_READ_TRIES:
                raise StoreFileError(
                    f"the store file of the run cannot be read ({exc}), so its rows are unknown"
                ) from exc
            time.sleep(0.2 * attempt)
        except sqlite3.DatabaseError as exc:
            raise StoreFileError(
                f"the store file of the run is not a readable database ({exc}), so its rows are "
                "unknown"
            ) from exc
    raise AssertionError("unreachable")  # pragma: no cover


async def store_facts(store_user: str) -> dict[str, Any]:
    """What the store holds for one case after the ingest. The numbers carry no timing."""
    counts = await store_rows(store_user)
    return {
        "rowsByTier": counts["byTier"],
        "rowsByRole": counts["byRole"],
        "digestRows": counts["digests"],
        "factRows": counts["byTier"].get("semantic", 0),
        "procedureRows": counts["byTier"].get("procedural", 0),
        "dbBytes": database_bytes(),
        "embedding": embedding_model(),
    }


def ingest_timings(timer: IngestTimer, wall_s: float, embedding: str) -> dict[str, Any]:
    """The timer keys of one ingest row. The rows per second are ``None`` without an embedder."""
    remember = timer.samples["remember"]
    rate = len(remember) / (sum(remember) / 1000) if remember and embedding != "none" else None
    return {
        "timings": timer.report(),
        "timingHistograms": timer.histograms(),
        "embedRowsPerSec": None if rate is None else round(rate, 3),
        "embeddingCache": _qa_embedding_cache.since(timer.cache_start),
        "ingestWallS": round(wall_s, 3),
        "consolidateWallS": round(sum(timer.samples["consolidate"]) / 1000, 3),
    }


def apply_selection(mode: LocalSelectionMode | None, packer_mode: str | None) -> None:
    """Set the gate and its packer mode for the local engine. None leaves a setting to the
    environment."""
    if mode is not None:
        get_memory_settings().memory_local_selection = mode
    if packer_mode is not None:
        get_memory_settings().memory_packer_mode = packer_mode


async def _run_local(
    benchmark: Benchmark,
    cases: Sequence[Case],
    dataset: str,
    *,
    consolidate: bool,
    selection: LocalSelectionMode | None,
    packer_mode: str | None,
) -> dict[str, Any]:
    use_local_engine_recall_defaults()
    async with local_memory():
        check_engine()
        apply_selection(selection, packer_mode)
        return await run_benchmark(
            benchmark, cases, local_transport, dataset=dataset, consolidate=consolidate
        )


def build_parser(benchmark: Benchmark) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"python -m memtrunk_benchmarks.{benchmark.name}")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true", help="built-in deterministic mini dataset")
    source.add_argument("--dataset", type=Path, help="path to the public dataset JSON file")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--consolidate",
        action="store_true",
        help="wait on consolidation after each session and measure the consolidated corpus",
    )
    parser.add_argument(
        "--selection",
        choices=("on", "off"),
        help="set the gate of the local engine (default: the environment decides)",
    )
    parser.add_argument(
        "--packer-mode",
        choices=("score", "density"),
        help="the order in which the local gate hands its rows to the block packer. Required "
        "with --selection on and refused otherwise. A run before memtrunk-memory 0.28.0 packed "
        "in score order",
    )
    return parser


GATE_NEEDS_EMBEDDER: Final = (
    "refused: the gate needs the local embedding model. This run has no embedder "
    "(--smoke runs offline), so --selection on would not run the gate. "
    "Run with --selection off or set MEMORY_EMBEDDING_PROVIDER=local."
)


def run(benchmark: Benchmark, args: argparse.Namespace) -> int:
    cases = benchmark.smoke() if args.smoke else benchmark.load(args.dataset)
    try:
        with tempfile.TemporaryDirectory(prefix="memtrunk-bench-") as state:
            isolated_environment(Path(state), offline=args.smoke)
            if args.selection == "on" and os.environ.get("MEMORY_EMBEDDING_PROVIDER") == "none":
                print(GATE_NEEDS_EMBEDDER, file=sys.stderr)
                return 2
            report = asyncio.run(
                _run_local(
                    benchmark,
                    cases,
                    "smoke" if args.smoke else args.dataset.name,
                    consolidate=args.consolidate,
                    selection=args.selection,
                    packer_mode=args.packer_mode,
                )
            )
    except StoreError as refusal:
        print(f"error: {refusal}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2) if args.json else format_report(report, benchmark.group_key))
    return 0
