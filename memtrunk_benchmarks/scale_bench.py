"""Recall latency against corpus size, through the public MemTrunk MCP tools.

    python -m memtrunk_benchmarks.scale_bench --smoke [--json]
    python -m memtrunk_benchmarks.scale_bench --sizes 1000,10000,50000 --out result.json
    python -m memtrunk_benchmarks.scale_bench --sizes 1000,10000 --reranker on --out result.json
    MEMORY_DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/db \\
        python -m memtrunk_benchmarks.scale_bench --database postgresql --sizes 1000 --out r.json

A seeded synthetic corpus of one user is built through ``memory_remember``. Each size reuses the
smaller corpus, so a ladder never embeds the same text twice. Sequential probes then call
``memory_recall`` over the in-process transport, the same entry point as ``locomo_bench``. The
timer around each call covers the whole call: query embedding, retrieval, fusion and, in the
``--reranker on`` arm, the rerank.

Two probe classes ask about one known target memory each. A ``keyed`` question names the person
and the system of its target, so lexical search alone can find it. A ``paraphrase`` question
describes its target with other words and shares no content word with it, so only the dense leg
can find it. Distractors share the vocabulary of each class. ``recall_any@5`` is the share of
probes with the target in the top five. Neither class is a quality benchmark.

The reranker is an explicit arm. ``--reranker off`` (default) and ``--reranker on`` each set the
reranker provider themselves and run in their own process. ``--smoke`` replaces the embedder and
reranker with deterministic in-process stubs, so it runs offline and its timings mean nothing.
A real run needs ``MEMORY_EMBEDDER_URL`` and never makes an LLM call.

Recall fails open: a failed embed or rerank gives a faster, worse answer and no error. Each call
is therefore checked with the package's own per-call stage collector, and each build slice is
checked for rows without a vector. A violation stops the run.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Final, Literal

import httpx
from asyncpg.exceptions import InvalidCatalogNameError, PostgresError
from sqlalchemy import inspect, make_url, text
from sqlalchemy.exc import ArgumentError, DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine

from memtrunk_memory.hooks_cli import local_memory, local_transport
from memtrunk_memory.shared.recall_timing import (
    GATHER_WALL,
    SEQUENTIAL_STAGES,
    STAGES,
    RecallStageTimings,
    collect_stages,
)

from . import _common
from ._common import HIT_K, PROJECT, RECALL_K, McpClient, percentile

Database = Literal["sqlite", "postgresql"]
Kind = Literal["keyed", "paraphrase", "decoy"]

SMOKE_SIZES: Final = (40, 80)
SMOKE_KEYED: Final = 10
SMOKE_PARAPHRASE: Final = 3
DEFAULT_KEYED: Final = 200
DEFAULT_PARAPHRASE: Final = 60
MAX_PARAPHRASE: Final = 200
DECOYS_PER_TARGET: Final = 3
DEFAULT_SEED: Final = 7
WARMUP_PROBES: Final = 3
SESSION_SIZE: Final = 25
PROGRESS_EVERY: Final = 1000
RERANK_RAN_MS: Final = 10.0
STUB_MODEL: Final = "deterministic-stub"
MEASURED_FIELDS: Final = frozenset(
    {
        "build_seconds",
        "db_size_bytes",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "mean_ms",
        "stages_ms",
        "other_ms",
    }
)
_LOCAL_HOSTS: Final = frozenset({"localhost", "127.0.0.1", "::1"})
_HTTP_TIMEOUT_SEC: Final = 30.0
_LOAD_WAIT_LIMIT_SEC: Final = 120.0

_FIRST: Final = (
    "Marek Livia Tomas Ines Anton Selma Jorin Petra Oskar Wanda Daven Mirela Kasper Neve Teodor "
    "Alma Bruno Cedra Emil Freya"
).split()
_LAST: Final = (
    "Valdis Okoro Brandt Castell Dunmore Eskild Farrow Garrity Halvard Iversen Jessop Kovacs "
    "Lindqvist Marlow Nyberg Ostrow Prescott Quill Rasmus Sorrel"
).split()
_ADJECTIVES: Final = (
    "billing audit search payment inventory ingest session export report notification onboarding "
    "metrics catalog shipping identity"
).split()
_NOUNS: Final = (
    "service gateway scheduler worker indexer dashboard cache pipeline exporter validator router "
    "collector planner broker monitor uploader resolver syncer archive importer"
).split()
_TAILS: Final = (
    "during the quarterly review",
    "after the last incident",
    "in the previous sprint",
    "before the code freeze",
    "following the security audit",
    "as part of the cleanup",
    "during planning",
    "after a long discussion",
    "ahead of the launch",
    "at the request of support",
)
_MONTHS: Final = (
    "January February March April May June July August September October November December"
).split()
_VERSIONS: Final = tuple(
    f"{major}.{minor}.{patch}"
    for major in (1, 2, 3, 4)
    for minor in range(0, 20, 3)
    for patch in (0, 2, 5)
)
CAPACITY: Final = len(_FIRST) * len(_LAST) * len(_ADJECTIVES) * len(_NOUNS)


@dataclass(frozen=True, slots=True)
class _Action:
    statement: str
    question: str
    values: Sequence[str]


_ACTIONS: Final = (
    _Action(
        "{who} moved the {system} to the {value} cluster {tail}.",
        "Which cluster did {who} put the {system} on?",
        "Linden Harbor Granite Meadow Copper Willow Falcon Juniper Onyx Saffron Tundra Zephyr "
        "Cobalt Ember Lagoon Mistral".split(),
    ),
    _Action(
        "{who} pinned the {system} to release {value} {tail}.",
        "What release is the {system} locked at, according to {who}?",
        _VERSIONS,
    ),
    _Action(
        "{who} chose {value} as the datastore for the {system} {tail}.",
        "Which datastore backs the {system}, as decided by {who}?",
        "Postgres SQLite Redis DynamoDB Cassandra MongoDB ClickHouse Elasticsearch".split(),
    ),
    _Action(
        "{who} handed ownership of the {system} to the {value} team {tail}.",
        "Which team took over the {system} from {who}?",
        "Platform Payments Growth Core Data Security Mobile Infra".split(),
    ),
    _Action(
        "{who} set the {system} timeout to {value} seconds {tail}.",
        "How long is the request limit that {who} configured for the {system}?",
        "5 10 15 20 30 45 60 90 120 300".split(),
    ),
    _Action(
        "{who} wrote the runbook for the {system} in {value} {tail}.",
        "Where did {who} document the on-call steps for the {system}?",
        ("Notion", "Confluence", "the team wiki", "a README file", "Google Docs", "the repo docs"),
    ),
    _Action(
        "{who} scheduled the {system} migration for {value} {tail}.",
        "When is the {system} upgrade planned by {who}?",
        tuple(
            f"the {week} week of {month}"
            for week in ("first", "second", "third", "last")
            for month in _MONTHS
        ),
    ),
    _Action(
        "{who} benchmarked the {system} at {value} requests per second {tail}.",
        "What throughput did {who} measure for the {system}?",
        tuple(str(rate) for rate in range(150, 3000, 150)),
    ),
    _Action(
        "{who} deployed the {system} to the {value} region {tail}.",
        "Which region is the {system} running in after {who} rolled it out?",
        "eu-west eu-north us-east us-west ap-south ap-east sa-east af-south".split(),
    ),
    _Action(
        "{who} replaced the {value} library inside the {system} {tail}.",
        "Which dependency did {who} swap out of the {system}?",
        "yaml-parser http-client retry-helper json-encoder metrics-agent log-shipper cron-runner "
        "queue-driver".split(),
    ),
    _Action(
        "{who} reported a {value} bug in the {system} {tail}.",
        "What kind of defect did {who} find in the {system}?",
        (
            "memory leak",
            "race condition",
            "off-by-one",
            "timezone",
            "encoding",
            "deadlock",
            "rounding",
        ),
    ),
)


_COMPONENTS: Final = (
    ("login page", "sign-in screen"),
    ("invoice exporter", "bill generator"),
    ("mobile app", "phone client"),
    ("search index", "lookup catalog"),
    ("image uploader", "photo transfer tool"),
    ("email sender", "mail dispatcher"),
    ("report builder", "summary compiler"),
    ("payment gateway", "checkout processor"),
    ("user database", "customer datastore"),
    ("build server", "compile machine"),
    ("chat widget", "messaging panel"),
    ("backup script", "archive routine"),
)
_FAILURES: Final = (
    ("crashes", "falls over"),
    ("runs out of memory", "exhausts its RAM"),
    ("returns stale data", "serves outdated results"),
    ("hangs", "locks solid"),
    ("drops requests", "loses calls"),
    ("throws timeouts", "abandons the wait"),
    ("duplicates records", "repeats entries"),
    ("corrupts files", "damages documents"),
    ("leaks connections", "strands sockets"),
    ("gets very slow", "becomes sluggish"),
    ("refuses valid input", "declines correct entries"),
    ("restarts itself", "reboots unexpectedly"),
)
_TRIGGERS: Final = (
    ("after the nightly deploy", "following the evening release"),
    ("under heavy traffic", "when load spikes"),
    ("when the disk fills up", "once storage is exhausted"),
    ("after a certificate renewal", "following a key refresh"),
    ("during daylight saving changes", "around the clock shift"),
    ("on large uploads", "with oversized transfers"),
    ("after a config change", "once a setting is edited"),
    ("when the cache is cold", "with an empty buffer layer"),
    ("during the monthly cleanup", "throughout the periodic purge"),
    ("after a library upgrade", "following a dependency bump"),
    ("when two users edit at once", "if several people save together"),
    ("on the first day of the month", "as a new billing cycle begins"),
)
_LEXICONS: Final = (_COMPONENTS, _FAILURES, _TRIGGERS)


class BenchmarkError(Exception):
    """A refused or failed run whose message is safe to print: it never holds a secret."""


@dataclass(frozen=True, slots=True)
class Fact:
    index: int
    kind: Kind
    key: tuple[str, ...]
    value: str
    memory: str
    query: str | None


@dataclass(frozen=True, slots=True)
class Corpus:
    seed: int
    order: Sequence[int]
    special: dict[int, Fact]
    keyed_probes: tuple[Fact, ...]
    paraphrase_probes: tuple[Fact, ...]
    warmups: tuple[Fact, ...]

    def memory(self, index: int) -> Fact:
        return (
            special
            if (special := self.special.get(index))
            else fact_at(self.seed, self.order, index)
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    sizes: tuple[int, ...]
    keyed_probes: int
    paraphrase_probes: int
    seed: int
    reranker: bool
    database: Database
    smoke: bool
    lexical_only: bool = False
    allow_nonempty: bool = False
    postgres_url: str | None = None


@dataclass(frozen=True, slots=True)
class Store:
    """What the run asks of its database, apart from the memory tools."""

    vector_counts: Callable[[], Awaitable[tuple[int, int]]]
    analyze: Callable[[], Awaitable[bool]]
    size_bytes: Callable[[], Awaitable[int]]


@dataclass(frozen=True, slots=True)
class EmbedderService:
    url: str
    headers: dict[str, str]
    embedding_model: str
    reranker_model: str | None
    version: str | None


@dataclass(frozen=True, slots=True)
class Sample:
    kind: Kind
    latency_ms: float
    hit: bool
    stages: dict[str, float]


def pair_order(seed: int) -> list[int]:
    """The seeded order in which (person, system) pairs become keyed memories."""
    order = list(range(CAPACITY))
    random.Random(f"{seed}:order").shuffle(order)
    return order


def fact_at(seed: int, order: Sequence[int], index: int) -> Fact:
    """Keyed memory *index* and the question that asks about it. The question shares the person
    and the system with the memory and none of its verb or value."""
    rng = random.Random(f"{seed}:fact:{index}")
    person, system = divmod(order[index], len(_ADJECTIVES) * len(_NOUNS))
    first, last = divmod(person, len(_LAST))
    adjective, noun = divmod(system, len(_NOUNS))
    who, name = f"{_FIRST[first]} {_LAST[last]}", f"{_ADJECTIVES[adjective]} {_NOUNS[noun]}"
    action, tail = rng.choice(_ACTIONS), rng.choice(_TAILS)
    value = rng.choice(action.values)
    return Fact(
        index=index,
        kind="keyed",
        key=(who, name),
        value=value,
        memory=action.statement.format(who=who, system=name, value=value, tail=tail),
        query=action.question.format(who=who, system=name),
    )


def combo_fact(index: int, kind: Kind, combo: Sequence[int]) -> Fact:
    """A paraphrase target or decoy. The memory uses the first form of each concept and the
    question the second, so the two share no content word."""
    forms = [lexicon[slot] for lexicon, slot in zip(_LEXICONS, combo, strict=True)]
    memory = "The {} {} {}.".format(*(form[0] for form in forms))
    question = "What goes wrong with the {} that {} {}?".format(*(form[1] for form in forms))
    return Fact(
        index=index,
        kind=kind,
        key=tuple(form[0] for form in forms),
        value="",
        memory=memory,
        query=question if kind == "paraphrase" else None,
    )


def smallest_size_needed(keyed: int, paraphrase: int) -> int:
    return paraphrase * (1 + DECOYS_PER_TARGET) + keyed + WARMUP_PROBES


def build_corpus(seed: int, smallest: int, keyed: int, paraphrase: int) -> Corpus:
    """Place every probe target, decoy and warm-up inside the smallest corpus, so each size holds
    them. Each decoy differs from a paraphrase target in one concept, so it shares most of its
    vocabulary and no full match."""
    if smallest < smallest_size_needed(keyed, paraphrase):
        raise BenchmarkError(
            f"the smallest size {smallest} cannot hold {keyed} keyed probes, {paraphrase} "
            f"paraphrase probes with their decoys and {WARMUP_PROBES} warm-ups"
        )
    rng = random.Random(f"{seed}:layout")
    slots = rng.sample(range(smallest), smallest_size_needed(keyed, paraphrase))
    combos = list(itertools.product(*(range(len(lexicon)) for lexicon in _LEXICONS)))
    rng.shuffle(combos)
    targets = combos[:paraphrase]
    used = set(targets)
    special = {
        slots[i]: combo_fact(slots[i], "paraphrase", combo) for i, combo in enumerate(targets)
    }
    cursor = paraphrase
    for combo in targets:
        for slot in range(DECOYS_PER_TARGET):
            while (
                candidate := (
                    *combo[:slot],
                    rng.randrange(len(_LEXICONS[slot])),
                    *combo[slot + 1 :],
                )
            ) in used:
                pass
            used.add(candidate)
            special[slots[cursor]] = combo_fact(slots[cursor], "decoy", candidate)
            cursor += 1
    order = pair_order(seed)
    keyed_facts = tuple(fact_at(seed, order, i) for i in slots[cursor : cursor + keyed])
    warmups = tuple(fact_at(seed, order, i) for i in slots[cursor + keyed :])
    return Corpus(
        seed=seed,
        order=order,
        special=special,
        keyed_probes=keyed_facts,
        paraphrase_probes=tuple(special[slots[i]] for i in range(paraphrase)),
        warmups=warmups,
    )


def require_local_postgres(url: str) -> None:
    """Refuse a database that is not on this machine; the message never echoes the URL. A host
    matches by exact, lower-case spelling, so write ``localhost`` and not ``LOCALHOST``."""
    try:
        parsed = make_url(url)
    except (ArgumentError, ValueError):
        raise BenchmarkError("MEMORY_DATABASE_URL is not a valid database URL") from None
    if parsed.get_backend_name() != "postgresql":
        raise BenchmarkError("--database postgresql needs a PostgreSQL URL in MEMORY_DATABASE_URL")
    if parsed.drivername != "postgresql+asyncpg":
        raise BenchmarkError(
            f"MEMORY_DATABASE_URL must use the postgresql+asyncpg scheme, not {parsed.drivername}"
        )
    if "hostaddr" in parsed.query:
        raise BenchmarkError("refusing the hostaddr option: it can name a host that is not local")
    queried = parsed.query.get("host", ())
    for host in filter(None, [parsed.host, *([queried] if isinstance(queried, str) else queried)]):
        if "," in host:
            raise BenchmarkError(f"refusing database host {host!r}: a list of hosts is not allowed")
        if host not in _LOCAL_HOSTS and not host.startswith("/"):
            raise BenchmarkError(
                f"refusing database host {host!r}: the scale benchmark runs only against a local "
                "database (localhost, 127.0.0.1, ::1 or a Unix socket)"
            )


def _health_after_load(url: str) -> dict[str, Any]:
    """The health answer once no model load is pending. Each probe can start the next try, so a
    failed load can still recover."""
    deadline, waiting = time.monotonic() + _LOAD_WAIT_LIMIT_SEC, False
    while True:
        health = httpx.get(f"{url}/healthz", timeout=_HTTP_TIMEOUT_SEC).json()
        state = health.get("embedderState")
        if health.get("embedder") or state not in ("loading", "failed"):
            return health
        if time.monotonic() >= deadline:
            raise BenchmarkError(
                f"the embedder service loaded no embedding model in {_LOAD_WAIT_LIMIT_SEC:.0f} s, "
                f"last state: {state}"
            )
        if not waiting:
            print("scale_bench: waiting for the embedder service to load", file=sys.stderr)
            waiting = True
        time.sleep(1.0)


def check_embedder_service(*, reranker: bool) -> EmbedderService:
    """Fail loudly when the embedder, or in the ``on`` arm the reranker, cannot be reached before
    the run starts. The per-call checks then prove that each recall used them."""
    if not (url := os.environ.get("MEMORY_EMBEDDER_URL", "").rstrip("/")):
        raise BenchmarkError(
            "MEMORY_EMBEDDER_URL is not set. A real run needs the embedder service"
            + (" and its reranker, which --reranker on measures" if reranker else "")
            + ". Use --smoke for the offline stub run."
        )
    token = os.environ.get("MEMORY_EMBEDDER_AUTH_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        if reranker:
            rerank = httpx.post(
                f"{url}/rerank",
                json={"query": "probe", "documents": ["probe"]},
                headers=headers,
                timeout=_HTTP_TIMEOUT_SEC,
            )
            if rerank.status_code != 200:
                raise BenchmarkError(
                    f"--reranker on needs a reranker: the embedder service answered /rerank "
                    f"with HTTP {rerank.status_code}. Start the embedder with "
                    "MEMORY_RERANKER_PROVIDER=onnx."
                )
        health = _health_after_load(url)
    except (httpx.HTTPError, ValueError) as exc:
        what = "reranker" if reranker else "embedder service"
        raise BenchmarkError(
            f"cannot reach the {what} at MEMORY_EMBEDDER_URL ({type(exc).__name__})"
        ) from None
    if not health.get("embedder"):
        raise BenchmarkError("the embedder service reports no embedding model loaded")
    return EmbedderService(
        url=url,
        headers=headers,
        embedding_model=str(health["model"]),
        reranker_model=(health.get("rerankerModel") or "unknown") if reranker else None,
        version=health.get("version"),
    )


def _package_versions() -> dict[str, str]:
    found = {}
    for name in ("memtrunk", "memtrunk-memory", "memtrunk-embedder"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def _latency(values: Sequence[float]) -> dict[str, float]:
    return {
        "p50_ms": round(percentile(values, 50), 2),
        "p95_ms": round(percentile(values, 95), 2),
        "p99_ms": round(percentile(values, 99), 2),
        "mean_ms": round(sum(values) / len(values), 2),
    }


def _class_stats(samples: Sequence[Sample]) -> dict[str, Any]:
    return {
        "probes": len(samples),
        "recall_any@5": round(sum(s.hit for s in samples) / len(samples), 4),
        **_latency([s.latency_ms for s in samples]),
    }


def _stage_stats(samples: Sequence[Sample]) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Per-stage p50 and mean, and ``other_ms``: the timer total minus the stages that run one
    after another (``gather_wall`` and the sequential stages). The concurrent stages (lexical,
    query embed, dense search) happen inside ``gather_wall`` and are never added again."""
    stages = {
        name: {"p50": round(percentile(values, 50), 2), "mean": round(sum(values) / len(values), 2)}
        for name in STAGES
        if (values := [s.stages.get(name, 0.0) for s in samples]) and any(values)
    }
    other = [
        s.latency_ms
        - s.stages.get(GATHER_WALL, 0.0)
        - sum(s.stages.get(n, 0.0) for n in SEQUENTIAL_STAGES)
        for s in samples
    ]
    return stages, {
        "p50": round(percentile(other, 50), 2),
        "mean": round(sum(other) / len(other), 2),
    }


async def _remember(client: McpClient, fact: Fact) -> int:
    result = await client.tool(
        "memory_remember",
        {
            "content": fact.memory,
            "project": PROJECT,
            "kind": "semantic",
            "session_id": f"scale-{fact.index // SESSION_SIZE}",
        },
    )
    if result["isError"]:
        raise BenchmarkError(f"memory_remember failed for memory {fact.index}")
    (memory_id,) = result["structuredContent"]["remembered_ids"]
    return memory_id


async def _recall(
    client: McpClient, query: str
) -> tuple[float, list[dict[str, Any]], RecallStageTimings]:
    """One timed ``memory_recall``. The collector is the one recall opens itself on every call, so
    reading it adds no work inside the timer."""
    with collect_stages() as timings:
        started = time.perf_counter()
        result = await client.tool(
            "memory_recall", {"query": query, "project": PROJECT, "k": RECALL_K}
        )
        latency_ms = (time.perf_counter() - started) * 1000
    if result["isError"]:
        raise BenchmarkError("memory_recall returned an error")
    return latency_ms, result["structuredContent"]["items"], timings


def check_call(timings: RecallStageTimings, plan: Plan) -> None:
    """Prove from this call's own stage record that it ran the arm that was asked for. Recall
    fails open, so a lost embed or rerank would otherwise read as a fast result. Only the rerank
    check on duration is skipped where no real reranker can run: the stub reranker of
    ``--smoke`` takes no time, and ``--lexical-only`` has no reranker and no embedder service."""
    if timings.dense_skipped and not plan.lexical_only:
        raise BenchmarkError(
            "the dense leg was skipped for a recall because the query embedding failed. "
            "The result would be lexical only."
        )
    if timings.rerank_failed:
        raise BenchmarkError("the rerank failed for a recall and the call returned the fused order")
    if plan.smoke or plan.lexical_only:
        return
    rerank_ms = timings.durations.get("rerank", 0.0)
    if plan.reranker and rerank_ms < RERANK_RAN_MS:
        raise BenchmarkError(
            f"--reranker on, but a recall spent {rerank_ms:.1f} ms in the rerank stage, so the "
            "reranker did not run"
        )
    if not plan.reranker and rerank_ms >= RERANK_RAN_MS:
        raise BenchmarkError(
            f"--reranker off, but a recall spent {rerank_ms:.1f} ms in the rerank stage. A "
            f"pass-through takes well under {RERANK_RAN_MS:.0f} ms on a quiet host. A loaded host, "
            "or a reranker that is in fact on, can cause this."
        )


async def _measure(
    plan: Plan, corpus: Corpus, client: McpClient, store: Store
) -> list[dict[str, Any]]:
    probes = [
        probe
        for pair in itertools.zip_longest(corpus.keyed_probes, corpus.paraphrase_probes)
        for probe in pair
        if probe
    ]
    index_by_memory_id: dict[int, int] = {}
    results, built, build_seconds = [], 0, 0.0
    for size in plan.sizes:
        started = time.perf_counter()
        for index in range(built, size):
            index_by_memory_id[await _remember(client, corpus.memory(index))] = index
            if (index + 1) % PROGRESS_EVERY == 0 or index + 1 == size:
                print(f"scale_bench: built {index + 1}/{size} memories", file=sys.stderr)
        build_seconds, built = build_seconds + time.perf_counter() - started, size
        rows, null_vectors = await store.vector_counts()
        if rows != size:
            raise BenchmarkError(f"the user holds {rows} memories after the build, not {size}")
        if null_vectors and not plan.lexical_only:
            raise BenchmarkError(
                f"{null_vectors} of {size} memories have no vector: the embedder failed during "
                "the build, and recall would search fewer rows than the size says"
            )
        analyzed = await store.analyze()
        for warmup in corpus.warmups:
            check_call((await _recall(client, warmup.query or ""))[2], plan)
        samples = []
        for probe in probes:
            latency_ms, items, timings = await _recall(client, probe.query or "")
            check_call(timings, plan)
            hit = any(index_by_memory_id.get(item["id"]) == probe.index for item in items[:HIT_K])
            samples.append(Sample(probe.kind, latency_ms, hit, dict(timings.durations)))
        stages, other = _stage_stats(samples)
        results.append(
            {
                "size": size,
                "probes": len(samples),
                "build_seconds": round(build_seconds, 2),
                "db_size_bytes": await store.size_bytes(),
                "null_vectors": None if plan.lexical_only else null_vectors,
                "analyzed": analyzed,
                **_class_stats(samples),
                "classes": {
                    kind: _class_stats([s for s in samples if s.kind == kind])
                    for kind in ("keyed", "paraphrase")
                },
                "stages_ms": stages,
                "other_ms": other,
            }
        )
        print(f"scale_bench: measured {len(samples)} probes at {size} memories", file=sys.stderr)
    return results


def _configure(plan: Plan, state: Path) -> None:
    """Pin the database URLs, the config folder and the two provider settings, so neither the
    package defaults nor the environment decide the arm. Every other ``MEMORY_*`` variable still
    applies and the result does not record it. The README of memtrunk_benchmarks lists the ones that change recall."""
    _common.isolated_environment(state, offline=False)
    if plan.postgres_url:
        os.environ |= {
            "MEMORY_DATABASE_URL": plan.postgres_url,
            "MEMORY_DATABASE_DIRECT_URL": plan.postgres_url,
        }
    stub = "fake" if plan.smoke else "remote"
    os.environ |= {
        "MEMORY_EMBEDDING_PROVIDER": "none" if plan.lexical_only else stub,
        "MEMORY_RERANKER_PROVIDER": stub if plan.reranker else "none",
    }


def _migrate_postgres() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "memtrunk_memory", "db", "upgrade"], capture_output=True, text=True
    )
    if done.returncode:
        raise BenchmarkError(f"memtrunk db upgrade failed:\n{done.stderr.strip()[-600:]}")


async def refuse_nonempty(plan: Plan) -> None:
    """Stop before any schema change when the database already holds memories. A database or a
    table that does not exist yet counts as empty."""
    assert plan.postgres_url
    engine = create_async_engine(plan.postgres_url)
    try:
        async with engine.connect() as connection:
            if not await connection.run_sync(lambda c: inspect(c).has_table("session_memory")):
                return
            held = (
                await connection.execute(text("select count(*) from session_memory"))
            ).scalar_one()
    except InvalidCatalogNameError:
        return
    except (DBAPIError, OSError, PostgresError) as exc:
        raise BenchmarkError(f"cannot read the database ({type(exc).__name__})") from None
    finally:
        await engine.dispose()
    if held and not plan.allow_nonempty:
        raise BenchmarkError(
            f"the database already holds {held} memories. Pass --allow-nonempty to benchmark "
            "beside them. The run never deletes a row it did not create."
        )


def _store(plan: Plan, state: Path, engine: Any, user_id: str) -> Store:
    async def vector_counts() -> tuple[int, int]:
        query = text(
            "select count(*), coalesce(sum(case when embedding is null then 1 else 0 end), 0) "
            'from session_memory where "userId" = :user'
        )
        async with engine.connect() as connection:
            rows, nulls = (await connection.execute(query, {"user": user_id})).one()
        return int(rows), int(nulls)

    async def analyze() -> bool:
        if plan.database != "postgresql":
            return False
        async with engine.begin() as connection:
            await connection.execute(text("analyze"))
        return True

    async def size_bytes() -> int:
        if plan.database == "sqlite":
            return sum(p.stat().st_size for p in state.glob("benchmark.db*") if p.is_file())
        async with engine.connect() as connection:
            return (
                await connection.execute(text("select pg_database_size(current_database())"))
            ).scalar_one()

    return Store(vector_counts, analyze, size_bytes)


async def _run(plan: Plan, state: Path, service: EmbedderService | None) -> dict[str, Any]:
    corpus = build_corpus(plan.seed, plan.sizes[0], plan.keyed_probes, plan.paraphrase_probes)
    user_id = f"scale-{plan.seed}-{uuid.uuid4().hex[:8]}"
    engine = create_async_engine(os.environ["MEMORY_DATABASE_URL"])
    try:
        async with local_memory():
            client = McpClient(local_transport(user_id))
            results = await _measure(plan, corpus, client, _store(plan, state, engine, user_id))
    finally:
        await engine.dispose()
    return {
        "benchmark": "scale_bench",
        "smoke": plan.smoke,
        "timings_meaningful": not plan.smoke,
        "seed": plan.seed,
        "sizes": list(plan.sizes),
        "probes": {"keyed": plan.keyed_probes, "paraphrase": plan.paraphrase_probes},
        "decoys_per_paraphrase_probe": DECOYS_PER_TARGET,
        "reranker": "on" if plan.reranker else "off",
        "lexical_only": plan.lexical_only,
        "database": plan.database,
        "embedding_model": None
        if plan.lexical_only
        else (service.embedding_model if service else STUB_MODEL),
        "reranker_model": (service.reranker_model if service else STUB_MODEL)
        if plan.reranker
        else None,
        "recall_k": RECALL_K,
        "packages": _package_versions()
        | ({"embedder-service": service.version} if service and service.version else {}),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "results": results,
    }


def format_table(report: dict[str, Any]) -> str:
    head = (
        f"scale_bench reranker={report['reranker']} database={report['database']} "
        f"embedding={report['embedding_model']} reranker_model={report['reranker_model']}"
    )
    notes = [] if report["timings_meaningful"] else ["smoke run: timings are not meaningful"]
    recall = [
        (
            "size",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "mean_ms",
            "any@5",
            "keyed@5",
            "para@5",
            "build_s",
            "db_MB",
        )
    ]
    recall += [
        (
            r["size"],
            f"{r['p50_ms']:.2f}",
            f"{r['p95_ms']:.2f}",
            f"{r['p99_ms']:.2f}",
            f"{r['mean_ms']:.2f}",
            f"{r['recall_any@5']:.3f}",
            f"{r['classes']['keyed']['recall_any@5']:.3f}",
            f"{r['classes']['paraphrase']['recall_any@5']:.3f}",
            f"{r['build_seconds']:.1f}",
            f"{r['db_size_bytes'] / 1e6:.1f}",
        )
        for r in report["results"]
    ]
    stages = [("size", "embed", "dense", "lexical", "rerank", "other")]
    for r in report["results"]:
        s = r["stages_ms"]
        dense = s.get("dense_parent", {}).get("p50", 0.0) + s.get("dense_chunk", {}).get("p50", 0.0)
        stages.append(
            (
                r["size"],
                f"{s.get('query_embed', {}).get('p50', 0.0):.2f}",
                f"{dense:.2f}",
                f"{s.get('lexical', {}).get('p50', 0.0):.2f}",
                f"{s.get('rerank', {}).get('p50', 0.0):.2f}",
                f"{r['other_ms']['p50']:.2f}",
            )
        )

    def grid(rows: list[tuple[Any, ...]]) -> list[str]:
        return [" ".join(f"{cell!s:>9}" for cell in row) for row in rows]

    legend = "stage p50 in ms: embed, dense and lexical run inside one concurrent block"
    return "\n".join([head, *notes, *grid(recall), "", legend, *grid(stages)])


def write_report(report: dict[str, Any], out: Path) -> None:
    """Write under a temporary name and rename, so a killed run never leaves a half result."""
    partial = out.with_name(f"{out.name}.partial")
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, out)


def _parse_sizes(raw: str) -> tuple[int, ...]:
    try:
        sizes = sorted({int(part) for part in raw.split(",")})
    except ValueError:
        raise BenchmarkError(
            "--sizes takes a comma list of whole numbers, for example 1000,10000"
        ) from None
    if not sizes or sizes[0] < 1 or sizes[-1] > CAPACITY:
        raise BenchmarkError(f"--sizes must be between 1 and {CAPACITY}")
    return tuple(sizes)


def _plan(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Plan:
    if not args.smoke and not (args.sizes and args.out):
        parser.error("--sizes and --out are required unless --smoke is set")
    if args.smoke and args.lexical_only:
        parser.error("--smoke and --lexical-only exclude each other")
    if args.lexical_only and args.reranker == "on":
        parser.error("--lexical-only has no reranker")
    if args.out and not args.out.resolve().parent.is_dir():
        raise BenchmarkError("the folder of --out does not exist")
    sizes = _parse_sizes(args.sizes or ",".join(map(str, SMOKE_SIZES)))
    keyed = args.probes if args.probes is not None else SMOKE_KEYED if args.smoke else DEFAULT_KEYED
    para = args.paraphrase_probes
    if para is None:
        para = SMOKE_PARAPHRASE if args.smoke else DEFAULT_PARAPHRASE
    if keyed < 1 or not 1 <= para <= MAX_PARAPHRASE:
        raise BenchmarkError(
            f"--probes must be at least 1 and --paraphrase-probes 1 to {MAX_PARAPHRASE}"
        )
    if sizes[0] < smallest_size_needed(keyed, para):
        raise BenchmarkError(
            f"the smallest size {sizes[0]} cannot hold {keyed} keyed probes, {para} paraphrase "
            f"probes with their decoys and {WARMUP_PROBES} warm-ups"
        )
    postgres_url = None
    if args.database == "postgresql":
        if args.smoke:
            raise BenchmarkError("--smoke runs on SQLite only")
        postgres_url = os.environ.get("MEMORY_DATABASE_URL", "")
        require_local_postgres(postgres_url)
    return Plan(
        sizes=sizes,
        keyed_probes=keyed,
        paraphrase_probes=para,
        seed=args.seed,
        reranker=args.reranker == "on",
        database=args.database,
        smoke=args.smoke,
        lexical_only=args.lexical_only,
        allow_nonempty=args.allow_nonempty,
        postgres_url=postgres_url,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m memtrunk_benchmarks.scale_bench")
    parser.add_argument("--smoke", action="store_true", help="offline run with deterministic stubs")
    parser.add_argument(
        "--lexical-only", action="store_true", help="no embedder: lexical search only"
    )
    parser.add_argument("--sizes", help="comma list of corpus sizes, for example 1000,10000,50000")
    parser.add_argument(
        "--probes", type=int, help=f"keyed probes per size (default {DEFAULT_KEYED})"
    )
    parser.add_argument(
        "--paraphrase-probes",
        type=int,
        help=f"paraphrase probes per size (default {DEFAULT_PARAPHRASE})",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--reranker", choices=("off", "on"), default="off")
    parser.add_argument("--database", choices=("sqlite", "postgresql"), default="sqlite")
    parser.add_argument(
        "--allow-nonempty", action="store_true", help="run beside existing memories"
    )
    parser.add_argument("--out", type=Path, help="write the JSON result here")
    parser.add_argument("--json", action="store_true", help="print the JSON instead of the table")
    args = parser.parse_args(argv)
    try:
        plan = _plan(args, parser)
        service = (
            None
            if plan.smoke or plan.lexical_only
            else check_embedder_service(reranker=plan.reranker)
        )
        if plan.database == "postgresql":
            asyncio.run(refuse_nonempty(plan))
        with tempfile.TemporaryDirectory(prefix="memtrunk-scale-") as state:
            _configure(plan, Path(state))
            if plan.database == "postgresql":
                _migrate_postgres()
            report = asyncio.run(_run(plan, Path(state), service))
    except BenchmarkError as exc:
        print(f"scale_bench: {exc}", file=sys.stderr)
        return 1
    if args.out:
        write_report(report, args.out)
    print(json.dumps(report, indent=2) if args.json else format_table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
