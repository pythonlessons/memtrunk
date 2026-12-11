"""End-to-end question answering on LongMemEval and LoCoMo through the public MemTrunk MCP tools.

    python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --smoke --out RUN_DIR
    python -m memtrunk_benchmarks.qa_bench --benchmark locomo --dataset locomo10.json --estimate
    python -m memtrunk_benchmarks.qa_bench --benchmark longmemeval --dataset longmemeval_s.json \\
        --out RUN_DIR --yes

Five stages run in order and each one appends JSONL rows to the run directory:

* ``ingest``: load each case into a local store (the same ingestion as the retrieval runners,
  which queues each session with ``memory_consolidate`` and does not wait on consolidation);
* ``recall``: one ``memory_recall`` for each question;
* ``read``: a reader model answers each question from the recalled memories;
* ``judge``: a judge model grades each answer against the gold answer;
* ``report``: the totals, the per-category numbers and the question counts, in ``summary.json``.

The reader and the judge are any OpenAI-compatible or Anthropic messages endpoint, set by
``MEMTRUNK_QA_*`` environment variables. ``--smoke`` replaces both with offline stand-ins and makes
no network call. ``--resume`` skips every complete row of an earlier run in the same directory.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import hmac
import json
import math
import os
import random
import secrets
import sys
import tempfile
import time
from collections import Counter
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from memtrunk_memory.hooks_cli import (
    collect_summarizer_calls,
    digest_sessions,
    enable_local_deep_memory,
    local_engine_max_k,
    local_memory,
    local_transport,
    set_local_memory_settings,
    use_local_engine_recall_defaults,
)

from . import (
    _common,
    _qa_arms,
    _qa_catalog,
    _qa_consolidate,
    _qa_cost,
    _qa_embedding_cache,
    _qa_guard,
    _qa_hook,
    _qa_judge,
    _qa_llm,
    _qa_preflight,
    _qa_render,
    _qa_reuse_run,
    _qa_selection,
    _qa_stages,
    _qa_store,
    locomo_bench,
    longmemeval_bench,
)

ASSUME_YES_ENV: Final = "MEMTRUNK_QA_ASSUME_YES"
SHELL_ENV: Final = "MEMTRUNK_QA_VIA_SHELL"
DEFAULT_STAGES: Final = ",".join(_qa_store.STAGES)
_VOLATILE: Final = frozenset(
    {"timing", "throughput", "preflight", "write_path", _qa_embedding_cache.KEY, _qa_reuse_run.KEY}
)
MAX_LOOKAHEAD: Final = 8
PREFLIGHT_NAME: Final = "preflight.json"
_EMBEDDER_URL_VARIABLES: Final = (
    "MEMORY_EMBEDDER_URL",
    "MEMORY_EMBEDDER_URL_2",
    "MEMORY_EMBEDDER_URL_3",
)
_URL_FIELD: Final = "memory.embedder_url_fingerprint"
_RECALL_SETTING_VARIABLES: Final = {
    "settings.injectionMaxChars": "MEMORY_INJECTION_MAX_CHARS",
    "settings.maxPerSession": "MEMORY_MAX_PER_SESSION",
    "settings.fusionRrfK": "MEMORY_FUSION_RRF_K",
    "settings.injectionMaxRowChars": "MEMORY_INJECTION_MAX_ROW_CHARS",
    "settings.injectionRowExcerpt": "MEMORY_INJECTION_ROW_EXCERPT",
    "settings.injectionRowCapExemptRows": "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS",
    "settings.selectionKeepFloor": "MEMORY_SELECTION_KEEP_FLOOR",
    "settings.packerMode": "--packer-mode",
}
MANIFEST_SCHEMA: Final = 5
ERRORS_NAME: Final = "errors"
# Do not publish resume.key with a run: with the key, a reader can confirm a guessed embedder URL
# against the fingerprint in manifest.json.
KEY_NAME: Final = "resume.key"
_KEY_BYTES: Final = 32


class RunRefused(Exception):
    """The run cannot start or continue. The message is safe to print."""


@dataclass(frozen=True, slots=True)
class Item:
    id: str
    case: str
    bucket: str
    question: str
    gold: str
    date: str | None
    evidence: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class Plan:
    cases: tuple[_common.Case, ...]
    items: tuple[Item, ...]
    excluded: int
    selection: Mapping[str, Any] = dataclasses.field(default_factory=dict)


class TokenCeilingReached(RunRefused):
    """The tokens that the replies reported passed --max-total-tokens. The rows so far are saved."""


@dataclass(slots=True)
class TokenBudget:
    """The tokens that the replies of the reader and the judge reported, against a ceiling."""

    ceiling: int | None
    spent: int = 0
    consolidated: bool = False

    @property
    def exhausted(self) -> bool:
        return self.ceiling is not None and self.spent >= self.ceiling

    def add(self, reply: _qa_llm.Reply) -> None:
        self.spent += reply.prompt_tokens + reply.completion_tokens + reply.discarded_tokens


@dataclass(frozen=True, slots=True)
class Spec:
    name: str
    bench: _common.Benchmark
    judge_prompt: Callable[[Item, str], str]
    parse: Callable[[str], bool | None]
    judge_output: _qa_cost.Range
    template_chars: int
    template_sha256: str
    accuracy_key: str
    labels: dict[str, str]
    bare_verdict: bool = False
    skips_adversarial: bool = False
    empty_gold: str = ""
    notes: tuple[str, ...] = ()
    check_bucket: Callable[[str], object] = lambda bucket: None


SPECS: Final = {
    "longmemeval": Spec(
        name="longmemeval",
        bench=longmemeval_bench.BENCHMARK,
        judge_prompt=lambda item, answer: _qa_judge.lme_prompt(
            item.bucket, item.question, item.gold, answer
        ),
        parse=_qa_judge.parse_lme_verdict,
        bare_verdict=True,
        judge_output=_qa_cost.Range(1, 10),
        template_chars=max(len(t) for t in _qa_judge.LME_TEMPLATES.values()),
        template_sha256=_qa_judge.text_sha256(json.dumps(_qa_judge.LME_TEMPLATES, sort_keys=True)),
        accuracy_key="accuracy",
        labels={"accuracy": _qa_judge.LME_LABEL},
        check_bucket=_qa_judge.lme_template_key,
    ),
    "locomo": Spec(
        name="locomo",
        bench=locomo_bench.BENCHMARK,
        judge_prompt=lambda item, answer: _qa_judge.mem0_prompt(item.question, item.gold, answer),
        parse=_qa_judge.parse_mem0_verdict,
        judge_output=_qa_cost.Range(10, 256),
        template_chars=len(_qa_judge.MEM0_ACCURACY_PROMPT),
        template_sha256=_qa_judge.text_sha256(_qa_judge.MEM0_ACCURACY_PROMPT),
        accuracy_key="llm_judge_accuracy",
        labels={"llm_judge_accuracy": _qa_judge.MEM0_LABEL, "token_f1": _qa_judge.F1_LABEL},
        skips_adversarial=True,
        empty_gold=_qa_judge.ADVERSARIAL_GOLD,
        notes=(
            "no JSON-mode request is sent",
            "an unparsed reply counts as wrong",
        ),
    ),
}


def say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _lme_extras(path: Path) -> dict[str, tuple[str | None, str]]:
    """The question date and the gold text of each LongMemEval question, by case user id.

    The retrieval loader keeps neither. The gold text of an unanswerable question is the
    explanation that the abstention template needs.
    """
    return {
        f"longmemeval-{entry['question_id']}": (entry.get("question_date"), str(entry["answer"]))
        for entry in json.loads(path.read_text(encoding="utf-8"))
    }


def load_plan(
    spec: Spec,
    *,
    smoke: bool,
    dataset: Path | None,
    include_adversarial: bool,
    limit: int | None,
    seed: int,
    sample_per_type: int | None = None,
    shard: tuple[int, int] | None = None,
) -> Plan:
    if smoke:
        cases, extras = spec.bench.smoke(), {}
    else:
        assert dataset is not None
        cases = spec.bench.load(dataset)
        extras = _lme_extras(dataset) if spec.name == "longmemeval" else {}
    items, excluded = [], 0
    for case in cases:
        for number, question in enumerate(case.questions):
            if question.abstain and spec.skips_adversarial and not include_adversarial:
                excluded += 1
                continue
            date, answer = extras.get(case.user_id, (None, question.answer))
            items.append(
                Item(
                    f"{case.user_id}#{number}",
                    case.user_id,
                    question.bucket,
                    question.text,
                    answer or spec.empty_gold,
                    date,
                    question.gold,
                )
            )
    available = Counter(item.bucket for item in items)
    if sample_per_type is not None:
        items = _stratified(items, sample_per_type, seed)
    elif limit is not None and limit < len(items):
        keep = sorted(random.Random(seed).sample(range(len(items)), limit))
        items = [items[i] for i in keep]
    for bucket in {item.bucket for item in items}:
        spec.check_bucket(bucket)
    rule = (
        "per-bucket"
        if sample_per_type is not None
        else "limit"
        if len(items) < sum(available.values())
        else "all"
    )
    if shard is not None:
        items = shard_items(items, *shard)
    needed = {item.case for item in items}
    chosen = Counter(item.bucket for item in items)
    selection = {
        "rule": rule,
        "per_bucket": sample_per_type,
        "seed": None if rule == "all" else seed,
        "available": sum(available.values()),
        "selected": len(items),
        "by_bucket": {name: [chosen[name], available[name]] for name in sorted(available)},
        "question_ids_sha256": question_ids_sha256(items),
    }
    return Plan(tuple(c for c in cases if c.user_id in needed), tuple(items), excluded, selection)


def question_ids_sha256(items: Sequence[Item]) -> str:
    return _qa_judge.text_sha256("\n".join(sorted(item.id for item in items)))


def shard_items(items: Sequence[Item], index: int, count: int) -> list[Item]:
    """The questions of shard *index* of *count* (1-based): the plan positions with position % count
    equal to index - 1. The shards are disjoint and together hold every question once.

    A shard splits the questions, so a case must hold one selected question: a case with more would
    be ingested by several shards."""
    if len({item.case for item in items}) != len(items):
        raise RunRefused(
            "--shard needs one selected question for each case: a case with several questions "
            "would be ingested by several shards (LoCoMo cases hold many)"
        )
    return [item for position, item in enumerate(items) if position % count == index - 1]


def _stratified(items: Sequence[Item], per_bucket: int, seed: int) -> list[Item]:
    """Up to *per_bucket* questions of each bucket, in dataset order.

    A question ranks by a hash of its id and the seed, so the choice does not depend on the order of
    the dataset, on the Python version or on the other buckets.
    """
    chosen: set[str] = set()
    for bucket in sorted({item.bucket for item in items}):
        members = sorted(
            (item for item in items if item.bucket == bucket),
            key=lambda item: _qa_judge.text_sha256(f"{seed}|{item.id}"),
        )
        chosen.update(item.id for item in members[:per_bucket])
    return [item for item in items if item.id in chosen]


def render_memories(memories: Sequence[Mapping[str, Any]]) -> tuple[list[str], int]:
    """The memory lines of the reader prompt and how many got a date from the session mapping.

    A raw turn already starts with its date and stays as it is. A digest or another row of a
    session gets the date of that session in front, or the first and the last date when the row
    covers several sessions. A row with no session has no date: it is a general fact.

    A row of a ``--ingest hook`` run carries its own ``ts`` and ``role``. It renders as the product
    renders a recalled row, and the lines are in timestamp order. No date comes from the mapping.
    """
    if memories and all("ts" in memory for memory in memories):
        return [_qa_hook.hook_line(m) for m in sorted(memories, key=lambda m: m["ts"])], 0
    lines, dated = [], 0
    for memory in memories:
        content, dates = memory["content"], memory.get("dates") or []
        if dates and not content.startswith(f"[{dates[0]}"):
            label = dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}"
            content, dated = f"[{label}] {content}", dated + 1
        lines.append(content)
    return lines, dated


def reader_prompt(
    item: Item,
    memories: Sequence[Mapping[str, Any]],
    prompt_name: str = _qa_llm.DEFAULT_READER_PROMPT,
) -> str:
    return _qa_llm.READER_PROMPTS[prompt_name].text.format(
        date_line=f"Question date: {item.date}\n" if item.date else "",
        question=item.question,
        memories="\n".join(render_memories(memories)[0]) or "(no memory was recalled)",
    )


def build_estimate(
    plan: Plan,
    spec: Spec,
    *,
    k: int,
    reader_max_tokens: int,
    consolidate: bool = False,
    hook: bool = False,
    judge_max_tokens: int | None = None,
    basis: _qa_cost.Basis = _qa_cost.Basis(),
    prompt_name: str = _qa_llm.DEFAULT_READER_PROMPT,
    render: str = _qa_render.DEFAULT_RENDER,
    max_chars: int | None = None,
) -> list[_qa_cost.StageEstimate]:
    product = render == "product"
    cap = basis.reader.tokens(_qa_render.ceiling_chars(max_chars)) if product else 0
    batch = _common._CAPTURE_BATCH
    sizes: dict[str, tuple[int, _qa_cost.Range]] = {}
    ingest_calls = 0
    for case in plan.cases:
        lengths = sorted(
            basis.reader.tokens(len(f"[{s.when}] {t.speaker}: {t.text}"))
            for s in case.sessions
            for t in s.turns
        )
        high = math.ceil(_common.percentile(lengths, 95))
        count = min(k, len(lengths))
        line = _qa_cost.Range(
            math.ceil(_common.percentile(lengths, 25)),
            max(high, _qa_cost.DIGEST_OUTPUT[1]) if consolidate else high,
        )
        sizes[case.user_id] = (
            (1, _qa_cost.Range(min(count * line.low, cap), min(count * line.high, cap)))
            if product
            else (count, line)
        )
        ingest_calls += sum(
            -(-len(s.turns) // batch) + (0 if hook else len(s.turns)) + 1 for s in case.sessions
        )
    questions = [
        _qa_cost.QuestionSize(
            len(item.question),
            len(item.gold),
            _qa_render.date_chars(item.date)
            if product
            else len(item.date or "") + len("Question date: \n") * bool(item.date),
            *sizes[item.case],
        )
        for item in plan.items
    ]
    stages = _qa_cost.estimate(
        ingest_calls=ingest_calls,
        questions=questions,
        reader_template_chars=_qa_render.template_chars()
        if product
        else len(_qa_llm.READER_PROMPTS[prompt_name].text),
        judge_template_chars=spec.template_chars,
        reader_max_tokens=reader_max_tokens,
        judge_output=spec.judge_output,
        judge_max_tokens=judge_max_tokens,
        basis=basis,
    )
    if not consolidate:
        return stages
    sessions = [
        _qa_cost.SessionSize(
            sum(len(f"[{s.when}] {t.speaker}: {t.text}") + 1 for t in s.turns), len(s.turns)
        )
        for case in plan.cases
        for s in case.sessions
    ]
    digests = _qa_cost.consolidation(sessions, cases=len(plan.cases), basis=basis)
    return [stages[0], *digests, *stages[1:]]


def _ingest_load(
    plan: Plan, estimate: Sequence[_qa_cost.StageEstimate], *, consolidate: bool, hook: bool = False
) -> dict[str, float | int] | None:
    """The embed and pace lower bounds of the ingest stage, or None when the run skips it."""
    if not any(item.stage == "ingest" for item in estimate):
        return None
    turns = sum(len(session.turns) for case in plan.cases for session in case.sessions)
    digests = sum(item.llm_calls for item in estimate if item.stage == "ingest:digest")
    return _qa_cost.ingest_load(turns, digests, consolidate=consolidate, hook=hook)


def _restricted(plan: Plan, cases: Collection[str]) -> Plan:
    return dataclasses.replace(
        plan,
        cases=tuple(case for case in plan.cases if case.user_id in cases),
        items=tuple(item for item in plan.items if item.case in cases),
    )


def _stage_estimate(
    args: argparse.Namespace,
    spec: Spec,
    plan: Plan,
    stages: Collection[str],
    *,
    k: int,
    basis: _qa_cost.Basis,
    build: Collection[str] | None = None,
) -> list[_qa_cost.StageEstimate]:
    """The estimate of *stages*. With *build*, the ingest stages count only those cases.

    The read and judge stages still count every question, because loaded cases are read too."""
    reader_limit, judge_limit = limits(args)

    def of(subset: Plan) -> list[_qa_cost.StageEstimate]:
        return [
            e
            for e in build_estimate(
                subset,
                spec,
                k=k,
                reader_max_tokens=reader_limit,
                consolidate=args.consolidate,
                hook=args.ingest == "hook",
                judge_max_tokens=judge_limit,
                basis=basis,
                prompt_name=args.reader_prompt,
                render=args.render,
                max_chars=args.max_chars,
            )
            if e.stage.split(":")[0] in stages
        ]

    def ingest(item: _qa_cost.StageEstimate) -> bool:
        return item.stage.split(":")[0] == "ingest"

    full = of(plan)
    if build is None:
        return full
    rest = of(_restricted(plan, build)) if build else []
    return [*filter(ingest, rest), *(e for e in full if not ingest(e))]


def _summarizer_usd(
    args: argparse.Namespace, spec: Spec, plan: Plan, basis: _qa_cost.Basis, cases: Collection[str]
) -> list[float] | None:
    """The estimated summarizer cost of building *cases*, or None while the price is unknown."""
    if not args.consolidate:
        return [0.0, 0.0]
    estimate = _stage_estimate(
        args,
        spec,
        _restricted(plan, cases),
        ["ingest"],
        k=_qa_selection.estimate_k(args.k),
        basis=basis,
    )
    prices = _prices(args.price_in, args.price_out)
    return _qa_cost.as_dict(estimate, prices, None, basis)["cost_by_role"].get(
        "summarizer", [0.0, 0.0]
    )


def _reuse_wanted(args: argparse.Namespace, plan: Plan, stages: Collection[str]) -> bool:
    """True when the run builds cases from scratch, so finished stores can matter."""
    return args.from_run is None and "ingest" in stages and bool(plan.cases)


def _reuse_stores(
    args: argparse.Namespace, plan: Plan, stages: Collection[str]
) -> tuple[Path, _qa_catalog.Catalog] | None:
    """The stores directory and its catalog, or None when reuse has nothing to look at."""
    if not _reuse_wanted(args, plan, stages):
        return None
    stores = _qa_catalog.resolve_stores_dir(args.stores_dir)
    return (stores, catalog) if (catalog := _qa_reuse_run.open_catalog(stores)) else None


def _reuse_decided(out: Path | None) -> bool:
    """True when the run directory already decided about reuse in an earlier launch.

    The decision is a stored ``reuse`` block, or ingest rows that a run without reuse wrote. A
    launcher passes --resume on every stage, so --resume does not tell a first launch from a later
    one."""
    if out is None:
        return False
    try:
        if _qa_reuse_run.KEY in json.loads((out / "manifest.json").read_text(encoding="utf-8")):
            return True
        return (out / "ingest.jsonl").stat().st_size > 0
    except (OSError, ValueError):
        return False


def _dataset_entry(args: argparse.Namespace, plan: Plan) -> dict[str, str]:
    if args.dataset is None:
        listing = [[i.id, i.question, i.gold, i.date] for i in plan.items]
        return {"name": "smoke", "sha256": _qa_judge.text_sha256(json.dumps(listing))}
    with open(args.dataset, "rb") as handle:
        return {
            "name": args.dataset.name,
            "sha256": hashlib.file_digest(handle, "sha256").hexdigest(),
        }


def _embedder_urls(env: Mapping[str, str]) -> list[str]:
    """The three embedder URL values in a fixed order, each without white space or trailing slashes."""
    return [env.get(name, "").strip().rstrip("/") for name in _EMBEDDER_URL_VARIABLES]


def embedder_url_fingerprint(env: Mapping[str, str], key: bytes | None) -> str | None:
    """A 16-character keyed hash of the embedder URL variables, or None when none is set.

    A value counts after it loses surrounding white space and trailing slashes, so
    ``http://e:8082`` and ``http://e:8082/`` match. Case is kept. The values go into the hash as
    a JSON list in a fixed order, so moving a URL to another variable changes it. The key is
    random for each run directory, so the manifest alone confirms no guessed URL.
    """
    urls = _embedder_urls(env)
    if not any(urls):
        return None
    assert key is not None
    return hmac.new(key, json.dumps(urls).encode(), "sha256").hexdigest()[:16]


def _read_key(path: Path) -> bytes:
    try:
        key = bytes.fromhex(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        raise RunRefused(
            f"{KEY_NAME} cannot be read as a key: restore it or use a new --out"
        ) from None
    if len(key) != _KEY_BYTES:
        raise RunRefused(f"{KEY_NAME} has the wrong length: restore it or use a new --out")
    return key


def _create_key(path: Path) -> bytes:
    key = secrets.token_bytes(_KEY_BYTES)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(key.hex() + "\n")
    return key


def _resume_key(run: _qa_store.RunDir, stored: Any, *, smoke: bool, resume: bool) -> bytes | None:
    """The key of the fingerprints: None when there is nothing to fingerprint.

    A preflight creates the key file for its run directory. A key file that exists is always
    read. A new run with an embedder URL creates the file. A resume reads it. A resume of a run
    that stored a fingerprint stops when the file is gone. In any other refused case the key is
    random and unsaved, so the fingerprint differs from the stored one and the start stops with
    its message.
    """
    if smoke:
        return None
    path = run.path(KEY_NAME)
    if path.exists():
        return _read_key(path)
    if not any(_embedder_urls(os.environ)):
        return None
    if stored is None and not run.has_rows():
        return _create_key(path)
    current_schema = stored is not None and stored.get("schema") == MANIFEST_SCHEMA
    if resume and current_schema and stored["memory"].get("embedder_url_fingerprint") is not None:
        raise RunRefused(
            f"--resume: {KEY_NAME} is missing from the run directory, so the embedder URL "
            "cannot be checked: restore the file or use a new --out"
        )
    return secrets.token_bytes(_KEY_BYTES)


def _memory_settings(
    smoke: bool, key: bytes | None, setup: _qa_consolidate.Setup | None = None
) -> dict[str, Any]:
    """The memory-side settings that change a result. A run waits on consolidation only with
    --consolidate, so the corpus is the raw turns unless the run asks for the digests."""
    env = os.environ
    embedding = "none" if smoke else env.get("MEMORY_EMBEDDING_PROVIDER", "remote")
    reranker = "none" if smoke else env.get("MEMORY_RERANKER_PROVIDER", "none")
    fingerprint = None if smoke else embedder_url_fingerprint(env, key)
    url_set = fingerprint is not None
    if embedding == "none" or (embedding == "remote" and not url_set):
        retrieval = "lexical only"
    elif embedding == "fake":
        retrieval = "fake embedder"
    else:
        retrieval = "dense and lexical while the embedder answers, lexical only when it does not"
    return (
        {
            "embedding_provider": embedding,
            "embedder_url_set": url_set,
            "embedder_url_fingerprint": fingerprint,
            "reranker_provider": reranker,
            "retrieval": retrieval,
            "consolidation": "off",
            "corpus": "raw turns only",
        }
        | ({"embedding_model": model} if (model := _common.pinned_encoder(embedding)) else {})
        | (_qa_consolidate.manifest_block(setup) if setup else {})
    )


def limits(args: argparse.Namespace) -> tuple[int, int]:
    """The output limits of the reader and the judge: the option, then the settings, then 1024."""
    reader, judge = _qa_llm.output_limits(os.environ)
    return args.reader_max_tokens or reader, judge


def _served_check(endpoint: _qa_llm.Endpoint, args: argparse.Namespace) -> str:
    """How the served model of each reply is handled. Only a messages reply is checked: a chat
    completions route can echo the name of the request, so there the check proves nothing."""
    if endpoint.protocol != "anthropic":
        return (
            "recorded only: the check cannot prove the served model on a route that echoes "
            "the request"
        )
    return "warning only" if args.warn_on_model_mismatch else "enforced"


def build_manifest(
    args: argparse.Namespace,
    spec: Spec,
    plan: Plan,
    settings: _qa_llm.QaSettings | None,
    key: bytes | None,
    setup: _qa_consolidate.Setup | None = None,
    preflight: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    reader_model = settings.reader.model if settings else "smoke-reader"
    judge_model = settings.judge.model if settings else "smoke-judge"
    reader_limit, judge_limit = limits(args)
    prompt_version, prompt_text = (
        (_qa_render.PRODUCT_PROMPT_VERSION, _qa_render.PRODUCT_TEMPLATE)
        if args.render == "product"
        else _qa_llm.READER_PROMPTS[args.reader_prompt]
    )
    shard = {"shard": {"index": args.shard[0], "count": args.shard[1]}} if args.shard else {}
    memory = _memory_settings(args.smoke, key, setup)
    return {
        **shard,
        "schema": MANIFEST_SCHEMA,
        "benchmark": spec.name,
        "dataset": _dataset_entry(args, plan),
        "questions": len(plan.items),
        "selection": dict(plan.selection),
        "reader": {
            "model": reader_model,
            "protocol": settings.reader.protocol if settings else "none",
            "auth_style": settings.reader.auth_style if settings else "none",
            "extra_header_names": _qa_llm.header_names(settings.reader.headers) if settings else [],
            "served_model_check": _served_check(settings.reader, args) if settings else "none",
            "prompt_version": prompt_version,
            "prompt_sha256": _qa_judge.text_sha256(prompt_text),
            "temperature": settings.reader.sent_temperature() if settings else "not sent",
            "request_extra": dict(settings.reader.request_extra) if settings else {},
            **({"effort": settings.reader.effort} if settings and settings.reader.effort else {}),
            "max_tokens": reader_limit,
        },
        "judge": {
            "model": judge_model,
            "protocol": settings.judge.protocol if settings else "none",
            "auth_style": settings.judge.auth_style if settings else "none",
            "extra_header_names": _qa_llm.header_names(settings.judge.headers) if settings else [],
            "served_model_check": _served_check(settings.judge, args) if settings else "none",
            "template_sha256": spec.template_sha256,
            "labels": spec.labels,
            "temperature": settings.judge.sent_temperature() if settings else "not sent",
            "request_extra": dict(settings.judge.request_extra) if settings else {},
            **({"effort": settings.judge.effort} if settings and settings.judge.effort else {}),
            "max_tokens": judge_limit,
            "notes": list(spec.notes),
            "separate_endpoint": bool(
                settings
                and (settings.judge.base_url, settings.judge.api_key)
                != (settings.reader.base_url, settings.reader.api_key)
            ),
        },
        "settings": {
            "smoke": args.smoke,
            "k": args.k,
            "seed": args.seed,
            "limit": args.limit,
            "include_adversarial": args.include_adversarial,
            "model_mismatch": "warn" if args.warn_on_model_mismatch else "stop",
            **({"captions": True} if spec.name == "locomo" else {}),
            **({"ingest": "hook"} if args.ingest == "hook" else {}),
            **({"speakers": "name"} if args.speakers == "name" else {}),
            **({"timings": False} if args.no_timings else {}),
            **_qa_selection.manifest_settings(args),
        },
        "memory": memory,
        _qa_embedding_cache.KEY: _qa_embedding_cache.record(
            args.embedding_cache, memory["embedding_provider"]
        ),
        "recall_deadline": _common.recall_deadline_record(),
        "versions": {
            "python": ".".join(map(str, sys.version_info[:3])),
            **{
                name: _common.distribution_version(name) or "unknown"
                for name in ("memtrunk", "memtrunk-memory", "memtrunk-embedder", "httpx")
            },
        },
        "preflight": dict(preflight or {"passed": False}),
        "throughput": {
            "concurrency": args.concurrency,
            "rpm": args.rpm,
            "max_total_tokens": args.max_total_tokens,
            "ceiling_history": [args.max_total_tokens],
        },
        "timing": {"started_at": _now(), "finished_at": None},
    }


def _preflight_state(
    run: _qa_store.RunDir,
    settings: _qa_llm.QaSettings | None,
    key: bytes | None,
    setup: _qa_consolidate.Setup | None,
    limits: tuple[int, int],
    *,
    require: bool,
) -> dict[str, Any]:
    """Whether a preflight in this run directory passed for the endpoints of this run.

    The result goes into the manifest. With *require*, a run that has no such preflight stops.
    """
    stored = run.read_json(PREFLIGHT_NAME)
    if settings is None:
        if require:
            raise RunRefused("--require-preflight needs a real run: --smoke makes no call")
        return {"passed": False}
    reason = None
    if stored is None or key is None:
        reason = "this run directory holds no preflight result: run --preflight with the same --out"
    elif not stored.get("passed"):
        reason = "the preflight of this run directory stopped: fix its STOP lines and run it again"
    elif stored.get("endpoint_fingerprint") != _qa_preflight.endpoint_fingerprint(
        settings, key, consolidate=bool(setup), limits=limits
    ):
        reason = (
            "the endpoint, key, model, protocol, headers, request fields or output limits differ "
            "from the preflight: run --preflight again"
        )
    elif setup and not stored.get("consolidation"):
        reason = "the preflight did not cover consolidation: run --preflight --consolidate"
    if reason:
        if require:
            raise RunRefused(f"--require-preflight: {reason}")
        return {"passed": False}
    assert stored is not None and key is not None
    return {
        "passed": True,
        "endpoint_fingerprint": stored["endpoint_fingerprint"],
        "consolidation_checked": bool(stored.get("consolidation")),
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _start(run: _qa_store.RunDir, manifest: dict[str, Any], *, resume: bool) -> dict[str, Any]:
    stored = run.read_json("manifest.json")
    if stored is None and not run.has_rows():
        run.write_json("manifest.json", manifest)
        return manifest
    if not resume:
        raise RunRefused("the run directory holds a run: pass --resume or choose a new --out")
    if stored is None:
        raise RunRefused("--resume: the run directory has rows but no manifest.json")
    if stored.get("schema") != manifest["schema"]:
        raise RunRefused("--resume: the run directory comes from another runner version")
    _require_captions("--resume", stored, manifest)
    _require_ingest("--resume", stored, manifest)
    _require_speakers("--resume", stored, manifest)
    _require_reader_prompt("--resume", stored, manifest)
    _require_shard("--resume", stored, manifest)
    for key in sorted(manifest.keys() - _VOLATILE, key=lambda name: (name != "selection", name)):
        if key == "recall_deadline" and key not in stored:
            continue
        if stored.get(key) != manifest[key]:
            name = _differing(key, stored.get(key), manifest[key])
            hint = f": check {', '.join(_EMBEDDER_URL_VARIABLES)}" if name == _URL_FIELD else ""
            if name in _RECALL_SETTING_VARIABLES:
                hint = f": set {_RECALL_SETTING_VARIABLES[name]} to the value of the stored run"
            raise RunRefused(f"--resume: the setting {name!r} differs from the stored run{hint}")
    _note_ceiling(run, stored, manifest["throughput"]["max_total_tokens"])
    return stored


def _note_ceiling(run: _qa_store.RunDir, stored: dict[str, Any], current: int | None) -> None:
    """Record the token ceiling of this launch and say so when it differs from the last one."""
    throughput = stored["throughput"]
    history = [*throughput.get("ceiling_history", [throughput["max_total_tokens"]]), current]
    if (previous := history[-2]) != current:
        shown = lambda ceiling: "no ceiling" if ceiling is None else f"{ceiling:,}"  # noqa: E731
        say(f"note: the token ceiling changes from {shown(previous)} to {shown(current)} on resume")
    throughput["ceiling_history"] = history
    run.write_json("manifest.json", stored)


def _require_captions(option: str, stored: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    """Stop when the stored corpus was made without the image captions that this runner stores."""
    if (current := manifest["settings"].get("captions")) is not None and (
        (stored.get("settings") or {}).get("captions") != current
    ):
        raise RunRefused(
            f"{option}: the stored corpus has no image captions, because the run was made "
            "before the runner stored them: ingest the dataset again into a new --out"
        )


def _require_ingest(option: str, stored: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    """Stop when the stored corpus was made with the other ``--ingest`` mode."""
    old, new = ((m.get("settings") or {}).get("ingest", "bench") for m in (stored, manifest))
    if old != new:
        raise RunRefused(
            f"{option}: the stored corpus was made with --ingest {old} and this run asks for "
            f"--ingest {new}: ingest the dataset again into a new --out"
        )


def _require_speakers(option: str, stored: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    """Stop when the stored corpus was made with the other ``--speakers`` mode."""
    old, new = ((m.get("settings") or {}).get("speakers", "role") for m in (stored, manifest))
    if old != new:
        raise RunRefused(
            f"{option}: the stored corpus was made with --speakers {old} and this run asks for "
            f"--speakers {new}: ingest the dataset again into a new --out"
        )


def _require_shard(
    option: str,
    stored: Mapping[str, Any],
    manifest: Mapping[str, Any],
    remedy: str = "pass the same --shard, or start a new --out",
) -> None:
    """Stop when the stored run is another shard than this run, or a shard when this run is not."""
    if (old := stored.get("shard")) != (new := manifest.get("shard")):
        raise RunRefused(
            f"{option}: the stored run is {_shard_name(old)} and this run asks for "
            f"{_shard_name(new)}: {remedy}"
        )


def _shard_name(shard: Mapping[str, Any] | None) -> str:
    return "the whole run" if shard is None else f"shard {shard['index']}/{shard['count']}"


def _require_reader_prompt(
    option: str, stored: Mapping[str, Any], manifest: Mapping[str, Any]
) -> None:
    """Stop when the stored run read with the other ``--reader-prompt`` or ``--render``."""
    names = {
        _qa_judge.text_sha256(p.text): f"--reader-prompt {name}"
        for name, p in _qa_llm.READER_PROMPTS.items()
    } | {_qa_judge.text_sha256(_qa_render.PRODUCT_TEMPLATE): "--render product"}
    old = (stored.get("reader") or {}).get("prompt_sha256")
    if old != (new := manifest["reader"]["prompt_sha256"]):
        default = _qa_judge.text_sha256(_qa_llm.READER_PROMPTS[_qa_llm.DEFAULT_READER_PROMPT].text)
        asked = names[new] + (" (the default)" if new == default else "")
        if old in names:
            before = names[old]
            remedy = f"Pass {before} to continue this run, or start a new --out"
        else:
            before = f"a prompt with sha256 {old}"
            remedy = "No --reader-prompt value matches it: start a new --out"
        raise RunRefused(
            f"{option}: the setting 'reader.prompt_sha256' differs from the stored run: it read "
            f"with {before} and this run asks for {asked}. {remedy}"
        )


def _differing(key: str, stored: Any, current: Any) -> str:
    """The name of the setting that differs: ``block.field`` when one field of a block does."""
    if isinstance(stored, dict) and isinstance(current, dict):
        for field in sorted(stored.keys() | current.keys()):
            if stored.get(field) != current.get(field):
                return f"{key}.{field}"
    return key


async def _dispatch(
    items: Sequence[Item],
    work: Callable[[Item], Awaitable[None]],
    concurrency: int,
    budget: TokenBudget | None = None,
    stage: str = "",
) -> None:
    queue, started = iter(items), 0

    async def worker() -> None:
        nonlocal started
        while not (budget and budget.exhausted):
            if (item := next(queue, None)) is None:
                return
            started += 1
            await work(item)

    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(min(concurrency, len(items))):
                group.create_task(worker())
    except ExceptionGroup as failure:
        raise failure.exceptions[0] from None
    if budget and budget.exhausted and started < len(items):
        raise TokenCeilingReached(
            f"{stage}: the token ceiling is reached: {budget.spent:,} tokens recorded against a "
            f"ceiling of {budget.ceiling:,}, and {len(items) - started} questions were not started. "
            f"The rows so far are saved: raise --max-total-tokens and run the same command with "
            f"--resume. Up to {concurrency} calls in flight can add tokens past the ceiling."
            + (
                " The ceiling does not count the consolidation calls: use a limit on the key too."
                if budget.consolidated
                else ""
            )
        )


async def _ingest(
    run: _qa_store.RunDir,
    plan: Plan,
    setup: _qa_consolidate.Setup | None = None,
    *,
    keep_gold: bool = False,
    hook: bool = False,
    speakers: _common.Speakers = "role",
    timings: bool = True,
    lookahead: int = 1,
) -> float:
    """Ingest the cases that have no row. Return the seconds that their consolidation took."""
    done, launch = run.rows("ingest"), secrets.token_hex(4)
    consolidating = 0.0
    todo = [case for case in plan.cases if case.user_id not in done]
    say(f"ingest: {len(todo)} of {len(plan.cases)} cases to do")
    for case in todo:
        # A killed run can leave half a case behind. A new user id keeps it apart from the retry.
        store_user = f"{case.user_id}~{launch}"
        send = local_transport(store_user)
        client = _common.McpClient(_qa_consolidate.draining(send) if setup else send)
        if setup:
            await enable_local_deep_memory(store_user, _common.PROJECT)
            if lookahead > 1:
                await set_local_memory_settings({_qa_consolidate.LOOKAHEAD_KEY: lookahead})
        stored_case = dataclasses.replace(case, user_id=store_user)
        timer = _common.IngestTimer() if timings else None
        started = time.perf_counter()
        with collect_summarizer_calls() as calls:
            ref_by_id = await _common.ingest(
                client,
                stored_case,
                consolidate=bool(setup),
                remember=not hook,
                speakers=speakers,
                timer=timer,
                lookahead=lookahead,
            )
            wall_s = time.perf_counter() - started
            if hook:
                corpus = await _qa_hook.settle(stored_case)
                ref_by_id = corpus.ref_by_id
        for number, call in enumerate(calls):
            run.append(
                "summarizer_calls",
                {"id": f"{store_user}:{number}", "case": case.user_id} | call.as_row(),
            )
        if keep_gold or hook:
            run.append(_qa_selection.GOLD_STAGE, _qa_selection.gold_row(store_user, ref_by_id))
        row: dict[str, Any] = {
            "id": case.user_id,
            "store_user": store_user,
            "sessions": len(case.sessions),
            "turns": sum(len(s.turns) for s in case.sessions),
            "summarizer_calls": len(calls),
            **(facts := await _common.store_facts(store_user)),
        }
        if timer:
            row |= _common.ingest_timings(timer, wall_s, facts["embedding"]["provider"])
            consolidating += row["consolidateWallS"]
        if hook:
            row |= {
                "ingest": "hook",
                "captured": corpus.captured,
                "enriched": corpus.enriched,
                "unstored": list(corpus.unstored),
            }
        if reason := _qa_guard.empty_ingest_reason(
            case.user_id, row["turns"], facts | {"fileRows": _common.file_rows(store_user)}
        ):
            raise _qa_guard.EmptyStore(reason)
        row["corpus"] = (
            await _qa_consolidate.check_case(
                client,
                store_user,
                case=case.user_id,
                sessions=case.sessions,
                setup=setup,
                speakers=speakers,
            )
            if setup
            else await _qa_consolidate.check_raw(client, store_user, case=case.user_id)
        )
        row["corpus"] |= _common.truncation_record(case.sessions)
        run.append("ingest", row)
    return consolidating


def _session_dates(
    row: Mapping[str, Any],
    case: _common.Case,
    coverage: Mapping[int, tuple[str, ...]],
) -> list[str]:
    """The first and the last date of the sessions that a recalled row covers, in session order."""
    when = {session.id: session.when for session in case.sessions}
    order = {session.id: number for number, session in enumerate(case.sessions)}
    covered = coverage.get(row["id"]) or ((row["sessionId"],) if row["sessionId"] else ())
    known = sorted((s for s in covered if s in when), key=order.__getitem__)
    dates = [when[known[0]], when[known[-1]]] if known else []
    return dates[:1] if len(set(dates)) == 1 else dates


def _check_recall(run: _qa_store.RunDir) -> None:
    """Stop before the paid stages when the recall found nothing to read."""
    if reason := _qa_guard.empty_recall_reason(run.rows("recall").values()):
        raise _qa_guard.EmptyStore(reason)


async def _recall(
    run: _qa_store.RunDir,
    plan: Plan,
    arm: argparse.Namespace,
    manifest: Mapping[str, Any],
    setup: _qa_consolidate.Setup | None = None,
) -> None:
    ingested, done = run.rows("ingest"), run.rows("recall")
    todo = [item for item in plan.items if item.id not in done]
    say(f"recall: {len(todo)} of {len(plan.items)} questions to do")
    _qa_selection.apply_mode(arm.selection)
    _qa_selection.apply_max_row_chars(arm.max_row_chars)
    _qa_selection.apply_row_excerpt(arm.row_excerpt)
    _qa_selection.apply_row_exempt_rows(arm.row_exempt_rows)
    _qa_selection.apply_keep_floor(arm.keep_floor)
    _qa_selection.apply_packer_mode(arm.packer_mode)
    recording = _qa_selection.recording(arm, manifest)
    hook = manifest["settings"].get("ingest") == "hook"
    gold = run.rows(_qa_selection.GOLD_STAGE) if recording else {}
    clients: dict[str, _common.McpClient] = {}
    coverage: dict[str, Mapping[int, tuple[str, ...]]] = {}
    cases = {case.user_id: case for case in plan.cases}
    for item in todo:
        if (stored := ingested.get(item.case)) is None:
            raise RunRefused(f"no ingest row for {item.case}: run the ingest stage first")
        if (client := clients.get(item.case)) is None:
            client = clients[item.case] = _common.McpClient(local_transport(stored["store_user"]))
        with _common.recall_clock(not arm.no_timings) as measures:
            result = await client.tool(
                "memory_recall",
                _qa_selection.recall_arguments(item.question, k=arm.k, max_chars=arm.max_chars),
            )
        if result["isError"]:
            raise RunRefused(f"memory_recall failed for {item.id}")
        content = result["structuredContent"]
        items, selection = content["items"], content.get("selection")
        _qa_selection.check_selection(item.id, selection, arm.selection)
        if setup and item.case not in coverage:
            coverage[item.case] = await digest_sessions(stored["store_user"])
        memories = [
            {
                "session": m["sessionId"],
                "content": m["content"],
                "dates": []
                if hook
                else _session_dates(m, cases[item.case], coverage.get(item.case, {})),
                **({"ts": m["ts"], "role": m["role"]} if hook else {}),
            }
            for m in items
        ]
        row = {
            "id": item.id,
            "memories": memories,
            "recalled": _qa_consolidate.recalled_counts(items),
            **measures,
        }
        if arm.render == "product":
            dated = (
                items
                if hook
                else _qa_render.session_dated(
                    items, cases[item.case].sessions, coverage.get(item.case, {})
                )
            )
            row["block"] = _qa_render.product_block(
                dated,
                now=item.date,
                max_chars=arm.max_chars,
                query=item.question,
                pack_order=bool(selection and selection["packOrder"]),
            )
        if recording:
            if (case_gold := gold.get(stored["store_user"])) is None:
                raise _qa_selection.SelectionRefused(
                    f"{item.case}: the run directory holds no gold map for this case: ingest "
                    "the corpus with --max-chars, --selection on or --k none set"
                )
            row |= _qa_selection.delivery_fields(
                items,
                selection,
                gold=item.evidence,
                refs=case_gold["refs"],
                formatted_chars=len(content["formatted"]),
                reader_chars=len("\n".join(render_memories(memories)[0])),
            )
        run.append("recall", row)


def _failed(run: _qa_store.RunDir, stage: str) -> set[str]:
    """The questions that have an error record for *stage*."""
    return {row["item"] for row in run.rows(ERRORS_NAME).values() if row["stage"] == stage}


def _record_failure(
    run: _qa_store.RunDir,
    stage: str,
    item: Item,
    error: _qa_llm.EmptyReply,
    budget: TokenBudget | None,
) -> None:
    """Keep a call that returned no answer text as an error record, never as a row.

    A record is no row, so a resume asks the question again. The tokens of the empty replies were
    billed, so they count against the ceiling.
    """
    earlier = sum(
        (row["stage"], row["item"]) == (stage, item.id) for row in run.rows(ERRORS_NAME).values()
    )
    run.append(
        ERRORS_NAME,
        {
            "id": f"{stage}:{item.id}:{earlier + 1}",
            "stage": stage,
            "item": item.id,
            "error": str(error),
            "tokens": error.tokens,
        },
    )
    if budget:
        budget.spent += error.tokens
    say(f"{stage}: {item.id} got no answer text and is recorded as an error: {error}")


def _reply_fields(reply: _qa_llm.Reply, *, timings: bool = True) -> dict[str, Any]:
    return {
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
        "thinking_tokens": reply.thinking_tokens,
        "discarded_tokens": reply.discarded_tokens,
        "truncated": reply.truncated,
        "refused": reply.refused,
        "served_model": reply.model or None,
        **(
            {"ms": reply.ms, "attempts": reply.attempts, "wait_ms": reply.wait_ms}
            if timings
            else {}
        ),
    }


def _needs(
    stage: str,
    todo: Sequence[Item],
    rows: Mapping[str, Any],
    earlier: str,
    excused: Collection[str] = (),
) -> None:
    if missing := [item.id for item in todo if item.id not in rows and item.id not in excused]:
        raise RunRefused(
            f"{stage}: {len(missing)} questions have no {earlier} row (first: {missing[0]}): "
            f"run the {earlier} stage first"
        )


async def _read(
    run: _qa_store.RunDir,
    plan: Plan,
    chat: _qa_llm.Chat,
    *,
    concurrency: int,
    max_tokens: int,
    budget: TokenBudget | None = None,
    prompt_name: str = _qa_llm.DEFAULT_READER_PROMPT,
    timings: bool = True,
    render: str = _qa_render.DEFAULT_RENDER,
) -> None:
    recalled, done = run.rows("recall"), run.rows("read")
    todo = [item for item in plan.items if item.id not in done]
    _needs("read", todo, recalled, "recall")
    say(f"read: {len(todo)} of {len(plan.items)} questions to do")
    product = render == "product"

    async def work(item: Item) -> None:
        memories = recalled[item.id]["memories"]
        prompt = (
            _qa_render.product_prompt(recalled[item.id]["block"], item.question)
            if product
            else reader_prompt(item, memories, prompt_name)
        )
        try:
            reply = await chat.complete(prompt, max_tokens=max_tokens)
        except _qa_llm.EmptyReply as exc:
            _record_failure(run, "read", item, exc, budget)
            return
        answer, marked = (
            _qa_render.final_answer(reply.text) if product else (reply.text.strip(), True)
        )
        run.append(
            "read",
            {
                "id": item.id,
                "answer": answer,
                **({"reply": reply.text.strip(), "marked": marked} if product else {}),
                "dated_from_mapping": 0 if product else render_memories(memories)[1],
                **_reply_fields(reply, timings=timings),
            },
        )
        if budget:
            budget.add(reply)

    await _dispatch(todo, work, concurrency, budget, "read")


async def _judge(
    run: _qa_store.RunDir,
    plan: Plan,
    spec: Spec,
    chat: _qa_llm.Chat,
    *,
    concurrency: int,
    max_tokens: int,
    budget: TokenBudget | None = None,
    timings: bool = True,
) -> None:
    answers, done = run.rows("read"), run.rows("judge")
    unanswered = _failed(run, "read") - answers.keys()
    todo = [item for item in plan.items if item.id not in done and item.id not in unanswered]
    _needs("judge", todo, answers, "read")
    say(f"judge: {len(todo)} of {len(plan.items)} questions to do ({len(unanswered)} unanswered)")

    async def work(item: Item) -> None:
        prompt = spec.judge_prompt(item, answers[item.id]["answer"])
        try:
            reply = await chat.complete(prompt, max_tokens=max_tokens)
        except _qa_llm.EmptyReply as exc:
            _record_failure(run, "judge", item, exc, budget)
            return
        verdict = spec.parse(reply.text)
        run.append(
            "judge",
            {
                "id": item.id,
                "correct": bool(verdict),
                "parsed": verdict is not None,
                "ambiguous": spec.bare_verdict and _qa_judge.is_ambiguous_verdict(reply.text),
                "verdict": reply.text.strip(),
                **_reply_fields(reply, timings=timings),
            },
        )
        if budget:
            budget.add(reply)

    await _dispatch(todo, work, concurrency, budget, "judge")


def _spent(run: _qa_store.RunDir) -> int:
    return sum(
        row["prompt_tokens"] + row["completion_tokens"] + row["discarded_tokens"]
        for stage in ("read", "judge")
        for row in run.rows(stage).values()
    ) + sum(row["tokens"] for row in run.rows(ERRORS_NAME).values())


def _corpus_result(run: _qa_store.RunDir) -> dict[str, Any]:
    """What the ingest rows say that the store held: the proof of the corpus that the run measured.

    A consolidated run adds the sessions that have no digest because they hold no turn at or above
    the memory floor: the package gives such a session raw rows only. A run that cut a turn to the
    bound of the capture hook adds the count and the refs of the cut turns."""
    ingest = run.rows("ingest")
    rows = [row["corpus"] for row in ingest.values()]
    result: dict[str, Any] = {
        "measured": sorted({row["measured"] for row in rows}),
        "cases": len(rows),
        "digest_rows": sum(row["digest_rows"] for row in rows),
    }
    if recorded := [row["undigested_sessions"] for row in rows if "undigested_sessions" in row]:
        result["undigested_sessions"] = {
            "count": sum(found["count"] for found in recorded),
            "reason": recorded[0]["reason"],
            "cases": {
                case: found["session_ids"]
                for case, row in ingest.items()
                if (found := row["corpus"].get("undigested_sessions")) and found["session_ids"]
            },
        }
    if cut := {
        case: row["corpus"]["truncated_turns"]
        for case, row in ingest.items()
        if "truncated_turns" in row["corpus"]
    }:
        result["truncated_turns"] = {
            "count": sum(found["count"] for found in cut.values()),
            "reason": next(iter(cut.values()))["reason"],
            "cases": {case: found["refs"] for case, found in cut.items()},
        }
    return result


def _usage(rows: Mapping[str, Mapping[str, Any]], failed_tokens: int) -> dict[str, int]:
    """The calls of one stage. *failed_tokens* is the cost of calls that held no answer text."""
    return {
        "calls": len(rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows.values()),
        "completion_tokens": sum(r["completion_tokens"] for r in rows.values()),
        "thinking_tokens": sum(r["thinking_tokens"] or 0 for r in rows.values()),
        "truncated": sum(r["truncated"] for r in rows.values()),
        "discarded_tokens": sum(r["discarded_tokens"] for r in rows.values()) + failed_tokens,
    }


def _served_models(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter(r.get("served_model") or "not reported" for r in rows.values())
    return dict(sorted(counts.items()))


def build_summary(
    run: _qa_store.RunDir, plan: Plan, spec: Spec, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    answers, verdicts = run.rows("read"), run.rows("judge")
    _needs("report", plan.items, answers, "read", _failed(run, "read"))
    _needs(
        "report",
        [item for item in plan.items if item.id in answers],
        verdicts,
        "judge",
        _failed(run, "judge"),
    )
    scored = [
        _qa_judge.Scored(
            item.bucket,
            verdicts[item.id]["correct"],
            _qa_judge.token_f1(answers[item.id]["answer"], item.gold)
            if "token_f1" in spec.labels
            else None,
        )
        for item in plan.items
        if item.id in verdicts
    ]
    errors = {
        "read": sum(item.id not in answers for item in plan.items),
        "judge": sum(item.id in answers and item.id not in verdicts for item in plan.items),
    }
    failed_tokens = {
        stage: sum(row["tokens"] for row in run.rows(ERRORS_NAME).values() if row["stage"] == stage)
        for stage in ("read", "judge")
    }
    summary: dict[str, Any] = {
        "benchmark": spec.name,
        "dataset": manifest["dataset"]["name"],
        "smoke": manifest["settings"]["smoke"],
        "metric_labels": spec.labels,
        **_qa_judge.summarize(
            scored,
            buckets=spec.bench.buckets,
            group_key=spec.bench.group_key,
            accuracy_key=spec.accuracy_key,
        ),
        "judge_unparsed": sum(not r["parsed"] for r in verdicts.values()),
        "errors": errors,
        "complete": not any(errors.values()),
        "usage": {
            "reader": _usage(answers, failed_tokens["read"]),
            "judge": _usage(verdicts, failed_tokens["judge"]),
        },
        "served_models": {"reader": _served_models(answers), "judge": _served_models(verdicts)},
    }
    summary["overall"] |= {
        "truncated_answers": summary["usage"]["reader"]["truncated"],
        "refused_answers": sum(r["refused"] for r in answers.values()),
        "judge_ambiguous": sum(r["ambiguous"] for r in verdicts.values()),
        "partial": not summary["complete"],
    }
    if manifest["settings"].get(_qa_selection.RENDER_KEY) == "product":
        summary["unmarked_replies"] = sum(not row["marked"] for row in answers.values())
    if not summary["complete"]:
        summary["note"] = (
            f"incomplete: {len(plan.items) - len(scored)} of {len(plan.items)} questions have no "
            "answer or no verdict because a call returned no answer text. The numbers cover the "
            f"other {len(scored)} questions only. Run the same command again to ask them again."
        )
    if (selection := manifest["selection"])["rule"] == "per-bucket":
        summary["subset"] = {
            **selection,
            "note": "a stratified sample, not the whole benchmark: the overall number is not "
            "weighted by the real size of each bucket",
        }
    if spec.skips_adversarial:
        summary["excluded"] = {"adversarial": plan.excluded}
    recalled = run.rows("recall")
    if delivery := _qa_selection.summarize(
        ((item.bucket, recalled[item.id]) for item in plan.items if item.id in recalled),
        spec.bench.group_key,
        _qa_selection.arm_record(manifest),
    ):
        summary["delivery"] = delivery
    if summary["smoke"]:
        summary["note"] = (
            "smoke run: a fake reader and a fake judge, so these are not accuracy numbers"
        )
    return summary


def format_summary(summary: Mapping[str, Any], group_key: str) -> str:
    def line(name: str, block: Mapping[str, Any]) -> str:
        return f"{name:<28}" + " ".join(f"{key}={value}" for key, value in block.items())

    overall = summary["overall"]
    lines = [
        f"{summary['benchmark']} ({summary['dataset']})"
        + (" PARTIAL" if overall["partial"] else "")
    ]
    if overall["truncated_answers"]:
        lines.append(
            "reader answers cut at the output limit (kept, judged): "
            f"{overall['truncated_answers']}. "
            "Raise MEMTRUNK_QA_READER_MAX_TOKENS or turn thinking off."
        )
    if summary.get("unmarked_replies"):
        lines.append(
            "reader replies with no 'Answer:' line (the whole reply was judged): "
            f"{summary['unmarked_replies']}. With --render product the reader writes notes before "
            "the answer, so a cut reply holds no answer line."
        )
    if overall["refused_answers"]:
        lines.append(
            f"reader answers with the stop reason refusal (kept, judged): "
            f"{overall['refused_answers']}"
        )
    if overall["judge_ambiguous"]:
        lines.append(
            f"judge replies that are no bare verdict (scored by the upstream rule): "
            f"{overall['judge_ambiguous']}. Set MEMTRUNK_QA_JUDGE_MAX_TOKENS=10 and turn thinking "
            "off for the judge through MEMTRUNK_QA_JUDGE_REQUEST_EXTRA. At that limit the judge "
            "must answer with one word."
        )
    lines += [f"{key}: {label}" for key, label in summary["metric_labels"].items()]
    lines.append(line("overall", summary["overall"]))
    lines += [line(name, block) for name, block in summary[group_key].items()]
    if "delivery" in summary:
        lines += _qa_selection.format_delivery(summary["delivery"])
    lines.append(f"judge replies not parsed (counted wrong): {summary['judge_unparsed']}")
    usage = summary["usage"]
    for key, text in (
        ("thinking_tokens", "thinking tokens reported"),
        ("discarded_tokens", "tokens of replies with no answer text"),
    ):
        if any(usage[role][key] for role in usage):
            lines.append(f"{text}: " + ", ".join(f"{role}={usage[role][key]:,}" for role in usage))
    if not summary["complete"]:
        lines.append(f"questions with an error: {summary['errors']}")
    lines += [
        f"served models, {role}: " + ", ".join(f"{name}={count}" for name, count in models.items())
        for role, models in summary["served_models"].items()
    ]
    if "subset" in summary:
        subset = summary["subset"]
        lines.append(
            f"subset: up to {subset['per_bucket']} questions of each type (seed {subset['seed']}), "
            f"{subset['selected']} of {subset['available']} questions: not the whole benchmark"
        )
    if "note" in summary:
        lines.append(summary["note"])
    return "\n".join(lines)


def _client_options(
    args: argparse.Namespace, settings: _qa_llm.QaSettings, client_options: Mapping[str, Any]
) -> dict[str, Any]:
    header_values = (*settings.reader.headers.values(), *settings.judge.headers.values())
    return {
        "rpm": args.rpm,
        "seed": args.seed,
        "redact": [
            settings.reader.api_key,
            settings.judge.api_key,
            *(v for v in header_values if len(v) >= _qa_llm.MIN_SCRUBBED_VALUE),
        ],
        "on_model_mismatch": "warn" if args.warn_on_model_mismatch else "stop",
        "warn": say,
        **client_options,
    }


@contextlib.asynccontextmanager
async def _chats(
    args: argparse.Namespace,
    settings: _qa_llm.QaSettings | None,
    client_options: Mapping[str, Any],
) -> AsyncIterator[tuple[_qa_llm.Chat, _qa_llm.Chat]]:
    if settings is None:
        yield _qa_llm.SmokeReader(), _qa_llm.SmokeJudge()
        return
    options = _client_options(args, settings, client_options)
    async with (
        _qa_llm.ChatClient(settings.reader, **options) as reader,
        _qa_llm.ChatClient(settings.judge, whole_reply=True, **options) as judge,
    ):
        yield reader, judge


async def _run(
    args: argparse.Namespace,
    spec: Spec,
    plan: Plan,
    stages: Sequence[str],
    settings: _qa_llm.QaSettings | None,
    client_options: Mapping[str, Any],
    setup: _qa_consolidate.Setup | None = None,
    write_path: Mapping[str, Any] | None = None,
    reuse: _qa_reuse_run.View | None = None,
) -> dict[str, Any] | None:
    reader_limit, judge_limit = limits(args)
    with _qa_store.RunDir(args.out) as run:
        key = _resume_key(run, run.read_json("manifest.json"), smoke=args.smoke, resume=args.resume)
        preflight = _preflight_state(
            run, settings, key, setup, (reader_limit, judge_limit), require=args.require_preflight
        )
        manifest = _start(
            run,
            build_manifest(args, spec, plan, settings, key, setup, preflight),
            resume=args.resume,
        )
        run.path("DONE").unlink(missing_ok=True)
        decision = (
            _qa_reuse_run.decide(run, manifest, view=reuse, mode=args.reuse, say=say)
            if "ingest" in stages
            else None
        )
        clock = _qa_stages.Recorder(run, enabled=not args.no_timings)
        if "ingest" in stages or "recall" in stages:
            store = run.path("store")
            store.mkdir(exist_ok=True)
            _common.isolated_environment(store, offline=args.smoke)
            with (
                _qa_embedding_cache.session(run, manifest, args.embedding_cache),
                _qa_consolidate.summarizer_environment(setup)
                if setup
                else contextlib.nullcontext(),
            ):
                use_local_engine_recall_defaults()
                async with local_memory():
                    _common.check_engine()
                    if "ingest" in stages:
                        with clock.stage("ingest"):
                            if decision:
                                _qa_reuse_run.load(
                                    run,
                                    manifest,
                                    decision,
                                    args.out,
                                    say,
                                    need_gold=_qa_selection.recording(args, manifest),
                                )
                            consolidating = await _ingest(
                                run,
                                plan,
                                setup,
                                keep_gold=_qa_selection.recording(args, manifest),
                                hook=args.ingest == "hook",
                                speakers=args.speakers,
                                timings=not args.no_timings,
                                lookahead=args.consolidation_lookahead,
                            )
                        _qa_reuse_run.finish(run, manifest)
                        clock.nested("consolidate", consolidating, within="ingest")
                    if "recall" in stages:
                        with clock.stage("recall"):
                            await _recall(run, plan, args, manifest, setup)
                        _check_recall(run)
        if "read" in stages:
            _check_recall(run)
        if "read" in stages or "judge" in stages:
            budget = TokenBudget(args.max_total_tokens, _spent(run), consolidated=bool(setup))
            async with _chats(args, settings, client_options) as (reader, judge):
                if "read" in stages:
                    with clock.stage("read"):
                        await _read(
                            run,
                            plan,
                            reader,
                            concurrency=args.concurrency,
                            max_tokens=reader_limit,
                            budget=budget,
                            prompt_name=args.reader_prompt,
                            timings=not args.no_timings,
                            render=args.render,
                        )
                if "judge" in stages:
                    with clock.stage("judge"):
                        await _judge(
                            run,
                            plan,
                            spec,
                            judge,
                            concurrency=args.concurrency,
                            max_tokens=judge_limit,
                            budget=budget,
                            timings=not args.no_timings,
                        )
        if "report" not in stages:
            return None
        with clock.stage("report"):
            summary = build_summary(run, plan, spec, manifest)
            run.write_json("summary.json", summary)
        if not summary["complete"]:
            return summary
        manifest["corpus_result"] = _corpus_result(run)
        _qa_reuse_run.finish(run, manifest)
        if write_path:
            manifest["write_path"] = {
                **write_path,
                **_built_lookahead(manifest),
                "summarizerCalls": len(run.rows("summarizer_calls")),
                **(
                    {"summarizerCallsCarried": block["summarizerCallsCarried"]}
                    if (block := manifest.get(_qa_reuse_run.KEY))
                    else {}
                ),
            }
        manifest["timing"]["finished_at"] = _now()
        run.write_json("manifest.json", manifest)
        run.path("DONE").write_text("done\n", encoding="utf-8")
        return summary


def _built_lookahead(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The lookahead that a stored manifest names, as a ``write_path`` fragment.

    A ``--from-run`` copy keeps the value of its source. Without a stored value, the launch that
    writes the report records its own value."""
    return {
        name: value
        for name, value in (manifest.get("write_path") or {}).items()
        if name == _qa_consolidate.LOOKAHEAD_KEY
    }


def _positive(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _lookahead(text: str) -> int:
    if not 1 <= (value := int(text)) <= MAX_LOOKAHEAD:
        raise argparse.ArgumentTypeError(f"must be from 1 to {MAX_LOOKAHEAD}")
    return value


def _shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdecimal() and count.isdecimal() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError("use I/N with 1 <= I <= N, for example 2/6")
    return int(index), int(count)


def _whole(text: str) -> int:
    if (value := int(text)) < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def _ratio(text: str) -> float:
    if not math.isfinite(value := float(text)) or value <= 0:
        raise argparse.ArgumentTypeError("must be a number above 0")
    return value


def _share(text: str) -> float:
    if not 0 <= (value := float(text)) < 1:
        raise argparse.ArgumentTypeError("must be at least 0 and below 1")
    return value


def _price(text: str) -> tuple[str | None, float]:
    role, _, number = text.rpartition("=")
    if role not in ("", *_qa_cost.ROLES) or (value := float(number)) < 0:
        raise argparse.ArgumentTypeError("use NUMBER or ROLE=NUMBER, with ROLE reader or judge")
    return role or None, value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m memtrunk_benchmarks.qa_bench")
    parser.add_argument("--benchmark", choices=sorted(SPECS))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--smoke", action="store_true", help="built-in data, fake reader and judge")
    source.add_argument("--dataset", type=Path, help="path to the local dataset JSON file")
    parser.add_argument("--out", type=Path, help="the run directory (optional with --smoke)")
    parser.add_argument("--stages", default=DEFAULT_STAGES, help="comma list, default all five")
    parser.add_argument("--resume", action="store_true", help="continue the run in --out")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="make a few fixed calls to check the endpoint, write preflight.json to --out and stop",
    )
    parser.add_argument(
        "--require-preflight",
        action="store_true",
        help="refuse to start unless --out holds a passed preflight for these endpoints",
    )
    parser.add_argument("--estimate", action="store_true", help="print the estimate and stop")
    parser.add_argument(
        "--yes", action="store_true", help=f"start a real run (or set {ASSUME_YES_ENV}=1)"
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.add_argument(
        "--k",
        type=_qa_selection.k_option,
        default=_qa_selection.QA_RECALL_K,
        help="memories to recall. With --selection off it is the base count: the original recall "
        "can add rows, so more can arrive. With --selection on it is a hard ceiling, and none "
        "removes it, so the character budget is the only ceiling",
    )
    parser.add_argument(
        "--selection",
        choices=("off", "on"),
        default="off",
        help="on: the local gate chooses the memories of the recall stage. It needs an installed "
        "selection artifact",
    )
    parser.add_argument(
        "--max-chars",
        type=_qa_selection.max_chars_option,
        metavar="N",
        help=f"character budget of the recall result, from {_qa_selection.MAX_CHARS_LOW} to "
        f"{_qa_selection.MAX_CHARS_HIGH} (default: the budget of the memory package)",
    )
    parser.add_argument(
        "--max-row-chars",
        type=_qa_selection.max_row_chars_option,
        metavar="N",
        help="cap each captured turn of the product block at N characters. It only lowers the "
        "shipped ceiling of a quarter of the budget, so more rows fit in the same budget. "
        "It needs --render product and sets MEMORY_INJECTION_MAX_ROW_CHARS for the run. The "
        "manifest records it as injectionMaxRowChars (default: no cap, the shipped rule)",
    )
    parser.add_argument(
        "--row-excerpt",
        action="store_true",
        help="show a row that the per-row ceiling cuts as the text around the words of the "
        "question, not as its head. It needs --render product and sets "
        "MEMORY_INJECTION_ROW_EXCERPT for the run. The manifest records it as "
        "injectionRowExcerpt (default: off, the head cut of the shipped rule)",
    )
    parser.add_argument(
        "--row-exempt-rows",
        type=_qa_selection.row_exempt_rows_option,
        metavar="K",
        help="let the first K captured turns of the product block keep the shipped ceiling of a "
        "quarter of the budget, so that --max-row-chars cuts only the later turns. It needs "
        "--render product and --max-row-chars, and it sets MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS "
        "for the run. The manifest records it as injectionRowCapExemptRows (default: no turn is "
        "exempt)",
    )
    parser.add_argument(
        "--keep-floor",
        type=_qa_selection.keep_floor_option,
        metavar="N",
        help="let the local gate deliver at least N rows when it keeps one row or more: the rows "
        "that it dropped fill the rest in recall order. A gate that keeps no row stays empty. It "
        "needs --selection on and sets MEMORY_SELECTION_KEEP_FLOOR for the run. The manifest "
        "records it as selectionKeepFloor (default: no floor, the gate decides)",
    )
    parser.add_argument(
        "--packer-mode",
        choices=_qa_selection.PACKER_MODES,
        help="the order in which the local gate hands its rows to the block packer: score keeps "
        "the gate order, density puts the rows with the most gate probability per charged "
        "character first. The option is required with --selection on, so that a run never reads "
        "the shipped default, and refused without it. The manifest records it as packerMode. A "
        "run before memtrunk-memory 0.28.0 packed in score order and has no packerMode",
    )
    parser.add_argument(
        "--from-run",
        type=Path,
        metavar="DIR",
        help="copy the corpus of the finished run DIR into the new run directory --out and stop. "
        "Only --k, --selection, --max-chars, --reader-prompt, --reader-effort, --judge-effort "
        "and the manifest settings injectionMaxChars, maxPerSession, fusionRrfK, "
        "injectionMaxRowChars, injectionRowExcerpt, injectionRowCapExemptRows, "
        "selectionKeepFloor and packerMode may differ from that run, and so may --render. The "
        "copy reads with the prompt that this command "
        "names (v3 by default), also when the source run read with v2. With "
        "--allow-model-difference the models may differ too. A source that is shard I of N of a "
        "run needs --shard I/N with the same selection options: the copy is then shard I of N "
        "too. A source that is no shard takes no --shard",
    )
    parser.add_argument(
        "--only-gate-differs",
        action="store_true",
        help="with --from-run: refuse unless the new run equals the source run in every setting "
        "besides --selection and --packer-mode. This makes the copy a twin of the source that "
        "differs in the gate only",
    )
    parser.add_argument(
        "--allow-model-difference",
        action="store_true",
        help="with --from-run: let the new run read and judge with other models than the source "
        "run. The model names and the output limits of the reader and the judge may then differ. "
        "The manifest records modelDifference. Do not combine it with --only-gate-differs",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="run one corpus and several arms in the run directory --out: one cell for each "
        "--grid-k and --grid-selector. Needs --max-chars and, for a real run, --max-total-tokens",
    )
    parser.add_argument(
        "--grid-selector",
        type=_qa_arms.selectors_option,
        metavar="LIST",
        help="the selectors of the grid, off and on in the order of the run (default: off,on). "
        "Needs --grid",
    )
    parser.add_argument(
        "--grid-k",
        type=_qa_arms.grid_k_option,
        metavar="LIST",
        help="the counts of the grid (default: 10,25,50). none adds a cell with no count ceiling "
        "for the on selector. Needs --grid",
    )
    parser.set_defaults(artifact_sha256=None)
    parser.add_argument("--limit", type=_positive, help="ask only a seeded sample of N questions")
    parser.add_argument(
        "--sample-per-type",
        type=_positive,
        metavar="N",
        help="ask a seeded sample of up to N questions of each question type or category",
    )
    parser.add_argument(
        "--shard",
        type=_shard,
        metavar="I/N",
        help="run only the questions of shard I of N (1-based): the questions whose position in "
        "the selected plan, modulo N, is I-1. Start N runs with N run directories, then join them "
        "with memtrunk_benchmarks.merge_shards. A shard run cannot be exported alone. One selected "
        "question for each case is required (LongMemEval). With --from-run the option names the "
        "shard of the source run. It does not combine with --grid",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=_positive,
        metavar="N",
        help="stop cleanly when the reader and judge replies report more than N tokens in all",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--consolidate",
        action="store_true",
        help="consolidate each session with an LLM summarizer (the reader endpoint and model)",
    )
    parser.add_argument(
        "--consolidation-lookahead",
        type=_lookahead,
        default=1,
        metavar="N",
        help="with --consolidate, queue every session of a case and let the memory package run "
        "the digest calls of the case together, N at a time (1 to 8, default 1: one session at a "
        "time). The stored result is the same for every N. The option needs known facts off "
        "(MEMORY_KNOWN_FACTS_ENABLED=false or MEMORY_KNOWN_FACTS_K=0) and the run stops while "
        "they are on",
    )
    parser.add_argument(
        "--ingest",
        choices=("bench", "hook"),
        default="bench",
        help="bench: capture and remember every turn (default). hook: capture the turns and "
        "enrich them in process, as a hook-only install does. A diagnostic arm",
    )
    parser.add_argument(
        "--speakers",
        choices=("role", "name"),
        default="role",
        help="role: capture each turn with its role (default). name: LoCoMo only, capture both "
        "speakers as user turns that start with the speaker name. A diagnostic arm",
    )
    parser.add_argument(
        "--no-timings",
        action="store_true",
        help="Leave out the timing keys of the rows, the ingest timers and stages.json. The "
        "default measures them. The results do not change",
    )
    parser.add_argument(
        "--embedding-cache",
        type=_qa_embedding_cache.flag_value,
        metavar="PATH|off",
        help="The file of the embedding cache of the local embedder, or off. Without the option "
        "the run uses MEMORY_EMBEDDING_CACHE_PATH when it is set, and else the file "
        "embeddings.sqlite3 in $MEMTRUNK_BENCH_CACHE (default ~/.memtrunk/bench-cache). Only "
        "MEMORY_EMBEDDING_PROVIDER=local uses the cache. The cache embeds each text alone, so "
        "the recall can differ a little from a run with off",
    )
    parser.add_argument(
        "--reuse",
        choices=_qa_reuse_run.MODES,
        default=_qa_reuse_run.AUTO,
        help="auto (default): load each case that a finished store of the same corpus holds, and "
        "build only the other cases. The run refuses to start, with exit code "
        f"{_qa_reuse_run.REFUSED_EXIT}, when it would build a case that a finished store of the "
        "same dataset holds. That store cannot supply the case. A small build is exempt. "
        "partial: load the cases that match and build the rest, with no refusal. "
        "never: build every case again. The run prints a loud warning when finished stores "
        "already hold cases that it builds again. The choice applies when the run directory is "
        "new. A resume keeps the first choice",
    )
    parser.add_argument(
        "--reuse-preflight",
        action="store_true",
        help="Run the reuse check that an ingest start runs, then stop. The run prints nothing "
        "and exits 0 when it may build. It prints the refusal to stderr and exits "
        f"{_qa_reuse_run.REFUSED_EXIT} when --reuse auto refuses. It writes nothing and calls no "
        "model. It does not combine with --estimate, --grid or --preflight",
    )
    parser.add_argument(
        "--stores-dir",
        type=Path,
        metavar="DIR",
        help="The directory of the finished stores that --reuse reads. Without the option the run "
        f"uses ${_qa_catalog.STORES_ENV}, and else ~/memtrunk-bench/stores. A directory that "
        "does not exist holds no store",
    )
    parser.add_argument(
        "--allow-summarizer-env",
        action="store_true",
        help="Start a run without --consolidate although a MEMORY_SUMMARIZER_* variable is set. "
        "The run is raw only when summarizer_calls.jsonl stays empty",
    )
    parser.add_argument(
        "--reader-prompt",
        choices=tuple(_qa_llm.READER_PROMPTS),
        help="v3 (default): the reader instruction of the D2v3 row. v2: the reader instruction "
        "of the first published rows. Pass v2 to repeat a run made before v3 became the default. "
        "The judge prompt does not change. Not with --render product",
    )
    parser.add_argument(
        "--render",
        choices=_qa_render.RENDER_CHOICES,
        default=_qa_render.DEFAULT_RENDER,
        help="reader: the benchmark reader prompt with the recalled memories (default). product: "
        "the block that the product injects, rendered with the real renderer and the question "
        "date, then the question and one wrapper sentence. It sends no reader prompt and no "
        "system prompt, and the judge reads the text after the last 'Answer:'. It measures the "
        "product block, not a coding agent",
    )
    for role in ("reader", "judge"):
        parser.add_argument(
            f"--{role}-effort",
            choices=_qa_llm.EFFORT_LEVELS,
            default=None,
            help=f"send output_config.effort with each {role} request: a level from low to max. "
            "A higher level lets the model think more and costs more output tokens. Unset, the "
            "field is not sent and the request has the default of the model (medium for "
            "claude-haiku-5-5, per the vendor page). The runner does not know that default: it "
            "only forwards the level. The messages protocol only",
        )
    parser.add_argument("--include-adversarial", action="store_true", help="LoCoMo category 5")
    parser.add_argument("--concurrency", type=_positive, default=4)
    parser.add_argument("--rpm", type=_positive, default=60, help="request ceiling per minute")
    parser.add_argument(
        "--warn-on-model-mismatch",
        action="store_true",
        help="print a warning instead of stopping when a messages reply names another model",
    )
    parser.add_argument(
        "--reader-max-tokens",
        type=_positive,
        help="output limit of the reader (default: MEMTRUNK_QA_READER_MAX_TOKENS or 1024)",
    )
    for name, text in (
        ("price-in", "USD for each million input tokens"),
        ("price-out", "USD for each million output tokens"),
        ("price-in-long", "input price of a call above --long-prompt-tokens"),
        ("price-out-long", "output price of a call above --long-prompt-tokens"),
    ):
        parser.add_argument(
            f"--{name}", type=_price, action="append", default=[], metavar="[ROLE=]USD", help=text
        )
    parser.add_argument(
        "--chars-per-token",
        type=_ratio,
        metavar="X",
        help="characters for each token in the estimate: an assumption, 4 by default; "
        "a passed preflight in --out gives a measured value",
    )
    parser.add_argument(
        "--call-overhead-tokens",
        type=_whole,
        metavar="N",
        help="input tokens that each call adds, such as a gateway constant "
        "(default: measured, or 0)",
    )
    parser.add_argument(
        "--thinking-output-share",
        type=_share,
        default=0.0,
        metavar="X",
        help="share of the output tokens that thinking takes, from 0 up to below 1: an "
        "assumption, 0 by default",
    )
    parser.add_argument(
        "--long-prompt-tokens",
        type=_positive,
        metavar="N",
        help="count the calls with more than N input tokens, which can have a higher price",
    )
    return parser


def _prices(
    price_in: Sequence[tuple[str | None, float]], price_out: Sequence[tuple[str | None, float]]
) -> _qa_cost.Prices:
    prices: dict[str, tuple[float | None, float | None]] = {r: (None, None) for r in _qa_cost.ROLES}
    for position, given in enumerate((price_in, price_out)):
        for role, value in given:
            for name in [role] if role else _qa_cost.ROLES:
                pair = list(prices[name])
                pair[position] = value
                prices[name] = (pair[0], pair[1])
    return prices


def _measured(out: Path | None) -> tuple[Mapping[str, Mapping[str, float | None]], str]:
    """What a passed preflight in the run directory measured, and a line that says what happened."""
    path = out / PREFLIGHT_NAME if out else None
    if path is None or not path.is_file():
        return {}, ""
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        passed, measured = stored.get("passed"), stored.get("measured") or {}
    except (OSError, ValueError, AttributeError):
        raise RunRefused(f"{PREFLIGHT_NAME} in --out is not a preflight result") from None
    if not passed:
        return (
            {},
            f"the preflight in --out did not pass: the estimate does not use {PREFLIGHT_NAME}",
        )
    return measured, ""


def _basis(args: argparse.Namespace) -> _qa_cost.Basis:
    """The token ratio, the call overhead and the thinking share of the estimate.

    An option wins. Else a passed preflight in --out gives a measured ratio and overhead. Else the
    ratio is an assumption of four characters for each token.
    """
    measured, problem = _measured(args.out)
    shared = measured.get("reader", {})
    sizing, used = {}, set()
    for role in ("reader", "judge"):
        own = measured.get(role, {})
        ratio = own.get("chars_per_token") or shared.get("chars_per_token")
        overhead = own.get("overhead_tokens") or shared.get("overhead_tokens") or 0
        if args.chars_per_token is None and ratio:
            used.add("ratio")
        if args.call_overhead_tokens is None and overhead:
            used.add("overhead")
        sizing[role] = _qa_cost.Sizing(
            args.chars_per_token or ratio or _qa_cost.CHARS_PER_TOKEN,
            args.call_overhead_tokens if args.call_overhead_tokens is not None else round(overhead),
            args.thinking_output_share,
        )
    if args.chars_per_token is not None:
        source = "an assumption that you set with --chars-per-token"
    elif "ratio" in used:
        source = f"measured by the preflight in --out, from {PREFLIGHT_NAME}"
    else:
        source = (
            "an assumption: run --preflight and pass --out to measure it, or pass --chars-per-token"
        )
    notes = [problem] if problem else []
    if "overhead" in used:
        notes.append(
            f"  call overhead: {sizing['reader'].call_overhead} input tokens for each call, "
            "measured by the preflight"
        )
    if (
        share := (measured.get("reader", {}).get("thinking_share"))
    ) and not args.thinking_output_share:
        notes.append(
            f"  thinking: the probe replies of the preflight spent {share:.0%} of their output "
            f"tokens on thinking: pass --thinking-output-share {share:g} to add it to the output"
        )
    return _qa_cost.Basis(
        sizing["reader"],
        sizing["judge"],
        args.long_prompt_tokens,
        _prices(args.price_in_long, args.price_out_long),
        source,
        tuple(notes),
    )


def _stages(text: str, parser: argparse.ArgumentParser) -> list[str]:
    wanted = {part.strip() for part in text.split(",") if part.strip()}
    if unknown := wanted - set(_qa_store.STAGES):
        parser.error(f"unknown stage {sorted(unknown)}: use {', '.join(_qa_store.STAGES)}")
    return [stage for stage in _qa_store.STAGES if stage in wanted]


async def _preflight_command(args: argparse.Namespace, client_options: Mapping[str, Any]) -> int:
    try:
        settings = _qa_llm.load_settings(
            os.environ, reader_effort=args.reader_effort, judge_effort=args.judge_effort
        )
        setup = _qa_consolidate.plan(settings) if args.consolidate else None
        strict = argparse.Namespace(**{**vars(args), "warn_on_model_mismatch": False})
        notes = _preflight_notes(args, settings, setup)
        with _qa_store.RunDir(args.out) as run:
            path = run.path(KEY_NAME)
            key = _read_key(path) if path.exists() else _create_key(path)
            options = _client_options(strict, settings, client_options)
            summarizer_endpoint = dataclasses.replace(
                settings.reader,
                auth_style="x-api-key",
                headers={},
                temperature=None,
                request_extra={},
                effort=None,
            )
            async with (
                _chats(strict, settings, client_options) as (reader, judge),
                _qa_llm.ChatClient(summarizer_endpoint, **options) as summarizer_probe,
            ):
                report = await _qa_preflight.run(
                    settings,
                    reader,
                    judge,
                    setup=setup,
                    limits=limits(args),
                    summarizer_probe=summarizer_probe,
                    warnings=notes,
                    bare_verdict=args.benchmark != "locomo",
                )
            fingerprint = _qa_preflight.endpoint_fingerprint(
                settings, key, consolidate=bool(setup), limits=limits(args)
            )
            run.write_json(PREFLIGHT_NAME, _qa_preflight.as_record(report, fingerprint))
    except (_qa_llm.QaLlmError, _qa_store.StoreError, RunRefused) as exc:
        say(f"error: {exc}")
        return 1
    print(
        json.dumps(_qa_preflight.as_json(report), indent=2)
        if args.json
        else _qa_preflight.format_report(report)
    )
    return 0 if report.passed else 1


def _preflight_notes(
    args: argparse.Namespace, settings: _qa_llm.QaSettings, setup: _qa_consolidate.Setup | None
) -> tuple[str, ...]:
    """The warnings of a preflight that read the dataset. A consolidated preflight checks the cap."""
    if not setup:
        return ()
    if args.benchmark is None or args.dataset is None:
        return ("spend cap not checked: pass --benchmark and --dataset to check the largest case",)
    try:
        plan = load_plan(
            SPECS[args.benchmark],
            smoke=False,
            dataset=args.dataset,
            include_adversarial=args.include_adversarial,
            limit=args.limit,
            seed=args.seed,
            sample_per_type=args.sample_per_type,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RunRefused(f"the dataset file is not in the expected format: {exc!r}") from None
    return (_qa_consolidate.spend_note(plan.cases, settings.reader.model),)


def _arm_differences(
    stored: Mapping[str, Any], manifest: Mapping[str, Any], *, model_difference: bool = False
) -> str | None:
    """The first setting that differs from the source run, leaving out those that an arm may change.

    An arm that declares a model difference may also change the model and the output limit of the
    reader and the judge."""
    fields = _qa_arms.ALLOWED_FIELDS_WITH_MODELS if model_difference else _qa_arms.ALLOWED_FIELDS
    for key in sorted(manifest.keys() - _VOLATILE):
        if key == "recall_deadline" and key not in stored:
            continue
        old, new = stored.get(key), manifest[key]
        if allowed := fields.get(key):
            old, new = (
                {name: value for name, value in block.items() if name not in allowed}
                for block in (old or {}, new)
            )
        if old != new:
            return _differing(key, old, new)
    return None


def _load_setup(
    args: argparse.Namespace,
) -> tuple[_qa_llm.QaSettings | None, _qa_consolidate.Setup | None]:
    """The endpoint settings and the summarizer setup. A smoke run has no endpoint."""
    settings = (
        None
        if args.smoke
        else _qa_llm.load_settings(
            os.environ, reader_effort=args.reader_effort, judge_effort=args.judge_effort
        )
    )
    return settings, _qa_consolidate.plan(settings) if args.consolidate else None


def _derive(
    args: argparse.Namespace,
    spec: Spec,
    plan: Plan,
    settings: _qa_llm.QaSettings | None,
    setup: _qa_consolidate.Setup | None,
) -> int:
    """The --from-run command: copy a finished run into the new run directory. No stage runs."""

    def manifest_for(run: _qa_store.RunDir, stored: Mapping[str, Any]) -> dict[str, Any]:
        key = _resume_key(run, stored, smoke=args.smoke, resume=True)
        preflight = _preflight_state(
            run, settings, key, setup, limits(args), require=args.require_preflight
        )
        manifest = build_manifest(args, spec, plan, settings, key, setup, preflight)
        if built := _built_lookahead(stored):
            manifest["write_path"] = built
        _require_captions("--from-run", stored, manifest)
        _require_ingest("--from-run", stored, manifest)
        _require_speakers("--from-run", stored, manifest)
        _require_shard(
            "--from-run",
            stored,
            manifest,
            "pass --shard I/N of the source run, and none for a source that is no shard",
        )
        if name := _arm_differences(stored, manifest, model_difference=args.allow_model_difference):
            allowed = ", ".join(sorted(_qa_arms.ALLOWED_SETTINGS))
            may = "the reader prompt and the effort options"
            if args.allow_model_difference:
                may = "the reader prompt, the effort options, the models and their output limits"
            raise RunRefused(
                f"--from-run: the setting {name!r} differs from the source run: only {allowed} "
                f"and {may} may differ"
            )
        if args.allow_model_difference and all(
            (stored.get(role) or {}).get("model") == manifest[role]["model"]
            for role in ("reader", "judge")
        ):
            raise RunRefused(
                "--from-run --allow-model-difference: the reader model and the judge model equal "
                "those of the source run. Pass a config with another model, or leave the option out"
            )
        twin_mode = "llm" if setup else "raw"
        if args.only_gate_differs and (why := _qa_arms.twin_write_path_problem(stored, twin_mode)):
            raise RunRefused(f"--from-run --only-gate-differs: {why}")
        if args.only_gate_differs and (names := _qa_arms.twin_differences(stored, manifest)):
            raise RunRefused(
                "--from-run --only-gate-differs: the new run differs from the source run in "
                f"{', '.join(names)}. A twin may differ in the gate only"
            )
        manifest[_qa_reuse_run.KEY] = _qa_reuse_run.skipped(
            "--from-run copies a finished run", len(plan.cases)
        )
        if args.allow_model_difference or stored.get(_qa_arms.MODEL_DIFFERENCE_KEY) is True:
            return {**manifest, _qa_arms.MODEL_DIFFERENCE_KEY: True}
        return manifest

    _qa_arms.derive(
        args.from_run,
        args.out,
        case_ids=[case.user_id for case in plan.cases],
        manifest_for=manifest_for,
    )
    say(f"copied the corpus of {args.from_run} into {args.out}: run the stages there with --resume")
    return 0


def _grid_estimate(
    plan: Plan,
    spec: Spec,
    grid: Sequence[_qa_arms.Cell],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """One row for the corpus and one for each cell. A cell assumes exactly k memories."""
    basis, prices = _basis(args), _prices(args.price_in, args.price_out)
    reader_limit, judge_limit = limits(args)
    rows = []
    for name, k, stages in [
        (_qa_arms.MASTER, _common.RECALL_K, {"ingest"}),
        *((cell.name, _qa_selection.estimate_k(cell.k), {"read", "judge"}) for cell in grid),
    ]:
        estimate = [
            e
            for e in build_estimate(
                plan,
                spec,
                k=k,
                reader_max_tokens=reader_limit,
                consolidate=args.consolidate,
                hook=args.ingest == "hook",
                judge_max_tokens=judge_limit,
                basis=basis,
                prompt_name=args.reader_prompt,
                render=args.render,
                max_chars=args.max_chars,
            )
            if e.stage.split(":")[0] in stages
        ]
        report = _qa_cost.as_dict(estimate, prices, None, basis)
        parts = report["stages"].values()
        rows.append(
            {
                "cell": name,
                "k_assumed": None if name == _qa_arms.MASTER else k,
                "llm_calls": sum(part["llm_calls"] for part in parts),
                "input_tokens": [sum(part["input_tokens"][i] for part in parts) for i in (0, 1)],
                "output_tokens": [sum(part["output_tokens"][i] for part in parts) for i in (0, 1)],
                "cost": report["cost"],
            }
        )
    return rows


async def _run_step(argv: Sequence[str]) -> int:
    """Run one command of a grid in a process of its own and return its exit code.

    A run keeps process state: the settings of the memory package and its engine. A process for
    each step keeps the store of one arm away from the store of the next.
    """
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "memtrunk_benchmarks.qa_bench", *argv
    )
    return await process.wait()


async def _grid(args: argparse.Namespace, tokens: Sequence[str], spec: Spec, plan: Plan) -> int:
    grid = _qa_arms.cells(args.grid_selector, args.grid_k)
    rows = _grid_estimate(plan, spec, grid, args)
    if args.estimate:
        print(json.dumps(rows, indent=2) if args.json else _qa_arms.format_estimate(rows))
        return 0
    say(_qa_arms.format_estimate(rows))
    if not args.smoke:
        if args.max_total_tokens is None:
            raise RunRefused("--grid needs --max-total-tokens: the ceiling of each cell")
        say(
            f"worst case for the cells: {len(grid)} x {args.max_total_tokens:,} = "
            f"{len(grid) * args.max_total_tokens:,} tokens"
        )
        if not (args.yes or os.environ.get(ASSUME_YES_ENV) == "1"):
            raise RunRefused(
                f"read the estimate above, then pass --yes (or set {ASSUME_YES_ENV}=1)"
            )
    if "on" in args.grid_selector:
        args.selection = "on"
        await _qa_selection.preflight(args, ["recall"])

    states = await _qa_arms.run_grid(
        tokens, args.out, grid, _run_step, say, packer_mode=args.packer_mode
    )
    print(_qa_arms.format_states(states))
    return 0 if all(state["state"] == "done" for state in states) else 1


def _grid_checks(
    args: argparse.Namespace, tokens: Sequence[str], parser: argparse.ArgumentParser
) -> None:
    """Refuse the options that a grid cannot use, before any work."""
    if args.out is None:
        parser.error("--grid needs --out: the directory of the master corpus and the cells")
    if args.max_chars is None:
        parser.error("--grid needs --max-chars: one character budget for every cell")
    if args.from_run is not None or args.resume:
        parser.error("--grid makes its own run directories: leave out --from-run and --resume")
    if own := _qa_arms.given(tokens, "--k", "--selection", "--stages"):
        parser.error(f"--grid sets {', '.join(own)} for each cell: leave them out")
    if None in args.grid_k and "on" not in args.grid_selector:
        parser.error("--grid-k none needs the on selector in --grid-selector")


def _check_packer_mode(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Refuse a gate-on run without a packer mode and a packer mode without the gate."""
    gate = "on" if args.selection == "on" or (args.grid and "on" in args.grid_selector) else "off"
    if problem := _qa_selection.packer_mode_problem(gate, args.packer_mode):
        parser.error(problem)


def _check_k_limit(args: argparse.Namespace) -> None:
    """Refuse a k above the largest k that the recall tool accepts, before any stage runs."""
    limit = local_engine_max_k()
    option, values = ("--grid-k", args.grid_k) if args.grid else ("--k", [args.k])
    if above := [value for value in values if value is not None and value > limit]:
        raise RunRefused(
            f"{option} {max(above)} is above {limit}, the largest k that memory_recall accepts. "
            f"Lower it, or raise MEMORY_MCP_MAX_K (at most 200)."
        )


async def amain(
    argv: Sequence[str] | None = None, *, client_options: Mapping[str, Any] | None = None
) -> int:
    parser = _parser()
    tokens = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(tokens)
    if args.render == "product" and args.reader_prompt is not None:
        parser.error(
            "--reader-prompt does not apply with --render product: the product render sends no "
            "reader prompt"
        )
    if args.render != "product" and _qa_selection.row_cap_of(args):
        parser.error(
            "a row cap needs --render product. With the reader render, --max-chars or --selection on "
            "would apply the cap to the recall result. Use --render product, or leave out "
            "--max-row-chars and MEMORY_INJECTION_MAX_ROW_CHARS"
        )
    if args.render != "product" and _qa_selection.row_excerpt_of(args):
        parser.error(
            "the row excerpt needs --render product. With the reader render, no block is rendered "
            "from the question. Use --render product, or leave out --row-excerpt and "
            "MEMORY_INJECTION_ROW_EXCERPT"
        )
    if args.render != "product" and _qa_selection.row_exempt_rows_of(args):
        parser.error(
            "the exempt rows need --render product. With the reader render, no block is rendered "
            "from the rows. Use --render product, or leave out --row-exempt-rows and "
            "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS"
        )
    if _qa_selection.row_exempt_rows_of(args) and not _qa_selection.row_cap_of(args):
        parser.error(
            "the exempt rows need a row cap, because they spare a row from that cap. Add "
            "--max-row-chars, or leave out --row-exempt-rows and "
            "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS"
        )
    if args.selection != "on" and _qa_selection.keep_floor_of(args):
        parser.error(
            "the keep floor needs --selection on. Without the local gate, no row is dropped. "
            "Use --selection on, or leave out --keep-floor and MEMORY_SELECTION_KEEP_FLOOR"
        )
    args.reader_prompt = args.reader_prompt or _qa_llm.DEFAULT_READER_PROMPT
    if os.environ.get(SHELL_ENV) == "1" and (args.grid or args.from_run is not None):
        parser.error(
            "--grid and --from-run make their own run directories: run them directly (MEMTRUNK_QA_VIA_SHELL is set)"
        )
    if not args.grid and (args.grid_selector is not None or args.grid_k is not None):
        parser.error("--grid-selector and --grid-k need --grid")
    args.grid_selector = args.grid_selector or _qa_arms.SELECTORS
    args.grid_k = args.grid_k or (10, 25, 50)
    if args.reuse_preflight and (args.estimate or args.grid or args.preflight):
        parser.error("--reuse-preflight does not combine with --estimate, --grid or --preflight")
    if args.preflight:
        if args.out is None or args.smoke:
            parser.error("--preflight needs --out and no --smoke: it makes real calls")
        _check_packer_mode(args, parser)
        return await _preflight_command(args, client_options or {})
    if args.benchmark is None or not (args.smoke or args.dataset):
        parser.error("--benchmark and one of --smoke or --dataset are required")
    if args.out is None and not (args.estimate or args.smoke):
        parser.error("--out is required unless you pass --estimate or --smoke")
    if args.smoke and (args.reader_effort or args.judge_effort):
        parser.error("--reader-effort and --judge-effort do nothing with --smoke: no model call")
    if args.limit is not None and args.sample_per_type is not None:
        parser.error("use --limit or --sample-per-type, not both")
    if args.k is None and args.selection == "off":
        parser.error(
            "--k none needs --selection on: without the gate no ceiling can bound the rows"
        )
    if args.from_run is not None and args.out is None:
        parser.error("--from-run needs --out: the new run directory")
    if args.only_gate_differs and args.from_run is None:
        parser.error("--only-gate-differs needs --from-run")
    if args.allow_model_difference and args.from_run is None:
        parser.error("--allow-model-difference needs --from-run")
    if args.allow_model_difference and args.only_gate_differs:
        parser.error("--allow-model-difference does not combine with --only-gate-differs")
    if args.shard and args.grid:
        parser.error("--shard cannot combine with --grid")
    if args.consolidation_lookahead > 1 and not args.consolidate:
        parser.error("--consolidation-lookahead needs --consolidate: a raw run makes no digest")
    if args.ingest == "hook" and args.consolidate:
        parser.error(
            "--ingest hook cannot combine with --consolidate: the consolidated hook arm is not "
            "decided yet"
        )
    if args.speakers == "name" and args.benchmark != "locomo":
        parser.error(
            "--speakers name is for LoCoMo only: LongMemEval has a real user and a real assistant"
        )
    if args.speakers == "name" and args.ingest == "hook":
        parser.error(
            "--speakers name cannot combine with --ingest hook: the hook arm stores the real role "
            "of each turn"
        )
    if args.grid:
        _grid_checks(args, tokens, parser)
    _check_packer_mode(args, parser)
    stages = _stages(args.stages, parser)
    spec = SPECS[args.benchmark]
    try:
        _check_k_limit(args)
        if args.dataset is not None and not args.dataset.is_file():
            raise RunRefused("--dataset is not a file")
        try:
            plan = load_plan(
                spec,
                smoke=args.smoke,
                dataset=args.dataset,
                include_adversarial=args.include_adversarial,
                limit=args.limit,
                seed=args.seed,
                sample_per_type=args.sample_per_type,
                shard=args.shard,
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise RunRefused(f"the dataset file is not in the expected format: {exc!r}") from None
        if args.grid:
            return await _grid(args, tokens, spec, plan)
        basis = _basis(args)
        found = _reuse_stores(args, plan, stages)
        coverage: list[str] = []
        settings = setup = None
        if not args.estimate or (found and args.consolidate):
            try:
                settings, setup = _load_setup(args)
            except _qa_llm.QaLlmError as exc:
                if not args.estimate:
                    raise
                found, coverage = None, [f"Reuse coverage is not checked: {exc}."]
        usd = functools.partial(_summarizer_usd, args, spec, plan, basis)
        request = build_manifest(args, spec, plan, settings, None, setup) if found else {}
        view = (
            _qa_reuse_run.consult(
                found[1], request, [case.user_id for case in plan.cases], found[0], usd
            )
            if found
            else None
        )
        decided = _reuse_decided(args.out)
        refusal = (
            [] if decided or args.smoke else _qa_reuse_run.refusal_lines(view, args.reuse, usd)
        )
        build = None if decided else _qa_reuse_run.to_build(view, args.reuse)
        counted = plan if build is None else _restricted(plan, build)
        estimate = _stage_estimate(
            args, spec, plan, stages, k=_qa_selection.estimate_k(args.k), basis=basis, build=build
        )
        prices = _prices(args.price_in, args.price_out)
        note = (
            _qa_consolidate.spend_note(
                counted.cases, os.environ.get("MEMTRUNK_QA_READER_MODEL", "")
            )
            if args.consolidate and counted.cases
            else None
        )
        load = _ingest_load(
            counted, estimate, consolidate=args.consolidate, hook=args.ingest == "hook"
        )
        if args.estimate:
            report = _qa_cost.as_dict(estimate, prices, load, basis)
            report["warnings"] += [note] if note else []
            if args.json:
                report["warnings"] += coverage
                report |= (
                    {
                        _qa_reuse_run.KEY: _qa_reuse_run.block(view, args.reuse)
                        | ({"refusal": refusal} if refusal else {})
                    }
                    if view
                    else {}
                )
                print(json.dumps(report, indent=2))
            else:
                print(
                    "\n".join(
                        [
                            *(_qa_reuse_run.guard_lines(view, args.reuse) if view else []),
                            *refusal,
                            *coverage,
                            _qa_cost.format_estimate(estimate, prices, load, basis),
                            *([note] if note else []),
                        ]
                    )
                )
            return 0
        if refusal:
            raise _qa_reuse_run.NearMatchRefused(refusal)
        if args.reuse_preflight:
            return 0
        await _qa_selection.preflight(args, [] if args.from_run else stages)
        if args.from_run is not None:
            return _derive(args, spec, plan, settings, setup)
        write_path = _qa_consolidate.check_write_path(
            setup,
            os.environ,
            allow_env=args.allow_summarizer_env,
            lookahead=args.consolidation_lookahead,
        )
        if setup and settings and (settings.reader.headers or settings.judge.headers):
            say(
                "note: the extra headers are not sent on the consolidation calls: "
                "the memory package sends none"
            )
        if setup and args.max_total_tokens:
            say(
                "note: --max-total-tokens does not count the consolidation calls: "
                "set a limit on the key too"
            )
        if view and not decided:
            for line in _qa_reuse_run.guard_lines(view, args.reuse):
                say(line)
        if (
            args.reuse == _qa_reuse_run.AUTO
            and not (decided or args.smoke)
            and _reuse_wanted(args, plan, stages)
            and not (found and found[1].holds_dataset(request))
        ):
            for line in _qa_reuse_run.fresh_lines(found[1] if found else None, view):
                say(line)
        if not args.smoke and estimate:
            say(_qa_cost.format_estimate(estimate, prices, load, basis))
            if setup and settings and counted.cases:
                say(_qa_consolidate.spend_note(counted.cases, settings.reader.model))
            if not (args.yes or os.environ.get(ASSUME_YES_ENV) == "1"):
                raise RunRefused(
                    f"read the estimate above, then pass --yes (or set {ASSUME_YES_ENV}=1)"
                )
        with contextlib.ExitStack() as scratch:
            if args.out is None:
                args.out = Path(
                    scratch.enter_context(tempfile.TemporaryDirectory(prefix="memtrunk-qa-"))
                )
            summary = await _run(
                args, spec, plan, stages, settings, client_options or {}, setup, write_path, view
            )
    except _qa_reuse_run.NearMatchRefused as exc:
        for line in exc.lines:
            say(line)
        return _qa_reuse_run.REFUSED_EXIT
    except (
        _qa_llm.QaLlmError,
        _qa_store.StoreError,
        RunRefused,
        _qa_selection.SelectionRefused,
        _qa_reuse_run.ReuseStopped,
    ) as exc:
        say(f"error: {exc}")
        return 1
    if summary is not None:
        print(
            json.dumps(summary, indent=2)
            if args.json
            else format_summary(summary, spec.bench.group_key)
        )
    return 0 if summary is None or summary["complete"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(amain(argv))


if __name__ == "__main__":
    sys.exit(main())
