#!/usr/bin/env python3
"""Turn a local run directory of a benchmark into the committed evidence form.

Usage: export_run.py RUN_DIR --out RESULTS_DIR --run-id ID (--dataset FILE | --smoke)
                     [--benchmark NAME] [--env FILE] [--preset NAME] [--price ROLE=IN,OUT ...] [--redact HOST ...]
                     [--index FILE]

The script reads the run directory and writes ``RESULTS_DIR/ID`` with these files:
``manifest.json``, ``summary.json``, ``run.json``, ``environment.json``, ``questions.jsonl``,
``logs/*.gz``, ``RESULTS.md`` and ``SHA256SUMS``.

``questions.jsonl`` holds one row for each judged question: the id, the category, the split, the
correct flag, the ids of the delivered rows, counts, characters, tokens and the scorer time. It
holds no question text, no answer and no verdict. The script never copies the store, the embeddings,
``read.jsonl``, ``recall.jsonl`` or ``judge.jsonl``.

The script refuses to write when the output is above 2 MB, when it holds a 40-character piece of
any dataset string, or when the run is not complete. The host of the endpoint is replaced by
``llm.example.com`` in every file.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import bench_stats as stats
import metrics_build
import metrics_schema
import run_addendum
import stats_util as su
import tables
from bench_profile import LOCOMO, PROFILES, Profile

EXAMPLE_HOST = "llm.example.com"
WINDOW = 40
HOST_VARIABLES = ("MEMTRUNK_QA_BASE_URL", "MEMTRUNK_QA_JUDGE_BASE_URL")
COPIED = ("manifest.json", "summary.json")
HEX64 = re.compile(r"[0-9a-f]{64}")
HASH_PREFIX = 16
INDEX_COLUMNS = tables.INDEX_COLUMNS
INDEX_HEADER = "| " + " | ".join(INDEX_COLUMNS) + " |\n|" + "---|" * len(INDEX_COLUMNS)
INDEX_BEGIN = "<!-- results:begin index -->"
INDEX_END = "<!-- results:end -->"
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
HOME_PATH = re.compile(
    r"(?<![\w:/.-])(?:/Users/|/home/|/root\b)[^\s\"'<>:,;)\]]*"
    r"|[A-Za-z]:\\{1,2}Users\\{1,2}[^\s\"'<>,;)\]]*"
)
MIN_LINE = 12
ENVIRONMENT_RECORD = "run_env.json"
PRICE = re.compile(r"^(reader|judge|summarizer)=([0-9.]+),([0-9.]+)$")


class ExportError(Exception):
    """The run cannot be exported. The message says why."""


def check_run_id(run_id: str) -> None:
    if not RUN_ID.fullmatch(run_id):
        raise ExportError(
            f"the run id {run_id!r} is not allowed: use letters, digits, '.', '_' and '-', "
            "and start with a letter or a digit"
        )


def remove_child(parent: Path, name: str) -> None:
    """Delete the directory ``parent/name``. It refuses anything that is not a direct child."""
    if not name or name in (".", "..") or any(mark in name for mark in "/\\\x00"):
        raise ExportError(f"refusing to delete {name!r}: it is not the name of a direct child")
    target = parent / name
    if target.is_symlink():
        raise ExportError(f"{target.name} is a symbolic link: remove it yourself, then run again")
    if target.resolve().parent != parent.resolve():
        raise ExportError(f"refusing to delete {target}: it is not inside {parent}")
    if target.exists():
        shutil.rmtree(target)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stats.jsonl_lines(path.read_text(encoding="utf-8"))]


def host_of(url: str) -> str | None:
    return urlsplit(url).hostname


def endpoint_hosts(extra: Iterable[str] = ()) -> list[str]:
    """The hosts to hide: the ones named by the environment and by ``--redact``."""
    hosts = [host_of(os.environ.get(name, "")) for name in HOST_VARIABLES]
    return sorted({host for host in (*hosts, *extra) if host and host != EXAMPLE_HOST})


def redact(text: str, hosts: Iterable[str]) -> str:
    for host in hosts:
        text = text.replace(host, EXAMPLE_HOST)
    return text


def scrub_paths(text: str, run_dir: Path) -> str:
    """Replace the run directory and the home directory, so a log names no local path."""
    places = [
        (str(run_dir.resolve()), "<run-dir>"),
        (str(run_dir), "<run-dir>"),
        (str(Path.home()), "~"),
    ]
    for place, marker in sorted(places, key=lambda pair: -len(pair[0])):
        if place not in ("", "/"):
            text = text.replace(place, marker)
    return HOME_PATH.sub("<path>", text)


def strings_of(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from strings_of(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings_of(item)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        yield from strings_of(dataclasses.asdict(value))


def load_dataset(
    dataset: Path | None, *, smoke: bool, profile: Profile = LOCOMO
) -> tuple[dict[str, str], list[str]]:
    """The category of every question id and the dataset strings of 12 characters or more."""
    from memtrunk_benchmarks import qa_bench  # noqa: PLC0415 -- needs the installed package

    spec = qa_bench.SPECS[profile.qa_benchmark]
    plan = qa_bench.load_plan(
        spec,
        smoke=smoke,
        dataset=dataset,
        include_adversarial=True,
        limit=None,
        seed=0,
    )
    buckets = {item.id: item.bucket for item in plan.items}
    source = spec.bench.smoke() if smoke else json.loads(Path(str(dataset)).read_text("utf-8"))
    texts = {text for text in strings_of(source) if len(text) >= MIN_LINE}
    return buckets, sorted(texts)


def question_types(
    dataset: Path | None, *, smoke: bool, profile: Profile = LOCOMO
) -> dict[str, str]:
    """The question type of every id, for a benchmark whose abstention bucket hides its type.

    LongMemEval scores its abstention questions inside their original type. The bucket of a
    question names ``abstention`` there, so the type comes from the dataset by the question id."""
    if profile.name != "longmemeval":
        return {}
    from memtrunk_benchmarks import longmemeval_bench  # noqa: PLC0415 -- needs the package

    entries = (
        longmemeval_bench.smoke_entries()
        if smoke
        else json.loads(Path(str(dataset)).read_text("utf-8"))
    )
    return {f"longmemeval-{e['question_id']}#0": e["question_type"] for e in entries}


def collapse(text: str) -> str:
    return " ".join(text.split())


def leaked_line(output: str, dataset_strings: Iterable[str]) -> str | None:
    """A whole line of the output that equals a dataset string of 12 to 39 characters."""
    shorts = {text for text in dataset_strings if MIN_LINE <= len(text) < WINDOW}
    shorts |= {collapse(text) for text in shorts}
    return next((line for raw in output.splitlines() if (line := collapse(raw)) in shorts), None)


def leaked_piece(output: str, dataset_strings: Iterable[str]) -> str | None:
    """A 40-character piece of a dataset string that the output holds, or None."""
    for form in (output, collapse(output)):
        if len(form) < WINDOW:
            continue
        seen = {hash(form[i : i + WINDOW]) for i in range(len(form) - WINDOW + 1)}
        for text in dataset_strings:
            for variant in {text, collapse(text)}:
                for i in range(len(variant) - WINDOW + 1):
                    if hash(piece := variant[i : i + WINDOW]) in seen and piece in form:
                        return piece
    return None


def delivery_cells(recall: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "delivered_ids": recall.get("deliveredIds"),
        "delivered": recall.get("deliveredCount"),
        "pool": recall.get("poolSize"),
        "kept": recall.get("keptCount"),
        "formatted_chars": recall.get("formattedChars"),
        "reader_chars": recall.get("readerChars"),
        "scorer_ms": recall.get("scorerMs"),
        "gold_total": recall.get("goldTotal"),
        "gold_kept": recall.get("goldKept"),
    }


def run_kind(run_dir: Path) -> str:
    """``retrieval`` for a run of the retrieval bench, else ``qa``."""
    return "retrieval" if (run_dir / "retrieval.jsonl").is_file() else "qa"


def check_bucket(identifier: str, buckets: Mapping[str, str]) -> None:
    if identifier not in buckets:
        raise ExportError(f"the run holds the question {identifier}, the dataset does not")


def question_rows(
    run_dir: Path,
    buckets: Mapping[str, str],
    profile: Profile = LOCOMO,
    types: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """The scored rows. A retrieval run counts only the questions that name gold evidence."""
    types = types or {}
    recalls = {row["id"]: row for row in read_jsonl(run_dir / "recall.jsonl")}
    rows = []
    if run_kind(run_dir) == "retrieval":
        for scored in read_jsonl(run_dir / "retrieval.jsonl"):
            identifier = scored["id"]
            check_bucket(identifier, buckets)
            if scored["abstain"]:
                continue
            rows.append(
                {
                    "id": identifier,
                    "category": buckets[identifier],
                    "split": profile.split_of(identifier),
                    "correct": bool(scored["hit5"]),
                    "all5": bool(scored["all5"]),
                    "rr": scored["rr"],
                    "ndcg10": scored["ndcg10"],
                    "ranked": scored["ranked"],
                    "recalled_tokens": scored["recalledTokens"],
                    "haystack_tokens": scored["haystackTokens"],
                    **delivery_cells(recalls.get(identifier, {})),
                }
            )
        return rows
    reads = {row["id"]: row for row in read_jsonl(run_dir / "read.jsonl")}
    for judged in read_jsonl(run_dir / "judge.jsonl"):
        identifier = judged["id"]
        check_bucket(identifier, buckets)
        read, recall = reads.get(identifier, {}), recalls.get(identifier, {})
        rows.append(
            {
                "id": identifier,
                "category": buckets[identifier],
                "split": profile.split_of(identifier),
                **({"question_type": types[identifier]} if types else {}),
                "correct": bool(judged["correct"]),
                **delivery_cells(recall),
                "reader_tokens": [read.get("prompt_tokens"), read.get("completion_tokens")],
                "judge_tokens": [judged.get("prompt_tokens"), judged.get("completion_tokens")],
            }
        )
    return rows


def abstention_rows(
    run_dir: Path, buckets: Mapping[str, str], types: Mapping[str, str]
) -> list[dict[str, Any]]:
    """The support proxy of the abstention questions of a retrieval run. Ids and flags only."""
    rows = []
    for scored in read_jsonl(run_dir / "retrieval.jsonl"):
        if scored["abstain"]:
            check_bucket(scored["id"], buckets)
            rows.append(
                {
                    "id": scored["id"],
                    "question_type": types.get(scored["id"]),
                    "unsupported": bool(scored["unsupported"]),
                }
            )
    return rows


HISTORICAL_DROPPED = frozenset({"delivered_ids", "reader_tokens", "judge_tokens"})


def redact_header_names(text: str) -> str:
    """Replace each name in ``extra_header_names`` of a manifest by ``<redacted>``."""

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            return {
                key: ["<redacted>"] * len(value)
                if key == "extra_header_names" and isinstance(value, list)
                else walk(value)
                for key, value in node.items()
            }
        return [walk(item) for item in node] if isinstance(node, list) else node

    try:
        data = json.loads(text)
    except ValueError:
        return text
    return json.dumps(walk(data), indent=2) + "\n"


def compact_row(row: Mapping[str, Any], *, keep_delivered_ids: bool = False) -> dict[str, Any]:
    """A row of a historical run without its null fields, the delivered ids and the token pairs.

    A field that the run did not record is absent, and ``metrics.json`` says why. The delivered ids
    and the token pairs stay out to keep the result small. The counts, and the token statistics in
    ``metrics.json``, stay."""
    dropped = HISTORICAL_DROPPED - {"delivered_ids"} if keep_delivered_ids else HISTORICAL_DROPPED
    return {k: v for k, v in row.items() if v is not None and k not in dropped}


def parse_prices(options: Sequence[str]) -> dict[str, tuple[float, float]]:
    prices = {}
    for option in options:
        if not (match := PRICE.match(option)):
            raise ExportError(
                f"--price needs ROLE=IN,OUT with a reader, judge or summarizer role: {option!r}"
            )
        prices[match[1]] = (float(match[2]), float(match[3]))
    return prices


def accuracy_table(
    run_id: str,
    rows: Sequence[Mapping[str, Any]],
    profile: Profile = LOCOMO,
    kind: str = "qa",
    held: Sequence[Mapping[str, Any]] = (),
) -> str:
    counted, measure = (
        ("Hits", "Recall_any@5 %") if kind == "retrieval" else ("Correct", "Accuracy %")
    )
    lines = [
        f"<!-- results:begin accuracy run={run_id} -->",
        f"| Scope | Questions | {counted} | {measure} | Wilson low % | Wilson high % |",
        "|---|---|---|---|---|---|",
    ]
    for scope, (total, right) in stats.accuracy_rows(rows, profile).items():
        low, high = stats.wilson(right, total)
        lines.append(
            f"| {scope} | {total} | {right} | {right / total * 100:.2f} | {low:.1f} | {high:.1f} |"
        )
    if kind == "retrieval":
        counts = stats.retrieval_counts(rows, held)
        means = stats.retrieval_means(rows)
        for scope in ("recall_all@5", "ndcg@10", "mrr", "abstention proxy"):
            if scope in means:
                lines.append(f"| {scope} | {len(rows)} | - | {means[scope] * 100:.2f} | - | - |")
            elif scope in counts:
                total, right = counts[scope]
                low, high = stats.wilson(right, total)
                lines.append(
                    f"| {scope} | {total} | {right} | {right / total * 100:.2f} | {low:.1f} | {high:.1f} |"
                )
    if (average := stats.task_averaged(rows)) is not None:
        lines.append(f"| task-averaged | {len(rows)} | - | {average:.2f} | - | - |")
    return "\n".join([*lines, "<!-- results:end -->"])


HISTORICAL_NOTE = (
    "yes. This run came from an older tree. Nobody can repeat it exactly. "
    "A field that the run did not record is null with the reason `not recorded`."
)
CAVEAT = (
    "This is one run. The score moves by about 5 percent of the questions between two identical runs. "
    "The files of this directory hold no question text, no answer and no verdict. The latency "
    "numbers come from in-process timers, and the latency of an LLM host is network-bound. A latency "
    "run needs a quiet host: see `resources.quietHost`."
)


def model_difference_line(metrics: Mapping[str, Any]) -> str:
    """A header line for a run that copies a corpus and reads it with other models than its source."""
    if tables.model_difference(metrics):
        return "- Models: other than the source run, which `reproducibility.sourceRunId` names\n"
    return ""


def partial_line(metrics: Mapping[str, Any]) -> str:
    """A header line for a partial run: the shards and the questions that it holds."""
    if label := (metrics["run"].get("subset") or {}).get("partial"):
        return su.partial_notice(label)
    return ""


def results_markdown(
    run_id: str,
    run: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    profile: Profile = LOCOMO,
    held: Sequence[Mapping[str, Any]] = (),
) -> str:
    blocks = "\n\n".join(
        f"### {section}\n\n{tables.metrics_block(run_id, metrics, section)}"
        for section in tables.SECTIONS
    )
    return f"""# Result {run_id}

Generated by `export_run.py`. Do not edit. Run `verify_results.py --run <this directory>` to check it.

- Preset: `{run["preset"]}` (mode `{run["mode"]}`)
- Date (UTC): {run["date"]}
- Tree: `{run["tree"]}`
- Reader: `{run["models"]["reader"]}`
- Judge: `{run["models"]["judge"]}`
{model_difference_line(metrics)}{partial_line(metrics)}- Dataset hash: `{run["dataset_sha256_prefix"]}`
- Smoke run (offline, stub models): {"yes" if run["smoke"] else "no"}
- Historical run: {HISTORICAL_NOTE if run.get("historical") else "no"}

## Scores

{accuracy_table(run_id, rows, profile, run.get("kind", "qa"), held)}

## Metrics

The file `metrics.json` holds every number below. Its schema is `benchmarks/_shared/metrics.schema.json`.

{blocks}

{CAVEAT}
"""


def tree_label(env: Mapping[str, Any]) -> str:
    git = env.get("git") or {}
    commit = git.get("commit") or "unknown"
    return f"{commit}-dirty" if git.get("dirty") else str(commit)


def run_record(
    run_id: str,
    manifest: Mapping[str, Any],
    summary: Mapping[str, Any],
    env: Mapping[str, Any],
    preset: str,
    mode: str,
    kind: str = "qa",
    *,
    historical: bool = False,
) -> dict[str, Any]:
    started = (manifest.get("timing") or {}).get("started_at") or ""
    models = (
        {role: "none" for role in ("reader", "judge")}
        if kind == "retrieval"
        else {role: manifest[role]["model"] for role in ("reader", "judge")}
    )
    return {
        "run_id": run_id,
        "kind": kind,
        "preset": preset,
        "mode": mode,
        "date": started[:10],
        "smoke": bool(summary.get("smoke")),
        "historical": historical,
        "tree": tree_label(env),
        "models": models,
        "dataset_sha256_prefix": str((manifest.get("dataset") or {}).get("sha256", ""))[:16],
    }


def run_mode(manifest: Mapping[str, Any], preset: str) -> str:
    """The write-path mode that the runner recorded. Older runs fall back to the settings."""
    if mode := (manifest.get("write_path") or {}).get("mode"):
        return str(mode)
    consolidated = (manifest.get("memory") or {}).get("consolidation") == "on"
    return "llm" if consolidated else tables.mode_of_preset(preset)


def index_row(
    run: Mapping[str, Any], rows: Iterable[Mapping[str, Any]], metrics: Mapping[str, Any]
) -> str:
    total, right = stats.accuracy_rows(rows)["overall"]
    low, high = stats.wilson(right, total)
    extra = tables.index_extras(metrics)
    cells = [
        f"[{run['run_id']}]({run['run_id']}/RESULTS.md)", run["date"], run["preset"], extra["Mode"],
        str(total), str(right), f"{right / total * 100:.2f}", f"{low:.1f}", f"{high:.1f}",
        run["models"]["reader"], run["models"]["judge"], extra["Write-path LLM calls"],
        extra["Write-path cost USD"], extra["Total cost USD"], extra["Recall p50 ms"],
        extra["Recall p95 ms"], extra["Subset"], run["tree"],
    ]  # fmt: skip
    return "| " + " | ".join(tables.cell(c) for c in cells) + " |"


def append_index(path: Path, run_id: str, row: str) -> None:
    """Put the row of a run into the index. A row of the same run id is replaced."""
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    if INDEX_BEGIN not in text:
        text += f"{INDEX_BEGIN}\n{INDEX_HEADER}\n{INDEX_END}\n"
    lines = [line for line in text.splitlines() if not line.startswith(f"| [{run_id}]")]
    lines.insert(lines.index(INDEX_END), row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_gzip(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def write_sums(directory: Path) -> None:
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(directory).as_posix()}"
        for p in files
    ]
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def output_texts(directory: Path) -> Iterator[tuple[str, str]]:
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        raw = path.read_bytes()
        text = gzip.decompress(raw) if path.suffix == ".gz" else raw
        yield path.relative_to(directory).as_posix(), text.decode("utf-8", errors="replace")


def export(
    run_dir: Path,
    out_root: Path,
    run_id: str,
    *,
    dataset: Path | None,
    smoke: bool,
    env: Mapping[str, Any],
    preset: str,
    prices: Mapping[str, tuple[float, float]],
    hosts: Sequence[str],
    preset_args: Sequence[str] = (),
    preset_env: Mapping[str, str] | None = None,
    profile: Profile = LOCOMO,
    historical: bool = False,
    keep_delivered_ids: bool = False,
) -> Path:
    """Write the committed form of a run. Returns the result directory.

    With ``historical`` the run is marked as a run of an older tree. It stays in the folder as
    history: nobody can repeat it exactly, and a field that it did not record is null."""
    check_run_id(run_id)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if not summary.get("complete") or not (run_dir / "DONE").is_file():
        raise ExportError("the run is not complete: finish it before the export")
    buckets, dataset_strings = load_dataset(dataset, smoke=smoke, profile=profile)
    types = question_types(dataset, smoke=smoke, profile=profile)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if "shard" in manifest:
        raise ExportError(
            f"this run is shard {manifest['shard']['index']}/{manifest['shard']['count']} and holds "
            "part of the questions: join the shards with python -m memtrunk_benchmarks.merge_shards, "
            "then export the merged run"
        )
    kind = run_kind(run_dir)
    rows = question_rows(run_dir, buckets, profile, types)
    held_rows = abstention_rows(run_dir, buckets, types) if kind == "retrieval" else []
    if not rows:
        raise ExportError("the run has no judged question")
    try:
        addendum = run_addendum.load(run_dir)
    except ValueError as exc:
        raise ExportError(f"{run_addendum.NAME} is not valid JSON ({exc})") from exc
    if addendum is not None and (
        found := run_addendum.problems(addendum)
        or run_addendum.consistency_problems(addendum, manifest)
    ):
        raise ExportError(f"{run_addendum.NAME}: " + "; ".join(found))
    mode = run_mode(manifest, preset)
    run = run_record(run_id, manifest, summary, env, preset, mode, kind, historical=historical)
    metrics = metrics_build.build_metrics(
        run_dir, rows, run_id=run_id, benchmark=profile.name, mode=mode, preset=preset, env=env,
        prices={role: list(pair) for role, pair in prices.items()},
        abstention_reason=profile.abstention_reason, preset_args=preset_args, preset_env=preset_env,
        abstention_bucket=profile.abstention_bucket, historical=historical,
    )  # fmt: skip
    if problems := metrics_schema.metrics_problems(metrics):
        raise ExportError("metrics.json does not match its schema: " + "; ".join(problems[:5]))
    if (record := run_dir / ENVIRONMENT_RECORD).is_file():
        run["runner_environment"] = json.loads(record.read_text(encoding="utf-8"))

    final = out_root / run_id
    if final.is_symlink():
        raise ExportError(f"{final.name} is a symbolic link: remove it yourself, then run again")
    out_root.mkdir(parents=True, exist_ok=True)
    staging = out_root / f".staging-{run_id}"
    remove_child(out_root, staging.name)
    staging.mkdir()
    try:
        for name in COPIED:
            text = scrub_paths((run_dir / name).read_text(encoding="utf-8"), run_dir)
            text = redact(text, hosts)
            if historical:
                # A run that nobody can repeat keeps no full-length hash and no header name of
                # the gateway that it used. A normal run keeps the bytes of its manifest, because
                # a twin run records the hash of that file.
                text = HEX64.sub(lambda match: match.group(0)[:HASH_PREFIX], text)
                text = redact_header_names(text)
            (staging / name).write_text(text, encoding="utf-8")
        if addendum is not None:
            (staging / run_addendum.NAME).write_text(
                json.dumps(addendum, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        (staging / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        (staging / tables.METRICS_NAME).write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        (staging / "environment.json").write_text(
            redact(json.dumps(env, indent=2, sort_keys=True), hosts) + "\n", encoding="utf-8"
        )
        written = (
            [compact_row(row, keep_delivered_ids=keep_delivered_ids) for row in rows]
            if historical
            else rows
        )
        questions = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in written)
        (staging / stats.QUESTIONS_NAME).write_text(questions, encoding="utf-8")
        if kind == "retrieval":
            held = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in held_rows)
            (staging / stats.ABSTENTION_NAME).write_text(held, encoding="utf-8")
        for log in sorted(run_dir.glob("*.log")):
            text = scrub_paths(log.read_text(encoding="utf-8", errors="replace"), run_dir)
            write_gzip(staging / "logs" / f"{log.name}.gz", redact(text, hosts))
        (staging / "RESULTS.md").write_text(
            results_markdown(run_id, run, rows, metrics, profile, held_rows), encoding="utf-8"
        )
        write_sums(staging)
        for name, text in output_texts(staging):
            if piece := leaked_piece(text, dataset_strings) or leaked_line(text, dataset_strings):
                raise ExportError(f"{name} holds dataset text (a piece of {len(piece)} characters)")
            if leaked := [host for host in hosts if host in text]:
                raise ExportError(f"{name} still names the host {leaked[0]!r}")
        size = sum(p.stat().st_size for p in staging.rglob("*") if p.is_file())
        if size > stats.RESULT_MAX_BYTES:
            raise ExportError(f"the output is {size} bytes, above the budget of 2 MB")
        remove_child(out_root, final.name)
        staging.rename(final)
    except BaseException:
        remove_child(out_root, staging.name)
        raise
    return final


def main(argv: Sequence[str] | None = None, default_benchmark: str = "locomo") -> int:
    parser = argparse.ArgumentParser(description="Export a run in the committed evidence form.")
    parser.add_argument("--benchmark", choices=sorted(PROFILES), default=default_benchmark)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="the results directory")
    parser.add_argument("--run-id", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--smoke", action="store_true")
    parser.add_argument("--env", type=Path, help="the JSON of collect_env.py")
    parser.add_argument("--preset", default="custom")
    parser.add_argument("--price", action="append", default=[], metavar="ROLE=IN,OUT")
    parser.add_argument("--redact", action="append", default=[], metavar="HOST")
    parser.add_argument("--index", type=Path, help="append a row to this INDEX.md")
    parser.add_argument(
        "--historical", action="store_true", help="mark the run as a run of an older tree"
    )
    parser.add_argument(
        "--keep-delivered-ids",
        action="store_true",
        help="keep the delivered ids of a historical run (they make the result larger)",
    )
    args = parser.parse_args(argv)
    try:
        env = json.loads(args.env.read_text(encoding="utf-8")) if args.env else {}
        final = export(
            args.run_dir,
            args.out,
            args.run_id,
            dataset=args.dataset,
            smoke=args.smoke,
            env=env,
            preset=args.preset,
            prices=parse_prices(args.price),
            hosts=endpoint_hosts(args.redact),
            profile=PROFILES[args.benchmark],
            historical=args.historical,
            keep_delivered_ids=args.keep_delivered_ids,
        )
        if args.index:
            run = json.loads((final / "run.json").read_text(encoding="utf-8"))
            metrics = tables.load_metrics(final) or {}
            append_index(
                args.index,
                args.run_id,
                index_row(run, stats.load_questions(final).values(), metrics),
            )
    except (ExportError, OSError, ValueError, KeyError) as exc:
        print(f"export_run: {exc}", file=sys.stderr)
        return 1
    print(f"exported {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
