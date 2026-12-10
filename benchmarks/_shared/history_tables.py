"""Generated tables of the historical runs and of the gold answer notes.

A table of a README or of ``docs/benchmarks.md`` that quotes a historical run is a marked block. This module renders the block
from ``results/history.toml`` and from the committed result directories. ``render_results.py``
writes the blocks and ``verify_results.py`` renders them again and compares them with the text. A
number in such a table is always a number that the committed rows give.

Standard library only.
"""

from __future__ import annotations

import csv
import json
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import bench_stats as stats
import gate_tables
import metrics_build
import tables
from bench_profile import PROFILES, Profile

PREFIX = "historical-"
SPEC_NAME = "history.toml"
NOTES_NAME = "locomo_label_notes.csv"
NOTES_COLUMNS = ("id", "conversation", "category", "kind")
NOTE_KINDS = ("wrong_gold", "unknowable_gold")
GOLD_NOTES_HEADER = ("Kind", "Ids", "multi-hop", "temporal", "open-domain", "single-hop")
Rows = dict[str, dict[str, Any]]


class MissingRun(Exception):
    """A table names a result directory that is not in the folder."""

    def __init__(self, name: str) -> None:
        self.run_id = name if name[:1].isdigit() else f"{PREFIX}{name}"
        super().__init__(f"the result {self.run_id} is missing")


def run_directory(results: Path, name: str) -> Path:
    """The directory of a run. A name that starts with a digit is a canonical run id.

    Any other name is a historical run: the directory is ``historical-<name>``."""
    return results / (name if name[:1].isdigit() else f"{PREFIX}{name}")


ROW_CACHE: dict[tuple[str, int, int], Rows] = {}
PAIR_CACHE: dict[tuple[tuple[bool, bool], ...], stats.Pair | None] = {}


def load_rows(directory: Path, name: str) -> Rows:
    """The rows of a run. A result that is missing raises ``MissingRun``.

    The cache key holds the size and the time of the file, so a changed file loads again."""
    path = directory / stats.QUESTIONS_NAME
    if not path.is_file():
        raise MissingRun(name)
    found = path.stat()
    key = (str(path), found.st_mtime_ns, found.st_size)
    if key not in ROW_CACHE:
        ROW_CACHE[key] = stats.load_questions(directory)
    return ROW_CACHE[key]


def cached_pair(outcomes: Sequence[tuple[bool, bool]]) -> stats.Pair | None:
    """``stats.pair`` with a cache: the same outcomes give the same pair, and the bootstrap is slow."""
    key = tuple(outcomes)
    if key not in PAIR_CACHE:
        PAIR_CACHE[key] = stats.pair(outcomes)
    return PAIR_CACHE[key]


def format_p(value: float) -> str:
    return "< 0.0001" if value < 0.0001 else f"{value:.2g}"


def load_notes(results: Path) -> list[dict[str, str]]:
    path = results / NOTES_NAME
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def notes_problems(results: Path, profile: Profile) -> list[str]:
    """Problems of the notes file: columns, kinds, repeated ids and ids that no run holds."""
    path = results / NOTES_NAME
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != NOTES_COLUMNS:
            return [f"{NOTES_NAME}: the columns must be {', '.join(NOTES_COLUMNS)}"]
        rows = list(reader)
    problems = []
    seen: set[str] = set()
    known = _known_ids(results)
    for row in rows:
        if row["kind"] not in NOTE_KINDS:
            problems.append(f"{NOTES_NAME}: {row['id']} has the unknown kind {row['kind']!r}")
        if row["id"] in seen:
            problems.append(f"{NOTES_NAME}: {row['id']} appears twice")
        seen.add(row["id"])
        if known and row["id"] not in known:
            problems.append(f"{NOTES_NAME}: {row['id']} is in no historical run")
        elif known and known[row["id"]] != row["category"]:
            problems.append(f"{NOTES_NAME}: {row['id']} has another category in the runs")
        if profile.split_of(row["id"]) == "other":
            problems.append(f"{NOTES_NAME}: {row['id']} is not a question id of this benchmark")
    return problems


def _known_ids(results: Path) -> dict[str, str]:
    for directory in (results / f"{PREFIX}d2v3", *sorted(results.glob(f"{PREFIX}*"))):
        if (directory / stats.QUESTIONS_NAME).is_file():
            return {q: str(r["category"]) for q, r in stats.load_questions(directory).items()}
    return {}


def gold_notes_table(results: Path, profile: Profile) -> str:
    notes = load_notes(results)
    counts: dict[str, dict[str, int]] = {kind: {} for kind in NOTE_KINDS}
    for row in notes:
        by_category = counts.setdefault(row["kind"], {})
        by_category[row["category"]] = by_category.get(row["category"], 0) + 1
    body = []
    for kind in NOTE_KINDS:
        by_category = counts[kind]
        body.append(
            [
                f"`{kind}`",
                sum(by_category.values()),
                *(by_category.get(c, 0) for c in profile.categories),
            ]
        )
    body.append(
        [
            "total",
            len(notes),
            *(sum(counts[k].get(c, 0) for k in NOTE_KINDS) for c in profile.categories),
        ]
    )
    return tables.table(GOLD_NOTES_HEADER, body)


def gold_notes_block(benchmark: str, results: Path) -> str:
    begin = f"<!-- results:begin gold-notes benchmark={benchmark} -->"
    table = gold_notes_table(results, PROFILES[benchmark])
    return f"{begin}\n{table}\n<!-- results:end -->"


class Context:
    """The committed runs, the notes and the scope filters that the tables use."""

    def __init__(self, results: Path, profile: Profile) -> None:
        self.results, self.profile = results, profile
        self.cache: dict[str, Rows] = {}
        self.notes = frozenset(row["id"] for row in load_notes(results))

    def rows(self, name: str) -> Rows:
        """The rows of a run. ``a+b`` joins two runs with no question in common."""
        if name not in self.cache:
            merged: Rows = {}
            for part in name.split("+"):
                merged |= load_rows(run_directory(self.results, part), part)
            self.cache[name] = merged
        return self.cache[name]

    def keep(self, scope: str) -> Callable[[str, Mapping[str, Any]], bool]:
        without = scope.endswith(" without notes")
        base = scope.removesuffix(" without notes")

        def accept(identifier: str, row: Mapping[str, Any]) -> bool:
            if without and identifier in self.notes:
                return False
            if base in ("all", "overall", ""):
                return True
            if base in self.profile.splits:
                return self.profile.split_of(identifier) == base
            return bool(row["category"] == base)

        return accept

    def scoped(self, name: str, scope: str) -> Rows:
        accept = self.keep(scope)
        return {q: r for q, r in self.rows(name).items() if accept(q, r)}

    def pair(self, base: str, other: str, scope: str) -> stats.Pair | None:
        """The pair for ``other`` minus ``base`` over the questions that both runs hold."""
        a, b = self.scoped(base, scope), self.scoped(other, scope)
        return cached_pair([(bool(a[q]["correct"]), bool(b[q]["correct"])) for q in a if q in b])


def percent(correct: int, total: int) -> float:
    return correct / total * 100


def acc_text(rows: Rows, *, interval: bool, short: bool = False) -> str:
    total = len(rows)
    right = sum(bool(r["correct"]) for r in rows.values())
    text = f"{percent(right, total):.2f}% ({right:,})"
    if interval:
        low, high = stats.wilson(right, total)
        text += f" [{low:.1f}, {high:.1f}]"
    return text


NOT_RECORDED = "not recorded"


def format_metric(kind: str, node: Any) -> str:
    """One value of ``metrics.json``. ``mpct`` is a fraction as a percent, ``mint`` a count with
    thousands separators, ``mms`` a number with one decimal and ``mshare`` a share with its count
    and its 95% interval. A null prints as ``n/a``."""
    if node is None:
        return "n/a"
    if kind == "mpct":
        return f"{node * 100:.2f}"
    if kind == "mint":
        return f"{node:,}"
    if kind == "mms":
        return f"{node:,.1f}"
    if kind == "mshare":
        low, high = node["ci95"]["low"] * 100, node["ci95"]["high"] * 100
        return f"{node['accuracy'] * 100:.2f}% ({node['correct']:,} of {node['questions']:,}) [{low:.1f}, {high:.1f}]"
    return f"{node:.2f}" if isinstance(node, float) else str(node)


def column(kind: str, args: Sequence[str], row: Mapping[str, str], ctx: Context) -> str:
    scope = row.get("scope", "all")
    if kind == "text":
        return row.get(args[0], "")
    if kind in ("acc", "accs", "ci", "pct"):
        if override := row.get(f"{args[0]}_text"):
            return override
        if not (name := row.get(args[0])):
            return ""
        rows = ctx.scoped(name, scope)
        if kind == "ci":
            low, high = stats.wilson(sum(bool(r["correct"]) for r in rows.values()), len(rows))
            return f"[{low:.1f}, {high:.1f}]"
        if kind == "pct":
            return f"{percent(sum(bool(r['correct']) for r in rows.values()), len(rows)):.2f}"
        return acc_text(rows, interval=kind == "acc")
    if kind == "n":
        return f"{len(ctx.scoped(name, scope)):,}" if (name := row.get(args[0])) else ""
    if kind in ("metric", "mpct", "mint", "mms", "mshare", "mopt"):
        if not (name := row.get(args[0])):
            return ""
        path = run_directory(ctx.results, name) / tables.METRICS_NAME
        node: Any = json.loads(path.read_text("utf-8"))
        try:
            for part in args[1].split("."):
                node = node[int(part)] if isinstance(node, list) else node[part]
        except KeyError:
            if kind == "mopt":
                return NOT_RECORDED
            raise
        return format_metric(
            "mint"
            if kind == "mopt" and isinstance(node, int) and not isinstance(node, bool)
            else kind,
            node,
        )
    if kind in ("diff", "gl", "p"):
        other, base = row.get(args[0]), row.get(args[1])
        if not other or not base:
            return ""
        if (found := ctx.pair(base, other, scope)) is None:
            return ""
        if kind == "diff":
            return f"{found.difference:+.2f} [{found.low:+.2f}, {found.high:+.2f}]"
        return f"{found.gained} / {found.lost}" if kind == "gl" else format_p(found.p_value)
    raise ValueError(f"unknown column kind {kind!r}")


def rows_table(spec: Mapping[str, Any], ctx: Context) -> str:
    types = [t.split(":") for t in spec["types"]]
    body = [[column(t[0], t[1:], row, ctx) for t in types] for row in spec["row"]]
    return tables.table(spec["columns"], body)


def scopes_table(spec: Mapping[str, Any], ctx: Context) -> str:
    header = [spec.get("first", "Scope (questions)"), *spec["names"]]
    body = []
    for scope, name in spec["scopes"]:
        count = len(ctx.scoped(spec["cells"][0], scope))
        row = [f"{name} ({count:,})"]
        for name in spec["cells"]:
            rows = ctx.scoped(name, scope)
            row.append(f"{percent(sum(bool(r['correct']) for r in rows.values()), len(rows)):.2f}")
        body.append(row)
    return tables.table(header, body)


def pairscopes_table(spec: Mapping[str, Any], ctx: Context) -> str:
    header = [
        spec.get("first", "Scope (questions)"), f"{spec['a_name']} %", f"{spec['b_name']} %",
        "Difference, 95% interval", "Gained / lost", "p",
    ]  # fmt: skip
    body = []
    for scope, name in spec["scopes"]:
        found = ctx.pair(spec["a"], spec["b"], scope)
        if found is None:
            continue
        body.append(
            [
                f"{name} ({found.questions:,})", f"{found.accuracy_a:.2f}", f"{found.accuracy_b:.2f}",
                f"{found.difference:+.2f} [{found.low:+.2f}, {found.high:+.2f}]",
                f"{found.gained} / {found.lost}", format_p(found.p_value),
            ]
        )  # fmt: skip
    return tables.table(header, body)


REPEATS_HEADER = (
    "Run", "Tree", "Corpus", "Quiet host", "Other runners", "Correct", "Accuracy %",
    "Gained / lost against the first run", "p",
)  # fmt: skip


def corpus_label(origin: Mapping[str, Any]) -> str:
    """The Corpus cell: the source run, the source shards of a joined twin, the cases loaded from
    finished stores, or an own ingest."""
    if origin["value"]:
        return f"`{origin['value']}`"
    reason = origin["nullReason"] or ""
    if metrics_build.SOURCE_SHARDS_FIELD in reason:
        return "source shards"
    if counts := metrics_build.reuse_counts(reason):
        return f"reused cases ({counts[0]} of {counts[1]})"
    return "own ingest"


def repeats_table(spec: Mapping[str, Any], ctx: Context) -> str:
    """The runs of one preset, then their mean and their range.

    Every run after the first has its paired counts against the first run. The runs must answer
    the same questions."""
    names = spec["runs"]
    body, counts = [], []
    for position, name in enumerate(names):
        directory = run_directory(ctx.results, name)
        metrics = json.loads((directory / tables.METRICS_NAME).read_text("utf-8"))
        tree = json.loads((directory / "run.json").read_text("utf-8"))["tree"][:7]
        corpus = corpus_label(metrics["reproducibility"]["sourceRunId"])
        rows = ctx.rows(name)
        right = sum(bool(r["correct"]) for r in rows.values())
        counts.append((right, len(rows)))
        found = ctx.pair(names[0], name, "all") if position else None
        body.append(
            [
                f"`{name}`", f"`{tree}`", corpus,
                metrics["resources"]["quietHost"]["value"],
                metrics["resources"]["concurrentJobs"]["value"], f"{right:,} of {len(rows):,}",
                f"{percent(right, len(rows)):.2f}",
                f"{found.gained} / {found.lost}" if found else "",
                format_p(found.p_value) if found else "",
            ]
        )  # fmt: skip
    if any(ctx.rows(name).keys() != ctx.rows(names[0]).keys() for name in names):
        raise ValueError("the runs of a repeats table must answer the same questions")
    rights = [right for right, _ in counts]
    shares = [percent(right, total) for right, total in counts]
    body.append(
        [
            f"Mean of {len(names)} runs", "", "", "", "", f"{sum(rights) / len(rights):,.1f}",
            f"{sum(shares) / len(shares):.2f}", "", "",
        ]
    )  # fmt: skip
    body.append(
        [
            "Range, minimum to maximum", "", "", "", "", f"{min(rights):,} to {max(rights):,}",
            f"{min(shares):.2f} to {max(shares):.2f}", "", "",
        ]
    )  # fmt: skip
    return tables.table(REPEATS_HEADER, body)


def delivered(rows: Rows, identifier: str) -> frozenset[int] | None:
    ids = rows.get(identifier, {}).get("delivered_ids")
    return None if ids is None else frozenset(ids)


def agreement_table(spec: Mapping[str, Any], ctx: Context) -> str:
    header = [
        "Pair",
        "Questions",
        "Same recalled rows",
        "Different recalled rows",
        "Flips among the different",
    ]
    body = []
    for row in spec["row"]:
        a, b = ctx.rows(row["a"]), ctx.rows(row["b"])
        same = differ = flips = 0
        for q in a:
            left, right = delivered(a, q), delivered(b, q)
            if q not in b or left is None or right is None:
                continue
            if left == right:
                same += 1
                continue
            differ += 1
            flips += bool(a[q]["correct"]) != bool(b[q]["correct"])
        body.append([row["text"], same + differ, f"{same:,}", differ, flips])
    return tables.table(header, body)


RENDERERS: dict[str, Callable[[Mapping[str, Any], Context], str]] = {
    "rows": rows_table,
    "scopes": scopes_table,
    "pairscopes": pairscopes_table,
    "repeats": repeats_table,
    "agreement": agreement_table,
    **gate_tables.RENDERERS,
}


def load_spec(results: Path) -> dict[str, dict[str, Any]]:
    """The tables of ``history.toml``, by id."""
    path = results / SPEC_NAME
    if not path.is_file():
        return {}
    return {t["id"]: t for t in tomllib.loads(path.read_text(encoding="utf-8")).get("table", [])}


def has_history_runs(results: Path) -> bool:
    """True when ``history.toml`` lists historical runs. A folder with tables only has no page."""
    path = results / SPEC_NAME
    return path.is_file() and bool(tomllib.loads(path.read_text(encoding="utf-8")).get("run"))


def history_page(results: Path, profile: Profile) -> str:
    """The page ``HISTORY.md``: every historical run, its cell name, its accuracy and its section."""
    runs = tomllib.loads((results / SPEC_NAME).read_text(encoding="utf-8")).get("run", [])
    ctx = Context(results, profile)
    body = [
        [
            run["cell"],
            f"`{PREFIX}{run['name']}`",
            acc_text(ctx.rows(run["name"]), interval=True),
            run["section"],
        ]
        for run in runs
    ]
    table = tables.table(
        ("Cell", "Result directory", "Accuracy and 95% interval", "Quoted in the section"), body
    )
    return f"""# Historical runs

Generated by `scripts/render_results.py`. Do not edit.

Each row is a result directory of a run from an older tree. Nobody can repeat these runs exactly. A
field that a run did not record is `null` with a reason, or absent from its rows.

{table}
"""


def history_table(benchmark: str, table_id: str, results: Path) -> str:
    spec = load_spec(results)[table_id]
    return RENDERERS[spec.get("kind", "rows")](spec, Context(results, PROFILES[benchmark]))


def history_block(benchmark: str, table_id: str, results: Path) -> str:
    begin = f"<!-- results:begin history benchmark={benchmark} table={table_id} -->"
    return f"{begin}\n{history_table(benchmark, table_id, results)}\n<!-- results:end -->"
