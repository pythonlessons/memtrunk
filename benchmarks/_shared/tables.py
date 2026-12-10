"""Markdown tables for the metrics bundle, shared by every benchmark folder.

Each renderer is a pure function of ``metrics.json``. ``verify_results.py`` renders a table again
and compares it with the text in the Markdown file, so a table cannot drift from its data.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import metrics_schema
from stats_util import STAT_FIELDS, is_scalar, is_stat, selection_subset

METRICS_NAME = "metrics.json"


def missing_file_message(exc: FileNotFoundError) -> str:
    """One line that names the result directory and the file that a failed read lacked."""
    if not exc.filename:
        return "a result file is missing"
    path = Path(str(exc.filename))
    return f"the result {path.parent.name} lacks {path.name}"


SECTIONS = {
    "latency": "latencyMs",
    "size": "size",
    "cost": "cost",
    "calls": "calls",
    "store": "store",
    "resources": "resources",
    "reproducibility": "reproducibility",
}
MODE_HEADER = (
    "Mode", "Preset", "Questions", "Accuracy %", "95 percent interval", "Write-path LLM calls",
    "Write-path cost USD", "Reader and judge cost USD", "Total cost USD", "Recall p50 / p95 ms", "Run",
)  # fmt: skip
NO_RUN = "no run yet"
LATENCY_NOTE = " (host not quiet)"
LOAD_UNKNOWN = " (host load unknown)"


def cell(text: Any) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def number(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "null" if value is None else str(value).lower()
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def leaf_text(node: Any) -> str:
    """The text of one leaf of a metrics section."""
    if is_stat(node):
        if not node["count"]:
            return f"n=0 (null: {node['nullReason']})"
        text = f"n={node['count']} " + " ".join(
            f"{name}={number(node[name])}" for name in STAT_FIELDS
        )
        if node["approximate"]:
            text += " (approximate: bucket resolution 5 percent)"
        return text + (f" (null fields: {node['nullReason']})" if node["nullReason"] else "")
    if is_scalar(node):
        if node["value"] is None:
            return f"null ({node['nullReason']})"
        return leaf_text(node["value"])
    if isinstance(node, Mapping):
        return ", ".join(f"{k} {number(v)}" for k, v in node.items()) or "none"
    if isinstance(node, list):
        return "[" + ", ".join(number(v) for v in node) + "]"
    return number(node) if not isinstance(node, str) else node


def flatten(node: Any, path: str = "") -> list[tuple[str, Any]]:
    if is_stat(node) or is_scalar(node) or not isinstance(node, Mapping) or not node:
        return [(path, node)]
    out: list[tuple[str, Any]] = []
    for key, value in node.items():
        out += flatten(value, f"{path}.{key}" if path else key)
    return out


def metric_rows(metrics: Mapping[str, Any], section: str) -> list[tuple[str, str]]:
    return [(path, leaf_text(node)) for path, node in flatten(metrics[SECTIONS[section]])]


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def metrics_block(run_id: str, metrics: Mapping[str, Any], section: str) -> str:
    body = table(("Metric", "Value"), [(f"`{p}`", v) for p, v in metric_rows(metrics, section)])
    return f"<!-- results:begin metrics run={run_id} section={section} -->\n{body}\n<!-- results:end -->"


def load_metrics(directory: Path) -> dict[str, Any] | None:
    path = directory / METRICS_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def valid_metrics(directory: Path) -> dict[str, Any] | None:
    """The metrics of a run directory, or None when the file is missing, broken or off schema."""
    try:
        metrics = load_metrics(directory)
        manifest_path = directory / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        )
    except ValueError:
        return None
    if metrics is None or metrics_schema.metrics_problems(metrics):
        return None
    # A metrics.json of an older run holds no subset for a per-bucket sample. The manifest of the
    # run names it, so the tables show the sample without a change to the committed metrics.json.
    if not metrics["run"]["subset"]:
        metrics["run"]["subset"] = selection_subset(manifest)
    return metrics


def usd_text(node: Mapping[str, Any]) -> str:
    """Two decimals, and four below 0.01 so that a small cost does not show as 0.00."""
    value = node["value"]
    if value is None:
        return "n/a"
    return f"{value:.2f}" if value == 0 or value >= 0.01 else f"{value:.4f}"


def reader_judge_usd(metrics: Mapping[str, Any]) -> str:
    stages = metrics["cost"]["stages"]
    parts = [stages[name]["usd"]["value"] for name in ("reader", "judge")]
    return "n/a" if None in parts else usd_text({"value": sum(parts)})


def recall_cells(metrics: Mapping[str, Any]) -> tuple[str, str]:
    node = metrics["latencyMs"]["recallEndToEnd"]
    if node["p50"] is None or node["p95"] is None:
        return "n/a", "n/a"
    return f"{node['p50']:.1f}", f"{node['p95']:.1f}"


def count_text(node: Mapping[str, Any]) -> str:
    return "n/a" if node["value"] is None else str(node["value"])


def subset_text(metrics: Mapping[str, Any]) -> str:
    subset = metrics["run"]["subset"]
    if not subset:
        return "none"
    return ", ".join(f"{k}: {v}" if k == "partial" else f"{k} {v}" for k, v in subset.items())


def quiet_note(metrics: Mapping[str, Any]) -> str:
    quiet = metrics["resources"]["quietHost"]["value"]
    return LATENCY_NOTE if quiet is False else (LOAD_UNKNOWN if quiet is None else "")


OTHER_MODELS = " (other models than its source)"
STRONGER_SUFFIX = "-stronger"


def mode_of_preset(preset: str) -> str:
    """Raw mode: no LLM call in the write path. The names ``raw``, ``*-raw``, ``*-raw-chat``, ``*-raw-score`` and ``retrieval-*``."""
    return (
        "raw"
        if preset.endswith(("-raw", "-raw-chat", "-raw-score"))
        or preset.split("-")[0] in ("raw", "retrieval")
        else "llm"
    )


def mode_row(preset: str, found: tuple[str, Mapping[str, Any]] | None) -> list[str]:
    mode = mode_of_preset(preset)
    if found is None:
        return [mode, f"`{preset}`", NO_RUN, *["-"] * 8]
    run_id, metrics = found
    overall = metrics["scores"]["overall"]
    ci = overall["ci95"]
    interval = "-" if not ci else f"{ci['low'] * 100:.1f} to {ci['high'] * 100:.1f}"
    p50, p95 = recall_cells(metrics)
    questions = str(overall["questions"])
    if metrics["run"]["subset"]:
        questions += f" (subset: {subset_text(metrics)})"
    accuracy = "-" if overall["accuracy"] is None else f"{overall['accuracy'] * 100:.2f}"
    label = f"`{preset}`{OTHER_MODELS * model_difference(metrics)}"
    return [
        metrics["run"]["mode"], label, questions, accuracy, interval,
        count_text(metrics["calls"]["writePathLlmCalls"]),
        usd_text(metrics["cost"]["stages"]["ingestSummarizer"]["usd"]), reader_judge_usd(metrics),
        usd_text(metrics["cost"]["totalUsd"]), f"{p50} / {p95}{quiet_note(metrics)}", f"`{run_id}`",
    ]  # fmt: skip


def model_difference(metrics: Mapping[str, Any]) -> bool:
    """True for a run that read and judged with other models than the run whose corpus it copies."""
    return metrics["reproducibility"].get("modelDifference") is True


def is_partial(metrics: Mapping[str, Any]) -> bool:
    """True for a run that holds the questions of some shards only."""
    return "missingShards" in metrics["reproducibility"]


def pinned_runs(results: Path) -> dict[str, str]:
    """The runs that ``history.toml`` pins to a preset, in the table ``pinned_runs``.

    A pinned run shows in the modes table instead of the newest run of its preset. A repeat run of
    a preset can then stay committed without taking the place of the run that the README quotes."""
    path = results / "history.toml"
    if not path.is_file():
        return {}
    pinned = tomllib.loads(path.read_text(encoding="utf-8")).get("pinned_runs", {})
    return {str(preset): str(run) for preset, run in pinned.items()}


def select_runs(
    results: Path, presets: Sequence[str]
) -> dict[str, tuple[str, dict[str, Any]] | None]:
    """The newest committed run of each preset, or the pinned run. Smoke runs do not count.

    A run with other models than its source never counts as the newest run. Only a pin shows it,
    so a stronger-model run cannot take the place of a headline row by accident. A partial run,
    which lacks the questions of a shard, follows the same rule, and its row carries the label."""
    found: dict[str, tuple[str, dict[str, Any]] | None] = dict.fromkeys(presets)
    if not results.is_dir():
        return found
    for preset, run in pinned_runs(results).items():
        metrics = valid_metrics(results / run)
        if (
            metrics is None
            or metrics["run"]["preset"] != preset
            or metrics["run"]["smoke"]
            or metrics["run"].get("historical", False)
        ):
            raise ValueError(
                f"pinned_runs: {run} is not a valid committed run of the preset {preset}"
            )
        if model_difference(metrics) and not preset.endswith(STRONGER_SUFFIX):
            raise ValueError(
                f"pinned_runs: {run} has other models than its source, "
                f"so the preset {preset} cannot show it"
            )
        if preset in found:
            found[preset] = (run, metrics)
    for directory in sorted((p for p in results.iterdir() if p.is_dir()), reverse=True):
        metrics = valid_metrics(directory)
        if (
            not metrics
            or metrics["run"]["smoke"]
            or metrics["run"].get("historical", False)
            or model_difference(metrics)
            or is_partial(metrics)
        ):
            continue
        preset = metrics["run"]["preset"]
        if preset in found and found[preset] is None:
            found[preset] = (directory.name, metrics)
    return found


def modes_table(results: Path, presets: Sequence[str]) -> str:
    chosen = select_runs(results, presets)
    return table(MODE_HEADER, [mode_row(preset, chosen[preset]) for preset in presets])


def modes_block(benchmark: str, presets: Sequence[str], results: Path) -> str:
    begin = f"<!-- results:begin modes benchmark={benchmark} presets={','.join(presets)} -->"
    return f"{begin}\n{modes_table(results, presets)}\n<!-- results:end -->"


INDEX_COLUMNS = (
    "Run id", "Date (UTC)", "Preset", "Mode", "Questions", "Correct", "Accuracy %",
    "Wilson low %", "Wilson high %", "Reader", "Judge", "Write-path LLM calls",
    "Write-path cost USD", "Total cost USD", "Recall p50 ms", "Recall p95 ms", "Subset", "Tree",
)  # fmt: skip
INDEX_EXTRA = (
    "Mode",
    "Write-path LLM calls",
    "Write-path cost USD",
    "Total cost USD",
    "Recall p50 ms",
    "Recall p95 ms",
    "Subset",
)


def index_extras(metrics: Mapping[str, Any]) -> dict[str, str]:
    p50, p95 = recall_cells(metrics)
    return {
        "Mode": metrics["run"]["mode"],
        "Write-path LLM calls": count_text(metrics["calls"]["writePathLlmCalls"]),
        "Write-path cost USD": usd_text(metrics["cost"]["stages"]["ingestSummarizer"]["usd"]),
        "Total cost USD": usd_text(metrics["cost"]["totalUsd"]),
        "Recall p50 ms": p50,
        "Recall p95 ms": p95,
        "Subset": subset_text(metrics),
    }


MODES_NOTES = (
    "- A `raw` run makes no write-path LLM call. The reader and the judge still call a model.\n"
    "- The two corpora differ. The raw corpus holds one row per turn. The `llm` corpus holds about "
    "two raw rows per turn plus the digests, the facts and the procedures.\n"
    "- A row that says `no run yet` has no committed run. The table shows only committed runs.\n"
    "- Latency numbers come from in-process timers. The latency of an LLM host is network-bound. "
    "A latency number needs a quiet host. A run on a busy host shows `(host not quiet)`."
)
