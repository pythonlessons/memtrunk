"""The selection arm of the QA runner: options, preflight, record fields and summary numbers.

The recall stage can run with the local gate off or on. With the gate on, the gate decides how
many memories the reader sees, and ``--k`` and ``--max-chars`` are ceilings. A run that uses none of
the options here writes the same rows and the same manifest settings as before.

A recall row of a recording run holds outcomes only: counts, ids, characters and times. It holds no
text of the dataset.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import secrets
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from memtrunk_memory.hooks_cli import (
    LocalSelectionMode,
    MemorySettings,
    drain_local_enrichment,
    forget_summarizer_settings,
    get_memory_settings,
    installed_selection_artifact,
    local_engine_recall_changes,
    local_memory,
    local_transport,
)

from . import _common, _qa_preflight
from ._qa_render import DEFAULT_RENDER

K_NONE: Final = "none"
QA_RECALL_K: Final = 150
RECALL_SETTING_KEYS: Final = {
    "memory_injection_max_chars": "injectionMaxChars",
    "memory_max_per_session": "maxPerSession",
    "memory_fusion_rrf_k": "fusionRrfK",
    "memory_injection_max_row_chars": "injectionMaxRowChars",
    "memory_injection_row_excerpt": "injectionRowExcerpt",
    "memory_injection_row_cap_exempt_rows": "injectionRowCapExemptRows",
    "memory_selection_keep_floor": "selectionKeepFloor",
    "memory_packer_mode": "packerMode",
}
PACKER_MODES: Final = ("score", "density")
RENDER_KEY: Final = "render"
MAX_CHARS_LOW: Final = 200
MAX_CHARS_HIGH: Final = 8000
GOLD_STAGE: Final = "gold"
NO_ARTIFACT_ADVICE: Final = (
    "The package ships the file. Install the package again. "
    "An operator file in the model cache must be a registered file."
)
PROBE_QUERY: Final = "Which puppy did Maya adopt and where is the obedience class?"


class SelectionRefused(Exception):
    """The selection arm cannot start or continue. The message is safe to print."""


def k_option(text: str) -> int | None:
    """A count of memories, or None for no count ceiling."""
    if text == K_NONE:
        return None
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1 or {K_NONE}")
    return value


def max_chars_option(text: str) -> int:
    if not MAX_CHARS_LOW <= (value := int(text)) <= MAX_CHARS_HIGH:
        raise argparse.ArgumentTypeError(f"must be from {MAX_CHARS_LOW} to {MAX_CHARS_HIGH}")
    return value


def max_row_chars_option(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def apply_max_row_chars(value: int | None) -> None:
    """Set the per-row cap for the open engine. An explicit setting beats any environment variable.
    None leaves the setting to the environment."""
    if value is not None:
        get_memory_settings().memory_injection_max_row_chars = value


def row_cap_of(args: argparse.Namespace) -> int:
    """The per-row cap of the run: the flag, else MEMORY_INJECTION_MAX_ROW_CHARS, else 0."""
    return args.max_row_chars or type(get_memory_settings())().memory_injection_max_row_chars


def apply_row_excerpt(value: bool) -> None:
    """Switch the row excerpt on for the open engine. An explicit flag beats any environment
    variable. False leaves the setting to the environment."""
    if value:
        get_memory_settings().memory_injection_row_excerpt = True


def row_excerpt_of(args: argparse.Namespace) -> bool:
    """Whether the run uses the row excerpt: the flag, else MEMORY_INJECTION_ROW_EXCERPT."""
    return args.row_excerpt or type(get_memory_settings())().memory_injection_row_excerpt


def row_exempt_rows_option(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def apply_row_exempt_rows(value: int | None) -> None:
    """Set the number of rows that the row cap spares for the open engine. An explicit setting
    beats any environment variable. None leaves the setting to the environment."""
    if value is not None:
        get_memory_settings().memory_injection_row_cap_exempt_rows = value


def row_exempt_rows_of(args: argparse.Namespace) -> int:
    """The rows that the row cap spares: the flag, else MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS.

    The environment is read through a fresh settings object. The runner checks this value for
    every run, and the check must not form the cached settings of the store path."""
    return args.row_exempt_rows or MemorySettings().memory_injection_row_cap_exempt_rows


def keep_floor_option(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def apply_keep_floor(value: int | None) -> None:
    """Set the keep floor of the local selection for the open engine. An explicit setting beats
    any environment variable. None leaves the setting to the environment."""
    if value is not None:
        get_memory_settings().memory_selection_keep_floor = value


def keep_floor_of(args: argparse.Namespace) -> int:
    """The keep floor of the run: the flag, else MEMORY_SELECTION_KEEP_FLOOR.

    The environment is read through a fresh settings object. The runner checks this value for
    every run, and the check must not form the cached settings of the store path."""
    return args.keep_floor or MemorySettings().memory_selection_keep_floor


def apply_packer_mode(value: str | None) -> None:
    """Set the packer mode of the local gate for the open engine. An explicit setting beats any
    environment variable. None leaves the setting to the environment, which a gate-off run never
    reads."""
    if value is not None:
        get_memory_settings().memory_packer_mode = value


def packer_mode_problem(selection: str | None, packer_mode: str | None) -> str | None:
    """A reason when the packer mode does not fit the gate of the run, else None.

    A run with the gate on names its packer mode, because the shipped default decides the order of
    the delivered rows and a run must not depend on it. A run with the gate off has no packer."""
    if selection == "on" and packer_mode is None:
        return (
            "--selection on needs --packer-mode score or density. The packer mode decides the "
            "order of the rows that the gate delivers, so the run names it and does not read the "
            "shipped default"
        )
    if selection != "on" and packer_mode is not None:
        return (
            "--packer-mode needs --selection on. Without the local gate no packer orders the rows"
        )
    return None


def manifest_settings(args: argparse.Namespace) -> dict[str, Any]:
    """The manifest settings that a default run leaves out, so that it keeps its fingerprint.

    The injection budget, the per-session cap and the fusion constant appear only when the local
    engine rule gives them a value that differs from the settings class, so a run that sets the old
    values keeps the manifest that it had before the rule. The four opt-in settings appear with
    their effective value, the flag or else the environment, and only when it is not the default:
    the per-row cap and the number of exempt rows above 0, the row excerpt when it is on and the
    keep floor above 0. A default run records none of them. The packer mode is no default: a run
    with the gate on always records it, and a run with the gate off never does."""
    extra: dict[str, Any] = {}
    if args.selection == "on":
        extra["selection"] = {"mode": "on", "artifactSha256": args.artifact_sha256}
    if args.max_chars is not None:
        extra["maxChars"] = args.max_chars
    if args.render != DEFAULT_RENDER:
        extra[RENDER_KEY] = args.render
    changes = local_engine_recall_changes()
    if row_cap := row_cap_of(args):
        changes = changes | {"memory_injection_max_row_chars": row_cap}
    if row_excerpt_of(args):
        changes = changes | {"memory_injection_row_excerpt": True}
    if exempt_rows := row_exempt_rows_of(args):
        changes = changes | {"memory_injection_row_cap_exempt_rows": exempt_rows}
    if keep_floor := keep_floor_of(args):
        changes = changes | {"memory_selection_keep_floor": keep_floor}
    if args.selection == "on":
        changes = changes | {"memory_packer_mode": args.packer_mode}
    return extra | {
        key: changes[name] for name, key in RECALL_SETTING_KEYS.items() if name in changes
    }


def recording(args: argparse.Namespace, manifest: Mapping[str, Any]) -> bool:
    """Whether the recall rows carry the delivery fields."""
    return (
        args.selection == "on"
        or args.max_chars is not None
        or args.k is None
        or "from_run" in manifest
    )


def recall_arguments(query: str, *, k: int | None, max_chars: int | None) -> dict[str, Any]:
    return {
        "query": query,
        "project": _common.PROJECT,
        **({} if k is None else {"k": k}),
        **({} if max_chars is None else {"max_chars": max_chars}),
    }


def apply_mode(mode: LocalSelectionMode) -> None:
    """Set the gate for the open engine. An explicit setting beats any environment variable."""
    get_memory_settings().memory_local_selection = mode


def check_selection(item_id: str, selection: Mapping[str, Any] | None, mode: str) -> None:
    """Stop the run when a recall did not take the path that the arm names.

    An arm that mixes gate rows and control rows is no arm. An empty pool is no failure: the
    gate has nothing to score and the control path has nothing to deliver.
    """
    if mode == "off":
        if selection is not None:
            raise SelectionRefused(
                f"{item_id}: the recall result holds a selection record with --selection off: "
                "unset MEMORY_LOCAL_SELECTION"
            )
        return
    if selection is None:
        raise SelectionRefused(f"{item_id}: the recall result holds no selection record")
    if selection["applied"] or (selection["reason"] == "refused" and not selection["pool"]):
        return
    raise SelectionRefused(
        f"{item_id}: the gate did not apply (reason {selection['reason']!r}), so the rows came "
        "from the control path. Run the same command again to ask this question again."
    )


def gold_row(store_user: str, ref_by_id: Mapping[int, str]) -> dict[str, Any]:
    """The map from memory id to dataset reference of one ingested case. It holds no text."""
    return {"id": store_user, "refs": {str(memory): ref for memory, ref in ref_by_id.items()}}


def delivery_fields(
    items: Sequence[Mapping[str, Any]],
    selection: Mapping[str, Any] | None,
    *,
    gold: frozenset[str],
    refs: Mapping[str, str],
    formatted_chars: int,
    reader_chars: int,
) -> dict[str, Any]:
    """What the recall stage delivered for one question, as numbers and ids."""
    delivered = [refs.get(str(item["id"])) for item in items]
    return {
        "poolSize": selection["pool"] if selection else None,
        "keptCount": selection["kept"] if selection else None,
        "deliveredCount": len(items),
        "scorerMs": selection["scoreMs"] if selection else None,
        "selectionReason": selection["reason"] if selection else None,
        "selectionApplied": selection["applied"] if selection else None,
        "formattedChars": formatted_chars,
        "readerChars": reader_chars,
        "deliveredIds": [item["id"] for item in items],
        "goldTotal": len(gold),
        "goldKept": len(gold & {ref for ref in delivered if ref is not None}),
        "deliveredNotGold": sum(ref is not None and ref not in gold for ref in delivered),
        "deliveredUnmapped": sum(ref is None for ref in delivered),
    }


def _spread(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "mean": round(sum(values) / len(values), 2),
        "median": _common.percentile(values, 50),
        "p10": _common.percentile(values, 10),
        "p90": _common.percentile(values, 90),
    }


def _share(part: float, whole: float) -> float | None:
    return round(part / whole, 4) if whole else None


def _statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    gated = [row for row in rows if row["keptCount"] is not None]
    scored = [row for row in rows if row["goldTotal"]]
    delivered = sum(row["deliveredCount"] for row in scored)
    return {
        "questions": len(rows),
        "keptCount": _spread([row["keptCount"] for row in gated]),
        "deliveredCount": _spread([row["deliveredCount"] for row in rows]),
        "readerChars": _spread([row["readerChars"] for row in rows]),
        "gate_kept_nothing_share": _share(sum(row["keptCount"] == 0 for row in gated), len(gated)),
        "reasons": dict(
            sorted(Counter(row["selectionReason"] or "applied" for row in gated).items())
        ),
        "gold_share_kept": _share(
            sum(row["goldKept"] for row in scored), sum(row["goldTotal"] for row in scored)
        ),
        "delivered_not_gold_share": _share(sum(r["deliveredNotGold"] for r in scored), delivered),
        "delivered_unmapped_share": _share(sum(r["deliveredUnmapped"] for r in scored), delivered),
        "scorer_ms": (
            {"p50": _common.percentile(times, 50), "p95": _common.percentile(times, 95)}
            if (times := [row["scorerMs"] for row in gated])
            else None
        ),
    }


def summarize(
    rows: Iterable[tuple[str, Mapping[str, Any]]],
    group_key: str,
    arm: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The delivery numbers of an arm, overall and for each group. None when no row has them."""
    recorded = [(group, row) for group, row in rows if "deliveredCount" in row]
    if not recorded:
        return None
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for group, row in recorded:
        groups.setdefault(group, []).append(row)
    return {
        "arm": dict(arm),
        "overall": _statistics([row for _, row in recorded]),
        group_key: {name: _statistics(groups[name]) for name in sorted(groups)},
    }


def arm_record(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that a published table must name, read from the manifest."""
    settings = manifest["settings"]
    return {
        "selection": settings.get("selection", {}).get("mode", "off"),
        "artifactSha256": settings.get("selection", {}).get("artifactSha256"),
        "k": settings["k"],
        "maxChars": settings.get("maxChars"),
    }


def format_delivery(delivery: Mapping[str, Any]) -> list[str]:
    arm = delivery["arm"]
    k = "no ceiling" if arm["k"] is None else arm["k"]
    lines = [
        f"arm: selection={arm['selection']} k={k} max-chars={arm['maxChars']}"
        + (f" artifact={arm['artifactSha256']}" if arm["artifactSha256"] else "")
    ]
    overall = delivery["overall"]
    for name in ("keptCount", "deliveredCount", "readerChars"):
        if (spread := overall[name]) is not None:
            lines.append(f"{name}: " + " ".join(f"{key}={value}" for key, value in spread.items()))
    lines.append(
        "gold kept / delivered not gold / unmapped: "
        f"{overall['gold_share_kept']} / {overall['delivered_not_gold_share']} / "
        f"{overall['delivered_unmapped_share']}"
    )
    return lines


async def preflight(args: argparse.Namespace, stages: Sequence[str]) -> None:
    """Refuse before any model call unless the gate can run. Sets ``args.artifact_sha256``."""
    if args.selection != "on":
        return
    if importlib.util.find_spec("numpy") is None:
        raise SelectionRefused(
            "--selection on needs numpy: install the local extra of the package, "
            "memtrunk-memory[local]"
        )
    if (sha := installed_selection_artifact()) is None:
        raise SelectionRefused(
            "--selection on needs the selection artifact: no registered file passes its hash "
            f"check in the package or in the model cache. {NO_ARTIFACT_ADVICE}"
        )
    args.artifact_sha256 = sha
    if "recall" in stages:
        await probe(smoke=args.smoke)


async def probe(*, smoke: bool) -> None:
    """Recall once from a throwaway store and refuse unless the gate answers."""
    case = _qa_preflight.synthetic_case(secrets.token_hex(4))
    user = f"selection-probe~{secrets.token_hex(4)}"
    forget_summarizer_settings()
    try:
        with tempfile.TemporaryDirectory(prefix="memtrunk-selection-probe-") as state:
            _common.isolated_environment(Path(state), offline=smoke)
            forget_summarizer_settings()
            async with local_memory():
                apply_mode("on")
                client = _common.McpClient(local_transport(user))
                await _common.ingest(client, dataclasses.replace(case, user_id=user))
                await drain_local_enrichment()
                result = await client.tool(
                    "memory_recall",
                    recall_arguments(PROBE_QUERY, k=_common.RECALL_K, max_chars=None),
                )
    finally:
        forget_summarizer_settings()
    selection = result["structuredContent"].get("selection")
    if not selection or not (selection["applied"] or selection["reason"] == "gate_empty"):
        reason = selection["reason"] if selection else "no selection record"
        raise SelectionRefused(
            f"--selection on: a probe recall did not use the gate (reason: {reason}). The gate "
            "needs the local embedder: install the local extra of the package, "
            "memtrunk-memory[local], and set MEMORY_EMBEDDING_PROVIDER=local. Another embedder "
            "must serve the embedding model of the artifact."
        )


def estimate_k(k: int | None) -> int:
    """The memories for each question that the estimate assumes. No ceiling assumes the default."""
    return QA_RECALL_K if k is None else k
