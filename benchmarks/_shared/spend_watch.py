"""The spend of QA runs that are still running.

A run writes one JSON row for each call, so the rows on disk give the tokens of every call that
finished. This module sums them and prices them with the prices of the config. It reads the
files only. The price rule is ``metrics_build.usd``, the rule that the cost section of
``metrics.json`` uses. The watcher also prices the calls that returned no answer text
(``errors.jsonl``), and ``metrics.json`` does not price them. So the total of the watcher can be
higher than the cost in ``metrics.json``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import metrics_build

HEARTBEAT = "watch.heartbeat"
ROLES = ("reader", "judge", "summarizer")
STAGE_ROLE = {"read": "reader", "judge": "judge"}


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The complete rows of a file that a run still writes.

    The runner writes a row and its newline in one call, so a last line with no newline is a row
    that is half written. This function skips it, and a line that is no JSON object."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    rows = []
    for line in text.split("\n")[:-1]:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def missing_prices(prices: Mapping[str, Sequence[float]]) -> list[str]:
    """The roles with no price above zero. The summarizer uses the reader price when it has none.

    A price of zero for both directions gives a spend of zero, so a ceiling would never trip."""
    return [role for role in ("reader", "judge") if not any(prices.get(role) or ())]


def _price(prices: Mapping[str, Sequence[float]], role: str) -> Sequence[float]:
    return prices.get(role) or prices["reader"]


def _tokens(rows: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    return (
        sum(int(row.get("prompt_tokens") or 0) for row in rows),
        sum(int(row.get("completion_tokens") or 0) for row in rows),
    )


def _manifest(run_dir: Path) -> Mapping[str, Any]:
    """The manifest of the run, or an empty one while the run has not written it yet."""
    try:
        return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def spend_usd(run_dir: Path, prices: Mapping[str, Sequence[float]]) -> float:
    """The cost in USD of the calls that the run directory holds.

    It counts the reader rows, the judge rows, the summarizer calls of the ingest and the calls
    that returned no answer text (``errors.jsonl``). The summarizer calls of cases that the run
    loaded from finished stores are not spend of this run, so it leaves them out. An error row holds one token total, so it
    is priced at the higher of the two prices of its role: the number is never too low."""
    if missing := missing_prices(prices):
        raise ValueError(f"no price for {', '.join(missing)}")
    parts = {
        "reader": read_rows(run_dir / "read.jsonl"),
        "judge": read_rows(run_dir / "judge.jsonl"),
        "summarizer": metrics_build.split_carried(
            read_rows(run_dir / "summarizer_calls.jsonl"), _manifest(run_dir)
        )[0],
    }
    total = 0.0
    for role, rows in parts.items():
        prompt, completion = _tokens(rows)
        total += metrics_build.usd(prompt, completion, _price(prices, role))["value"]
    for row in read_rows(run_dir / "errors.jsonl"):
        price = _price(prices, STAGE_ROLE.get(row.get("stage", ""), "reader"))
        top = max(price)
        total += metrics_build.usd(0, int(row.get("tokens") or 0), (top, top))["value"]
    return total
