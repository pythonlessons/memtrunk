"""The addendum of a run: facts that the runner did not record.

Standard library only. A run directory can hold an ``addendum.json``. ``add_run_addendum.py`` writes
it, ``export_run.py`` copies it into the result, and ``verify_results.py`` checks it. The keys are a
closed list. The addendum never edits a recorded setting: ``metrics.json`` reads a fact from the
manifest first and from the addendum only when the manifest does not hold it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

NAME: Final = "addendum.json"
INTEGER_KEYS: Final = ("recallDeadlineMs", "recallDeadlineDefaultMs")
TEXT_KEY: Final = "reason"
KEYS: Final = (*INTEGER_KEYS, TEXT_KEY)
DEADLINE_MAX_MS: Final = 60_000
REASONS: Final = (
    "A longer deadline for a loaded host.",
    "The deadline is the shipped default.",
    "The run started before the deadline was recorded.",
    "The operator set the deadline.",
)


def problems(data: Any) -> list[str]:
    """The rule breaks of an addendum, one text for each. An empty list means a valid addendum."""
    if not isinstance(data, Mapping) or not data:
        return ["the addendum must be an object with at least one key"]
    found = [f"the key {key!r} is not allowed" for key in data if key not in KEYS]
    for key in INTEGER_KEYS:
        if key in data:
            value = data[key]
            if type(value) is not int or not 0 <= value <= DEADLINE_MAX_MS:
                found.append(
                    f"{key} must be a whole number of milliseconds from 0 to {DEADLINE_MAX_MS}"
                )
    if "recallDeadlineMs" in data and "recallDeadlineDefaultMs" not in data:
        found.append(
            "recallDeadlineMs needs recallDeadlineDefaultMs, to state if it is the default"
        )
    if TEXT_KEY in data:
        found += _reason_problems(data[TEXT_KEY])
    return found


def _reason_problems(text: Any) -> list[str]:
    """The reason is one of a closed list of sentences. Free text could carry a secret or a name."""
    if text not in REASONS:
        return [f"{TEXT_KEY} must be one of the allowed reasons: " + " | ".join(REASONS)]
    return []


def consistency_problems(data: Mapping[str, Any], manifest: Mapping[str, Any]) -> list[str]:
    """Where the manifest records the recall deadline, the addendum must say the same."""
    recorded = manifest.get("recall_deadline")
    if not isinstance(recorded, Mapping):
        return []
    found = []
    for key, field in (
        ("recallDeadlineMs", "effective_ms"),
        ("recallDeadlineDefaultMs", "shipped_ms"),
    ):
        if key in data and data[key] != recorded.get(field):
            found.append(f"{key} differs from the manifest recall_deadline.{field}")
    return found


def load(directory: Path) -> dict[str, Any] | None:
    """The addendum of a directory, or None when it has none. The caller validates it."""
    path = directory / NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def write(directory: Path, updates: Mapping[str, Any]) -> dict[str, Any]:
    """Merge *updates* into the addendum of a directory and write it. Invalid data raises."""
    merged = {**(load(directory) or {}), **updates}
    if found := problems(merged):
        raise ValueError("; ".join(found))
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if found := consistency_problems(merged, manifest):
            raise ValueError("; ".join(found))
    (directory / NAME).write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return merged
