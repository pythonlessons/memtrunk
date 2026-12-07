from collections.abc import Mapping
from typing import Any, Literal


def classify_row(row: Mapping[str, Any]) -> Literal["raw", "doc", "distilled", "other"]:
    if row.get("tier") == "knowledge" or row.get("role") == "doc":
        return "doc"
    if row.get("role") in {"user", "assistant"}:
        return "raw"
    if row.get("role") in {"summary", "fact", "procedure"}:
        return "distilled"
    return "other"


def row_class(tier: str | None, role: str | None) -> str:
    if tier == "agent_reported" or role == "agent_report":
        return "agent"
    if tier == "knowledge" or role == "doc":
        return "doc"
    if role in {"user", "assistant"}:
        return "raw"
    if role in {"summary", "fact", "procedure"}:
        return "distilled"
    return "other"
