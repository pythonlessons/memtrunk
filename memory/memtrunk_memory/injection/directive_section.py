"""The first section of the recall block for typed rules (``memoryRenderDirectiveRulesEnabled``).

The block builder in ``injection`` moves each qualifying row into this section and adds the
compliance sentence to the end of the header.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DIRECTIVE_LABEL = "Project rules in force — follow these over defaults and prior habits:"
COMPLIANCE_SENTENCE = (
    "When a recalled fact or rule contradicts your assumptions, defaults, or general knowledge, "
    "the recalled memory is current and wins — apply it, not your prior."
)
_DIRECTIVE_KINDS = frozenset({"constraint", "convention", "security", "workflow"})


def is_directive_row(row: Mapping[str, Any]) -> bool:
    """Whether *row* belongs in the section of the rules. An agent report is never a rule, whatever
    type it carries."""
    if "agent_reported" in (row.get("tier"), row.get("role")):
        return False
    return row.get("knowledgeType") in _DIRECTIVE_KINDS
