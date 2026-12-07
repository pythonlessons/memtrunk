"""How a nested subagent gets its recalled memory: copied from its parent, recalled itself, or split.

``memorySubagentRecallMode`` picks the behavior. ``own`` is the default. It runs the child's own
recall with its delegation prompt as the query and never gives the child the root or parent block.
``seed`` copies one ledger entry from the parent ledger and runs no recall. ``ab`` assigns each
agent id to one of the two by a stable digest, so the same agent always lands in the same arm.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Final, Literal

from ..shared.runtime_config import subagent_recall_mode

_ARM_PERSON: Final = b"mt-subrecall-v1"


@dataclass(frozen=True, slots=True)
class SubagentRecall:
    """The resolved arm of one request: ``label`` for the event row, ``own`` for the behavior."""

    label: str | None
    own: bool


NO_SUBAGENT: Final = SubagentRecall(None, False)


def subagent_recall_arm(agent_id: str) -> Literal["own", "seed"]:
    """Stable arm of *agent_id*. The id is length-framed, so no two ids share a digest input."""
    data = agent_id.encode()
    digest = hashlib.blake2b(
        len(data).to_bytes(4, "big") + data, digest_size=16, person=_ARM_PERSON
    ).digest()
    return "own" if digest[0] & 1 else "seed"


def resolve_subagent_recall(agent_id: str | None) -> SubagentRecall:
    """The arm for this request. A request without an agent id never reads the mode."""
    if not agent_id:
        return NO_SUBAGENT
    match subagent_recall_mode():
        case "own":
            return SubagentRecall("own", True)
        case "ab":
            arm = subagent_recall_arm(agent_id)
            return SubagentRecall(f"ab:{arm}", arm == "own")
        case _:
            return SubagentRecall("seed", False)
