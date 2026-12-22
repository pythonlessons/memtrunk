"""Which turns of a chunked digest no chunk covered, so that a later run reads them.

``ApiSummarizer.digest_session`` digests a large session in chunks and keeps the survivors, so its
result names the turns of each failed chunk. ``consolidation._digest_and_store`` does not promote
or stamp those turns, and the next run finds them again.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

_UNCOVERED_TURN_IDS: Final = "uncovered_turn_ids"


def name_uncovered(
    merged: dict[str, Any],
    chunks: Sequence[Sequence[Mapping[str, Any]]],
    digests: Sequence[dict[str, Any] | None],
) -> dict[str, Any]:
    """*merged* with the ids of the turns whose chunk gave no digest. A digest with no failed chunk
    gets no new key. A turn without an id, such as a synthesis input, is not named."""
    if uncovered := [
        turn["id"]
        for chunk, digest in zip(chunks, digests, strict=True)
        if digest is None
        for turn in chunk
        if "id" in turn
    ]:
        merged[_UNCOVERED_TURN_IDS] = uncovered
    return merged


def covered_turns(turns: list[dict[str, Any]], digest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The *turns* that *digest* covers: every turn that it does not name as uncovered."""
    uncovered = set(digest.get(_UNCOVERED_TURN_IDS, ()))
    return [turn for turn in turns if turn["id"] not in uncovered]
