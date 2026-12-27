"""Which turns of a session one digest run takes.

One chunk makes one digest, with more than one model request after a cut answer or a failed quality
check. ``consolidationMaxChunksPerRun`` bounds the chunks of
one run, and 0 means no limit. A run takes the oldest turns up to the bound. The turns after the
bound stay in the queue, and a later run takes them.

A job with two or more counted failures moves one window ahead for each further failure. So a
chunk that always fails cannot hide the turns behind it. When all turns are loaded, the window goes
back to the oldest turns after the last one. A run of the failing project that stores a digest sets
the failures to 0. A run of another project keeps them and starts at its oldest turns.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Final, NamedTuple

from .summarizer import digest_chunk_settings, pack_digest_chunks

MAX_CHUNKS_CEILING: Final = 100


class DigestRun(NamedTuple):
    turns: list[dict[str, Any]]
    # True when turns of the session stay for a later run.
    remainder: bool


def max_chunks_per_run(cfg: Mapping[str, Any]) -> int:
    return max(0, min(MAX_CHUNKS_CEILING, int(cfg["consolidationMaxChunksPerRun"])))


def _windows_ahead(failures: int) -> int:
    return max(0, failures - 1)


def run_row_limit(max_chunks: int, failures: int) -> int | None:
    """The rows to load for one run, or None with no limit.

    A chunk holds ``digestMaxTurns`` turns at most. So these rows fill the window of the run and
    each window before it, unless some of them are turns that the digest does not read. The one
    extra row shows that turns remain. A smaller character budget gives more chunks from the same
    rows, so it cannot hide a remainder."""
    if not max_chunks:
        return None
    max_turns, _chunk_turns = digest_chunk_settings()
    return (_windows_ahead(failures) + 1) * max_chunks * max_turns + 1


def plan_run(
    loaded: list[dict[str, Any]],
    *,
    max_chunks: int,
    failures: int,
    digestible: Callable[[dict[str, Any]], bool],
    limit: int | None = None,
) -> DigestRun | None:
    """The run of a job with *failures* counted failures, out of the *loaded* oldest turns. None
    when the window of the run is after the loaded rows, so the caller loads more of them.

    *limit* is the row limit of the load, ``run_row_limit`` by default. The chunks come from the
    packer of the summarizer, so the summarizer makes the same ones. A turn that the digest does
    not read takes no room, and it goes with the run around it."""
    if (limit := limit or run_row_limit(max_chunks, failures)) is None:
        return DigestRun(loaded, False)
    truncated = len(loaded) >= limit
    turns = loaded[:-1] if truncated else loaded
    places = [index for index, turn in enumerate(turns) if digestible(turn)]
    chunks = pack_digest_chunks([turns[index] for index in places])
    ahead, windows = _windows_ahead(failures), math.ceil(len(chunks) / max_chunks)
    if truncated and ahead and windows <= ahead:
        return None
    if len(chunks) <= max_chunks:
        return DigestRun(turns, truncated)
    # A truncated load holds window *ahead* here. The modulo needs the number of all windows.
    first = ahead % windows * max_chunks
    before = sum(len(chunk) for chunk in chunks[:first])
    after = before + sum(len(chunk) for chunk in chunks[first : first + max_chunks])
    start = places[before] if before else 0
    end = places[after - 1] + 1 if after < len(places) else len(turns)
    return DigestRun(turns[start:end], truncated or start > 0 or end < len(turns))
