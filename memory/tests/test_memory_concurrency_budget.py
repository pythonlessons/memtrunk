"""Memory recall/enrichment concurrency budget on a small host
(MEMORY_ONNX_THREADS=1, EMBEDDER_WORKERS=1).

Any concurrency limit that draws connections from a specific SQLAlchemy engine must
be derived from, and tested against, that engine's live pool capacity.
memory_recall_executor_workers (the dedicated embed/rerank pool)
looks like exactly that kind of limit, but it is not one against the memory
engine: embed_documents_classified (memory/clients/embedder_client.py) takes no
session/sessionmaker argument, and every caller -- recall.py's dense-leg embed
and its rerank call, enrichment.py's enrich_batch/reembed_batch/_backfill_chunks
-- opens and closes its own `async with sm() as session:` block strictly before
or after the executor call runs, never around it. Assertion 1 below proves that
independence stays real rather than merely assuming it: an honest "these two are
independent" is the correct outcome when that is what the code says, not a
coupling to manufacture.

Assertion 2 covers the coupling that IS real: memory_recall_executor_workers is
the gateway's per-process ceiling on concurrent outbound embed/rerank HTTP calls
to the embedder sidecar (each recall() request holds at most one executor slot
at a time), so it must not itself exceed the sidecar's own accept capacity --
otherwise the gateway could self-inflict the sidecar's 503 backpressure. Skipped
when embedder_service is not installed alongside the gateway (the
gateway holds no model code and does not depend on the sidecar app).

The Field(gt=0) boundary on memory_recall_executor_workers is already
covered by the host application's settings tests -- intentionally not duplicated here.
"""

from __future__ import annotations

import pytest

from tests.settings_support import reset_settings_caches
from memtrunk_memory.shared import _recall_executor
from memtrunk_memory.shared.settings import get_memory_settings


def _usable_memory_pool_capacity() -> int:
    """Memory-pool connections available in total: pool + overflow, nothing
    subtracted. Unlike the host application's DIRECT pool (its LISTEN/NOTIFY
    listener + jobs singleton each permanently hold one connection), nothing on
    the memory engine holds a connection outside a narrowly-scoped
    `async with sm() as session:` block, so none of this capacity is
    permanently spoken for."""
    s = get_memory_settings()
    return s.memory_db_pool_size + s.memory_db_max_overflow


def test_recall_executor_workers_is_decoupled_from_memory_pool_capacity(monkeypatch) -> None:
    """A concurrency limit that draws connections from a specific engine must
    be derived from, and stay within, that engine's capacity. That rule's premise does not hold here: memory_recall_executor_workers
    never draws a memory-pool connection (see the module docstring for the
    call-path evidence), so this asserts the resulting independence stays real
    -- the executor accepts a worker count set STRICTLY ABOVE the memory pool's
    usable capacity, unclamped, proving nothing in the construction path
    silently (and wrongly) couples the two. If a future change ever makes the
    executor draw pool connections, that rule would then require capping it at
    (or below) this same capacity, and this test would need to invert -- the host
    application's direct-pool tests cover that shape."""
    usable = _usable_memory_pool_capacity()
    workers = usable + 1  # deliberately ABOVE capacity -- what a wrongful clamp would reject
    monkeypatch.setenv("MEMORY_RECALL_EXECUTOR_WORKERS", str(workers))
    reset_settings_caches()
    _recall_executor.reset_recall_executor_for_testing()
    try:
        executor = _recall_executor.get_recall_executor()
        assert executor._max_workers == workers, (
            f"memory_recall_executor_workers={workers} (memory pool capacity {usable} + 1) "
            f"was not honored as-is (_max_workers={executor._max_workers}) -- something now "
            "clamps the executor to the memory pool's capacity. That clamp is only "
            "needed if the executor actually draws memory-pool connections"
        )
    finally:
        _recall_executor.reset_recall_executor_for_testing()
        reset_settings_caches()


def test_recall_executor_cannot_self_inflict_sidecar_backpressure() -> None:
    """The gateway's own concurrency must never be the thing that trips the
    embedder sidecar's backpressure. embedder_service/config.py: a request that
    would push the sidecar's in-flight count past embedder_workers +
    embedder_max_queue is rejected with a 503, never queued unboundedly. Every
    recall() request holds at most ONE recall-executor slot at a time (the
    dense-leg embed finishes before the rerank call starts -- never both at
    once; recall.py), so memory_recall_executor_workers is exactly the
    gateway's per-process ceiling on concurrent outbound embed/rerank HTTP
    calls -- it must not itself exceed what one sidecar replica can accept.

    Residual risk NOT covered here: a small host may run EMBEDDER_WORKERS=1, so every
    one of those calls serialises at the sidecar regardless of this ceiling --
    concurrent-user recall latency is expected to degrade roughly linearly with
    concurrent recalls, and the memoryRecallDeadlineMs shed is what will actually bind
    under that load. Confirming where it binds is a measurement task for a
    separate effort, not assertable here."""
    embedder_config = pytest.importorskip("embedder_service.config")
    gateway_settings = get_memory_settings()
    sidecar_settings = embedder_config.get_settings()
    # requests the sidecar can have running + queued before it 503s instead of
    # queueing unboundedly (embedder_service/config.py's embedder_max_queue comment)
    sidecar_capacity = sidecar_settings.embedder_workers + sidecar_settings.embedder_max_queue
    assert gateway_settings.memory_recall_executor_workers <= sidecar_capacity, (
        f"memory_recall_executor_workers={gateway_settings.memory_recall_executor_workers} "
        f"exceeds the sidecar's own accept capacity ({sidecar_capacity}) -- a single gateway "
        "process could self-inflict 503 backpressure on the embedder sidecar"
    )
