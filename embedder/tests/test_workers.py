"""WorkerPool: runs work on threads, rejects over-capacity requests (503 seam),
and self-reports per-op count/latency-percentiles/lastAt for `/stats`."""

from __future__ import annotations

import asyncio
import threading

import pytest

from embedder_service.workers import QueueFull, WorkerPool


async def test_pool_runs_fn_on_a_thread() -> None:
    pool = WorkerPool(workers=2, max_queue=4)
    try:
        assert await pool.run(lambda: 21 * 2, op="embed") == 42
    finally:
        pool.shutdown()


async def test_pool_rejects_over_capacity() -> None:
    pool = WorkerPool(workers=1, max_queue=0)  # capacity = 1
    release = threading.Event()

    def block() -> str:
        release.wait(5.0)
        return "ok"

    task = asyncio.create_task(pool.run(block, op="embed"))
    await asyncio.sleep(0.15)  # let the single slot fill (inflight == capacity)
    try:
        with pytest.raises(QueueFull):
            await pool.run(lambda: "second", op="embed")
    finally:
        release.set()
    assert await task == "ok"
    pool.shutdown()


async def test_capacity_is_workers_plus_queue() -> None:
    pool = WorkerPool(workers=2, max_queue=3)
    assert pool.stats()["capacity"] == 5
    assert pool.stats()["workers"] == 2
    pool.shutdown()


async def test_rejected_counter_increments_on_queue_full() -> None:
    pool = WorkerPool(workers=1, max_queue=0)  # capacity = 1
    release = threading.Event()
    task = asyncio.create_task(pool.run(lambda: release.wait(5.0), op="embed"))
    await asyncio.sleep(0.15)  # let the single slot fill
    try:
        with pytest.raises(QueueFull):
            await pool.run(lambda: None, op="embed")
        with pytest.raises(QueueFull):
            await pool.run(lambda: None, op="embed")
    finally:
        release.set()
    await task
    assert pool.stats()["rejected"] == 2
    pool.shutdown()


async def test_queue_wait_and_exec_recorded_separately() -> None:
    pool = WorkerPool(workers=1, max_queue=1)  # capacity = 2, one thread
    release = threading.Event()

    def blocker() -> None:
        release.wait(5.0)

    holder = asyncio.create_task(pool.run(blocker, op="embed"))
    await asyncio.sleep(0.05)  # holder now occupies the only worker thread
    waiter = asyncio.create_task(pool.run(lambda: None, op="embed"))
    await asyncio.sleep(0.25)  # waiter is accepted (capacity allows it) but queued
    release.set()
    await holder
    await waiter

    metrics = pool.metrics()["embed"]
    assert metrics["count"] == 2
    assert metrics["queueWaitMsP95"] >= 150  # the waiter's time stuck behind holder
    assert metrics["lastAt"] is not None
    pool.shutdown()


async def test_metrics_omits_ops_that_have_not_run() -> None:
    pool = WorkerPool(workers=1, max_queue=1)
    try:
        await pool.run(lambda: None, op="embed")
        assert "embed" in pool.metrics()
        assert "rerank" not in pool.metrics()
    finally:
        pool.shutdown()


async def test_count_and_last_at_do_not_advance_on_failure() -> None:
    pool = WorkerPool(workers=1, max_queue=1)

    def boom() -> None:
        raise ValueError("boom")

    try:
        with pytest.raises(ValueError):
            await pool.run(boom, op="embed")
        assert "embed" not in pool.metrics()
    finally:
        pool.shutdown()
