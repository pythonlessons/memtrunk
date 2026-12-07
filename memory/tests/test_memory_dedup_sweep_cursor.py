"""The retro dedup sweep walks the corpus with an ``afterId`` cursor.

A dry run stamps nothing, so a repeat returns the same clusters. A real run never stamps a seed
whose neighbour query timed out, so three such low-id seeds would block every call. With
``afterId`` the caller moves past both. The report names each skipped seed in
``seedsTimedOutIds`` and counts the rows that the cursor left behind in ``unsweptBeforeCursor``.
The tests use SQLite. The new count bound has no dialect branch.
"""

# ruff: noqa: F811 -- the imported autouse fixture is requested by name

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import event

from memtrunk_memory.admin import dedup as dedup_admin
from memtrunk_memory.admin.dedup import _AUDIT_KEYS
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor
from memtrunk_memory.admin.wire import DedupSweepBody
from memtrunk_memory.ingestion import dedup_sweep
from memtrunk_memory.repositories import digest_spend, session_memory
from memtrunk_memory.shared.platform.engine import get_memory_engine, get_memory_sessionmaker
from tests.dedup_sweep_support import (  # noqa: F401 (the fixture is autouse)
    DEPLOY_DEVELOP,
    DEPLOY_MAIN,
    LATER_TS,
    MARIA,
    PRIYA,
    REGION_DUBLIN,
    REGION_FRANKFURT,
    USER,
    fail_seed_queries,
    fake_providers,
    rows,
    script,
    seed,
    seed_two_pairs,
    settings,
    statement_timeout_exc,
    sweep,
    sweep_bucket_day,
    verdict_per_pair,
)

_NEW_KEYS = ("nextAfterId", "seedsTimedOutIds", "unsweptBeforeCursor")
_ADMIN = MemoryActor(
    user_id="admin-1",
    role="master_admin",
    auth_enabled=True,
    can_read_all=True,
    is_master_admin=True,
    read_only=False,
    impersonating=False,
)


def _six_rows() -> None:
    asyncio.run(seed([MARIA, DEPLOY_MAIN, REGION_FRANKFURT]))
    asyncio.run(seed([PRIYA, DEPLOY_DEVELOP, REGION_DUBLIN], event_ts=LATER_TS))


def _stamped_ids() -> list[int]:
    return [row.id for row in asyncio.run(rows()) if row.dedupCheckedAt is not None]


def _seed_ids(**kwargs: Any) -> list[int]:
    async def _fetch() -> list[int]:
        found = await session_memory.unswept_derived_rows(
            get_memory_sessionmaker(), user_id=USER, embedding_model=_model(), **kwargs
        )
        return [row["id"] for row in found]

    return asyncio.run(_fetch())


def _model() -> str:
    model = dedup_sweep.current_embedder_model()
    assert model is not None
    return model


async def _snapshot() -> dict[int, tuple]:
    return {
        row.id: (
            row.content,
            row.isLatest,
            row.supersededBy,
            row.tvalidEnd,
            row.reinforcements,
            row.importance,
            tuple(row.sourceIds or []),
            row.lastReinforcedAt,
            row.dedupCheckedAt,
        )
        for row in await rows()
    }


def _spy_counts(monkeypatch) -> list[int | None]:
    """The ``up_to_id`` of every `count_unswept_derived` call, in call order."""
    real = session_memory.count_unswept_derived
    bounds: list[int | None] = []

    async def _count(*args: Any, **kwargs: Any) -> int:
        bounds.append(kwargs.get("up_to_id"))
        return await real(*args, **kwargs)

    monkeypatch.setattr(session_memory, "count_unswept_derived", _count)
    return bounds


def _admin_sweep(**body: Any) -> Any:
    wire = DedupSweepBody(userId=USER, **body).model_dump()
    return asyncio.run(dedup_admin.sweep(_ADMIN, AdminCall(body=wire)))


def test_cursor_none_is_the_same_seed_window(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    assert _seed_ids(after_id=None) == _seed_ids() == [1, 2, 3, 4, 5, 6]


def test_cursor_skips_seeds_at_or_below_after_id(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    assert _seed_ids(after_id=3) == [4, 5, 6]
    assert _seed_ids(after_id=6) == []
    assert _seed_ids(after_id=0) == [1, 2, 3, 4, 5, 6]


def test_next_after_id_is_the_highest_examined_seed(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed([MARIA]))
    asyncio.run(seed([REGION_FRANKFURT]))
    asyncio.run(seed([PRIYA], event_ts=LATER_TS))
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    full = asyncio.run(sweep(dry_run=True))
    assert (full["singletons"], full["adjudicated"]) == (1, 1)
    assert full["nextAfterId"] == 3, "the singleton and the absorbed seed count as examined"

    settings(monkeypatch, memoryDedupSweepMaxClustersPerCall=1)
    capped = asyncio.run(sweep(dry_run=True))
    assert capped["complete"] is False
    assert capped["nextAfterId"] == 1, "a seed that the cap cut off is not examined"

    assert asyncio.run(sweep(dry_run=True, after_id=3))["nextAfterId"] == 3
    assert asyncio.run(sweep(dry_run=True, after_id=500))["nextAfterId"] == 500


def test_next_after_id_is_none_with_no_seed_and_no_cursor(db_engine, monkeypatch):
    settings(monkeypatch)
    assert asyncio.run(sweep(dry_run=True))["nextAfterId"] is None


def test_two_dry_runs_with_the_cursor_judge_different_seeds(db_engine, monkeypatch):
    settings(monkeypatch, memoryDedupSweepMaxClustersPerCall=1)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    before = asyncio.run(_snapshot())

    first = asyncio.run(sweep(dry_run=True))
    again = asyncio.run(sweep(dry_run=True))
    second = asyncio.run(sweep(dry_run=True, after_id=first["nextAfterId"]))

    assert again["clusters"][0]["seedId"] == first["clusters"][0]["seedId"] == 1
    assert second["clusters"][0]["seedId"] == 2
    assert second["nextAfterId"] > first["nextAfterId"]
    assert asyncio.run(_snapshot()) == before
    assert second["remaining"] == first["remaining"] == 6, "a dry run never lowers remaining"


def test_a_real_run_with_a_cursor_judges_and_stamps_only_seeds_above_it(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    prompts: list[str] = []
    script(monkeypatch, verdict_per_pair("DISTINCT"), prompts=prompts)

    report = asyncio.run(sweep(dry_run=False, after_id=3))

    assert report["dryRun"] is False
    assert [view["seedId"] for view in report["clusters"]] == [4, 5, 6]
    assert _stamped_ids() == [4, 5, 6]
    assert report["stamped"] == 3 and report["nextAfterId"] == 6
    assert report["complete"] is True


def test_the_cursor_advances_past_a_timed_out_seed(db_engine, monkeypatch):
    """A timed-out seed counts as examined, so a dry run re-fired with nextAfterId moves on
    instead of hitting the same seed first every time."""
    settings(monkeypatch)
    asyncio.run(seed([MARIA, DEPLOY_MAIN]))
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    fail_seed_queries(monkeypatch, lambda n: statement_timeout_exc() if n == 2 else None)

    report = asyncio.run(sweep(dry_run=True))

    assert report["seedsTimedOut"] == 1
    assert report["nextAfterId"] == 2


def test_the_timeout_cap_returns_a_cursor_at_the_last_examined_seed(db_engine, monkeypatch):
    cap = dedup_sweep._MAX_SEED_TIMEOUTS_PER_CALL
    settings(monkeypatch)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    fail_seed_queries(monkeypatch, lambda n: statement_timeout_exc())

    report = asyncio.run(sweep(dry_run=True))

    assert report["complete"] is False
    assert report["nextAfterId"] == cap


def test_three_timed_out_seeds_end_a_real_call_and_a_cursor_call_moves_past_them(
    db_engine, monkeypatch
):
    cap = dedup_sweep._MAX_SEED_TIMEOUTS_PER_CALL
    settings(monkeypatch)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    armed = [True]
    fail_seed_queries(
        monkeypatch, lambda n: statement_timeout_exc() if armed[0] and n <= cap else None
    )

    first = asyncio.run(sweep(dry_run=False))

    assert cap == 3
    assert first["seedsTimedOut"] == 3 and first["seedsTimedOutIds"] == [1, 2, 3]
    assert first["nextAfterId"] == 3 and first["complete"] is False
    assert first["stamped"] == 0 and _stamped_ids() == []
    assert first["unsweptBeforeCursor"] == 0

    armed[0] = False
    second = asyncio.run(sweep(dry_run=False, after_id=first["nextAfterId"]))

    assert second["seedsTimedOut"] == 0 and second["seedsTimedOutIds"] == []
    assert _stamped_ids() == [4, 5, 6]
    assert second["nextAfterId"] == 6 and second["complete"] is True
    assert second["unsweptBeforeCursor"] == 3, "the three skipped seeds are counted, not lost"
    assert second["remaining"] == 3


def test_a_fresh_pass_with_no_cursor_judges_the_skipped_seeds(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    fail_seed_queries(monkeypatch, lambda n: statement_timeout_exc() if n <= 3 else None)
    first = asyncio.run(sweep(dry_run=False))
    asyncio.run(sweep(dry_run=False, after_id=first["nextAfterId"]))

    third = asyncio.run(sweep(dry_run=False))

    assert [view["seedId"] for view in third["clusters"]] == [1, 2, 3]
    assert third["remaining"] == 0 and third["unsweptBeforeCursor"] == 0
    assert _stamped_ids() == [1, 2, 3, 4, 5, 6]


def test_seeds_timed_out_ids_keep_examination_order_and_match_the_count(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    fail_seed_queries(monkeypatch, lambda n: statement_timeout_exc() if n in (2, 3) else None)

    report = asyncio.run(sweep(dry_run=True))

    assert report["seedsTimedOutIds"] == [2, 3]
    assert report["seedsTimedOut"] == len(report["seedsTimedOutIds"]) == 2


def test_every_report_holds_the_new_keys_even_a_no_op(db_engine, monkeypatch):
    settings(monkeypatch, memoryDedupSweepEnabled=False)

    report = asyncio.run(sweep(dry_run=True, after_id=4))

    assert report["enabled"] is False
    assert all(key in report for key in _NEW_KEYS)
    assert report["seedsTimedOutIds"] == []
    assert report["nextAfterId"] == 4
    assert report["unsweptBeforeCursor"] is None, "a no-op gate measured nothing"


def test_no_cursor_means_zero_unswept_before_it_and_no_bounded_count_runs(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    bounds = _spy_counts(monkeypatch)

    report = asyncio.run(sweep(dry_run=False))

    assert report["unsweptBeforeCursor"] == 0
    assert bounds == [None], "only the remaining count ran"


def test_a_cursor_adds_one_bounded_count_at_the_cursor(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    bounds = _spy_counts(monkeypatch)

    report = asyncio.run(sweep(dry_run=True, after_id=3))

    assert bounds == [None, 3]
    assert report["unsweptBeforeCursor"] == 3, "a dry run leaves every row before the cursor"
    assert report["remaining"] == 6


def test_the_spend_cap_stop_still_reports_the_cursor_and_the_rows_before_it(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    asyncio.run(
        digest_spend.add_daily_cost(
            get_memory_sessionmaker(), user_id=USER, bucket_day=sweep_bucket_day(), cost_usd=99.0
        )
    )
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    report = asyncio.run(sweep(dry_run=False, after_id=2))

    assert report["budgetExhausted"] is True
    assert report["nextAfterId"] == 2
    assert report["unsweptBeforeCursor"] == 2 and report["remaining"] == 6


def test_a_failing_bounded_count_fails_open_to_null_and_keeps_the_report(db_engine, monkeypatch):
    settings(monkeypatch)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    real = session_memory.count_unswept_derived

    async def _count(*args: Any, **kwargs: Any) -> int:
        if kwargs.get("up_to_id") is not None:
            raise statement_timeout_exc()
        return await real(*args, **kwargs)

    monkeypatch.setattr(session_memory, "count_unswept_derived", _count)

    report = asyncio.run(sweep(dry_run=False, after_id=3))

    assert report["unsweptBeforeCursor"] is None
    assert report["remaining"] == 3
    assert report["nextAfterId"] == 6 and report["stamped"] == 3
    assert _stamped_ids() == [4, 5, 6]


def test_the_wire_body_takes_a_cursor_with_a_real_run_and_rejects_a_negative_one():
    assert DedupSweepBody(userId=USER, dryRun=False, afterId=3).afterId == 3
    assert DedupSweepBody(userId=USER).afterId is None
    with pytest.raises(ValidationError):
        DedupSweepBody(userId=USER, afterId=-1)


def test_the_wire_cursor_stops_at_the_largest_int4_id():
    assert DedupSweepBody(userId=USER, afterId=2**31 - 1).afterId == 2**31 - 1
    with pytest.raises(ValidationError):
        DedupSweepBody(userId=USER, afterId=2**31)


def test_the_operation_audits_the_cursor_only_when_it_is_set(db_engine, monkeypatch):
    assert set(_NEW_KEYS) <= set(_AUDIT_KEYS)
    settings(monkeypatch)
    _six_rows()
    script(monkeypatch, verdict_per_pair("DISTINCT"))
    fail_seed_queries(monkeypatch, lambda n: statement_timeout_exc() if n == 1 else None)

    with_cursor = _admin_sweep(dryRun=False, afterId=1)
    without_cursor = _admin_sweep(dryRun=True)

    (audit,) = with_cursor.audit
    assert audit.after is not None
    assert audit.after["afterId"] == 1
    assert audit.after["seedsTimedOutIds"] == [2]
    assert audit.after["nextAfterId"] == 6
    assert audit.after["unsweptBeforeCursor"] == 1
    assert "clusters" not in audit.after
    assert with_cursor.body["nextAfterId"] == 6 and with_cursor.body["dryRun"] is False
    assert without_cursor.audit[0].after is not None
    assert "afterId" not in without_cursor.audit[0].after


def test_the_operation_audits_null_reads_without_failing(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    script(monkeypatch, verdict_per_pair("DISTINCT"))

    async def _boom(*_args: Any, **_kwargs: Any) -> int:
        raise statement_timeout_exc()

    monkeypatch.setattr(session_memory, "count_unswept_derived", _boom)

    result = _admin_sweep(dryRun=False, afterId=1)

    assert result.body["unsweptBeforeCursor"] is None and result.body["remaining"] is None
    assert result.audit[0].after is not None
    assert result.audit[0].after["unsweptBeforeCursor"] is None


def test_the_upper_bound_binds_one_scalar_and_leaves_the_bind_ceiling_alone(db_engine):
    async def _params(**kwargs: Any) -> tuple[int, int]:
        seen: list[int] = []

        def _capture(_conn, _cursor, statement, parameters, *_rest) -> None:
            if "count(" in statement.lower():
                seen.append(len(parameters))

        engine = get_memory_engine().sync_engine
        event.listen(engine, "before_cursor_execute", _capture)
        try:
            await session_memory.count_unswept_derived(
                get_memory_sessionmaker(), user_id=USER, embedding_model="m", **kwargs
            )
        finally:
            event.remove(engine, "before_cursor_execute", _capture)
        return seen[0], len(seen)

    unbounded, _ = asyncio.run(_params())
    bounded, statements = asyncio.run(_params(up_to_id=3))

    assert bounded == unbounded + 1 <= 500
    assert statements == 1
