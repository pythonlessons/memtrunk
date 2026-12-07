"""The report-only reads of the retro dedup sweep fail open.

The debris census and the ``remaining`` count only fill in the report. Neither one decides a
verdict, a stamp or a charge, and each opens its own session, so a statement timeout in one of
them needs no savepoint. A slow read must not discard the clusters, the stamps or the audit row
of a call that already did the paid work. The tests use SQLite. Both reads have no dialect
branch, and the failure is injected at the repository seam that the sweep resolves at call time.
"""

# ruff: noqa: F811 -- the imported autouse fixture is requested by name

from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy import select

from memtrunk_memory.admin import dedup as dedup_admin
from memtrunk_memory.admin.envelope import AdminCall, MemoryActor
from memtrunk_memory.admin.wire import DedupSweepBody
from memtrunk_memory.repositories import digest_spend, session_memory
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.platform.logs import logger
from tests.dedup_sweep_support import (  # noqa: F401 (the fixture is autouse)
    LATER_TS,
    MARIA,
    PRIYA,
    USER,
    fake_providers,
    script,
    seed,
    seed_two_pairs,
    settings,
    statement_timeout_exc,
    sweep,
    sweep_bucket_day,
    verdict_per_pair,
)

_ADMIN = MemoryActor(
    user_id="admin-1",
    role="master_admin",
    auth_enabled=True,
    can_read_all=True,
    is_master_admin=True,
    read_only=False,
    impersonating=False,
)


def _fail_read(monkeypatch, name: str, exc: Exception) -> list[int]:
    """Make the repository read *name* raise *exc*. Returns one entry per call it received."""
    calls: list[int] = []

    async def _raise(*_args: Any, **_kwargs: Any) -> Any:
        calls.append(len(calls) + 1)
        raise exc

    monkeypatch.setattr(session_memory, name, _raise)
    return calls


def _warnings(monkeypatch) -> list[str]:
    captured: list[str] = []
    monkeypatch.setattr(logger, "warn", lambda *a, **k: captured.append(" ".join(map(str, a))))
    return captured


def test_a_census_statement_timeout_still_returns_the_clusters(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    prompts: list[str] = []
    script(monkeypatch, verdict_per_pair("DUPLICATE"), prompts=prompts)
    _fail_read(monkeypatch, "latest_derived_text_page", statement_timeout_exc())

    report = asyncio.run(sweep(dry_run=True))

    assert report["debris"] is None
    assert report["adjudicated"] > 0 and len(prompts) == 1


def test_a_census_error_that_is_not_a_timeout_fails_open_too(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    _fail_read(monkeypatch, "latest_derived_text_page", RuntimeError("boom"))

    report = asyncio.run(sweep(dry_run=True))

    assert report["debris"] is None
    assert report["adjudicated"] > 0


def test_a_measured_census_with_nothing_to_count_is_zero_not_null(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    script(monkeypatch, verdict_per_pair("DUPLICATE"))

    report = asyncio.run(sweep(dry_run=True))

    assert report["debris"] == {"total": 0, "byReason": {}}


def test_a_gate_that_stops_the_sweep_reports_an_empty_census_not_null(db_engine, monkeypatch):
    monkeypatch.setattr(
        "memtrunk_memory.shared.knob_store.knob_snapshot",
        lambda: {"memoryDedupSweepEnabled": False},
    )

    report = asyncio.run(sweep(dry_run=True))

    assert report["enabled"] is False
    assert report["debris"] == {"total": 0, "byReason": {}}


def test_a_count_statement_timeout_at_the_end_keeps_the_clusters(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    prompts: list[str] = []
    script(monkeypatch, verdict_per_pair("DUPLICATE"), prompts=prompts)
    calls = _fail_read(monkeypatch, "count_unswept_derived", statement_timeout_exc())

    report = asyncio.run(sweep(dry_run=True))

    assert calls == [1] and len(prompts) == 1
    assert report["remaining"] is None
    assert report["debris"] is not None
    assert report["complete"] is True
    assert report["adjudicated"] > 0


def test_a_count_error_on_the_spend_cap_path_still_reports_the_stop(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    asyncio.run(
        digest_spend.add_daily_cost(
            get_memory_sessionmaker(), user_id=USER, bucket_day=sweep_bucket_day(), cost_usd=99.0
        )
    )
    prompts: list[str] = []
    script(monkeypatch, verdict_per_pair("DUPLICATE"), prompts=prompts)
    calls = _fail_read(monkeypatch, "count_unswept_derived", statement_timeout_exc())

    report = asyncio.run(sweep(dry_run=True))

    assert calls == [1] and prompts == []
    assert report["complete"] is False and report["budgetExhausted"] is True
    assert report["reason"] == "daily sweep spend cap reached"
    assert report["remaining"] is None


def test_a_generic_count_error_after_the_model_call_keeps_the_report(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    prompts: list[str] = []
    script(monkeypatch, verdict_per_pair("DUPLICATE"), prompts=prompts)
    _fail_read(monkeypatch, "count_unswept_derived", RuntimeError("boom"))

    report = asyncio.run(sweep(dry_run=True))

    assert len(prompts) == 1
    assert report["remaining"] is None
    assert report["adjudicated"] > 0 and report["spendUsd"] > 0


def test_a_real_run_keeps_its_stamps_and_merges_when_the_count_times_out(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed([MARIA]))
    asyncio.run(seed([PRIYA], event_ts=LATER_TS))
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    _fail_read(monkeypatch, "count_unswept_derived", statement_timeout_exc())

    report = asyncio.run(sweep(dry_run=False))

    assert report["remaining"] is None
    assert (report["merged"], report["retired"], report["stamped"]) == (1, 1, 2)

    async def _read() -> list[SessionMemory]:
        async with get_memory_sessionmaker()() as session:
            return list(await session.scalars(select(SessionMemory).order_by(SessionMemory.id)))

    stored = asyncio.run(_read())
    assert all(row.dedupCheckedAt is not None for row in stored)
    assert sorted(row.isLatest for row in stored) == [False, True]


def test_both_report_reads_timing_out_in_one_call_still_returns(db_engine, monkeypatch):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    _fail_read(monkeypatch, "latest_derived_text_page", statement_timeout_exc())
    _fail_read(monkeypatch, "count_unswept_derived", statement_timeout_exc())

    report = asyncio.run(sweep(dry_run=True))

    assert report["debris"] is None and report["remaining"] is None
    assert report["adjudicated"] > 0


def test_a_failing_report_read_logs_the_type_and_the_timeout_flag_never_the_message(
    db_engine, monkeypatch
):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    _fail_read(monkeypatch, "latest_derived_text_page", RuntimeError("secret claim text"))
    _fail_read(monkeypatch, "count_unswept_derived", statement_timeout_exc())
    warnings = _warnings(monkeypatch)

    asyncio.run(sweep(dry_run=True))

    joined = "\n".join(warnings)
    assert "RuntimeError" in joined and "DBAPIError" in joined
    assert "secret claim text" not in joined and "canceling statement" not in joined
    assert "timeout=True" in joined and "timeout=False" in joined


def test_a_failing_spend_read_still_blocks_the_model_call(db_engine, monkeypatch):
    """The negative control for money: only the report reads fail open. A budget outage must
    keep erring toward NOT spending."""
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    prompts: list[str] = []
    script(monkeypatch, verdict_per_pair("DUPLICATE"), prompts=prompts)

    async def _boom(*_args: Any, **_kwargs: Any) -> float:
        raise RuntimeError("budget outage")

    monkeypatch.setattr(digest_spend, "get_daily_cost", _boom)

    report = asyncio.run(sweep(dry_run=True))

    assert prompts == []
    assert report["budgetExhausted"] is True and report["complete"] is False


def test_the_admin_operation_answers_with_null_reads_and_audits_the_null_remaining(
    db_engine, monkeypatch
):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    _fail_read(monkeypatch, "latest_derived_text_page", statement_timeout_exc())
    _fail_read(monkeypatch, "count_unswept_derived", statement_timeout_exc())

    wire = DedupSweepBody(userId=USER, dryRun=True).model_dump()
    result = asyncio.run(dedup_admin.sweep(_ADMIN, AdminCall(body=wire)))

    assert result.body["remaining"] is None and result.body["debris"] is None
    assert len(result.audit) == 1
    after = result.audit[0].after
    assert after is not None
    assert after["remaining"] is None and "debris" not in after
    assert after["adjudicated"] == result.body["adjudicated"] > 0
