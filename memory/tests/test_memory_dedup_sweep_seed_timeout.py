"""The retro dedup sweep survives a statement timeout in one seed query.

Each seed asks the database for its nearest neighbours. A cold seed can hit the memory pool's
statement timeout. The call skips that seed, counts it and keeps going. A seed that timed out is
never stamped, so a later call judges it. Any other error still propagates.
"""

# ruff: noqa: F811 -- the imported autouse fixture is requested by name

from __future__ import annotations

import asyncio

import pytest
import sqlalchemy.exc

from memtrunk_memory.ingestion import dedup_sweep
from tests.dedup_sweep_support import (  # noqa: F401 (the fixture is autouse)
    DEPLOY_DEVELOP,
    DEPLOY_MAIN,
    LATER_TS,
    MARIA,
    PRIYA,
    REGION_DUBLIN,
    REGION_FRANKFURT,
    fail_seed_queries,
    fake_providers,
    rows,
    script,
    seed,
    seed_two_pairs,
    settings,
    statement_timeout_exc,
    sweep,
    verdict_per_pair,
)


def test_a_timed_out_seed_is_skipped_and_counted_while_the_others_still_cluster(
    db_engine, monkeypatch
):
    settings(monkeypatch)
    asyncio.run(seed_two_pairs())
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    fail_seed_queries(monkeypatch, lambda n: statement_timeout_exc() if n == 2 else None)

    report = asyncio.run(sweep())

    assert report["seedsTimedOut"] == 1 and report["seedsTimedOutIds"] == [2]
    assert report["merged"] == 1 and report["retired"] == 1
    assert [view["seedId"] for view in report["clusters"]] == [1]
    assert all(2 not in view["memberIds"] for view in report["clusters"])
    timed_out = {row.id: row for row in asyncio.run(rows())}[2]
    assert timed_out.isLatest is True and timed_out.dedupCheckedAt is None


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("boom"),
        sqlalchemy.exc.DBAPIError("SELECT ...", {}, Exception("not a cancel")),
    ],
    ids=["runtime-error", "dbapi-error-without-a-cancel-cause"],
)
def test_a_seed_query_error_that_is_not_a_statement_timeout_still_propagates(
    db_engine, monkeypatch, error
):
    settings(monkeypatch)
    asyncio.run(seed([MARIA]))
    asyncio.run(seed([PRIYA], event_ts=LATER_TS))
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    fail_seed_queries(monkeypatch, lambda n: error if n == 1 else None)

    with pytest.raises(type(error)):
        asyncio.run(sweep())


def test_the_timeout_cap_truncates_the_call(db_engine, monkeypatch):
    """A timed-out seed costs the whole statement budget. A call that keeps timing out stops at
    the cap, reports incomplete and spends nothing on the model."""
    cap = dedup_sweep._MAX_SEED_TIMEOUTS_PER_CALL
    settings(monkeypatch)
    asyncio.run(seed([MARIA, DEPLOY_MAIN, REGION_FRANKFURT]))
    asyncio.run(seed([PRIYA, DEPLOY_DEVELOP, REGION_DUBLIN], event_ts=LATER_TS))
    prompts: list[str] = []
    script(monkeypatch, verdict_per_pair("DUPLICATE"), prompts=prompts)
    calls = fail_seed_queries(monkeypatch, lambda n: statement_timeout_exc())

    report = asyncio.run(sweep(dry_run=True))

    assert len(calls) == cap
    assert report["seedsTimedOut"] == cap and report["seedsTimedOutIds"] == [1, 2, 3]
    assert report["complete"] is False
    assert report["clusters"] == [] and prompts == []


def test_a_real_run_does_not_stamp_a_timed_out_seed_and_the_next_run_judges_it(
    db_engine, monkeypatch
):
    settings(monkeypatch)
    asyncio.run(seed([MARIA]))
    asyncio.run(seed([PRIYA], event_ts=LATER_TS))
    script(monkeypatch, verdict_per_pair("DUPLICATE"))
    armed = [True]
    fail_seed_queries(
        monkeypatch, lambda n: statement_timeout_exc() if armed[0] and n == 1 else None
    )

    first = asyncio.run(sweep())

    assert first["seedsTimedOut"] == 1 and first["merged"] == 0
    by_id = {row.id: row for row in asyncio.run(rows())}
    assert by_id[1].dedupCheckedAt is None
    assert by_id[2].dedupCheckedAt is not None

    armed[0] = False
    second = asyncio.run(sweep())
    assert second["seedsTimedOut"] == 0 and second["merged"] == 1
