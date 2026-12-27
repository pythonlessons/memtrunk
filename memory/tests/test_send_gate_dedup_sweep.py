"""The retro dedup sweep sends no model request for a person with memory off.

The sweep runs with a real ``ApiSummarizer`` over a mock transport. The stored rows come from the
ingest path with the fake providers.
"""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.ingestion import adjudicator, dedup_sweep, summarizer_resolution
from memtrunk_memory.repositories import digest_spend, principals
from tests import test_failed_digest_spend as spend_tests
from tests.dedup_sweep_support import (
    DEPLOY_DEVELOP,
    DEPLOY_MAIN,
    LATER_TS,
    MARIA,
    PRIYA,
    REGION_DUBLIN,
    rows,
    seed,
    sweep_bucket_day,
)
from tests.erase_race_support import PROJECT, USER, Sessionmaker, during
from tests.send_gate_support import (
    add_person,
    after_off,
    cut_short,
    register_label_hook,
    serve_both,
    switch_memory,
)
from tests.test_failed_digest_spend import Reply, Server, answer, http_error, install

sm = spend_tests.sm  # The database of each case.

DUPLICATES = answer(
    '<adjudication><verdict pair="1" stored="1" decision="DUPLICATE" confidence="0.99"/>'
    '<verdict pair="2" stored="1" decision="DUPLICATE" confidence="0.99"/></adjudication>',
    0.25,
)
DISTINCT = answer(
    '<adjudication><verdict pair="1" stored="1" decision="DISTINCT" confidence="0.99"/>'
    '<verdict pair="2" stored="1" decision="DISTINCT" confidence="0.99"/></adjudication>',
    0.25,
)
BATCH_CHARGE = 0.01  # Two clusters at the estimate of one cluster.
OFF = dedup_sweep._MEMORY_OFF_REASON
UNREAD = dedup_sweep._MEMORY_UNREAD_REASON
SECOND_REQUESTS: dict[str, Reply] = {
    "truncation_retry": cut_short("<adjudication>", 0.25),
    "failover_candidate": http_error(500),
}


async def _store_pairs() -> None:
    await seed([MARIA, DEPLOY_MAIN], user_id=USER, project=PROJECT)
    await seed([PRIYA, DEPLOY_DEVELOP], user_id=USER, project=PROJECT, event_ts=LATER_TS)


def _serve(monkeypatch: pytest.MonkeyPatch, server: Server, *, failover: bool = False) -> None:
    install(monkeypatch, server, "adjudicator")
    if failover:
        serve_both(monkeypatch, "adjudicator")
    # The sweep asks for a capable candidate before it scans.
    served = adjudicator.resolve_summarizer_for_user
    monkeypatch.setattr(summarizer_resolution, "resolve_summarizer_for_user", served)


def _fail_the_read(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("stub read failure")

    monkeypatch.setattr(principals, "hard_off_user_ids", fail)


async def _sweep(sm: Sessionmaker) -> dict[str, Any]:
    return await dedup_sweep.run_dedup_sweep(sm, user_id=USER, project=PROJECT, dry_run=False)


async def _untouched() -> bool:
    return all(row.isLatest and row.dedupCheckedAt is None for row in await rows(USER))


async def _sweep_cost(sm: Sessionmaker) -> float:
    return await digest_spend.get_daily_cost(sm, user_id=USER, bucket_day=sweep_bucket_day())


@pytest.mark.parametrize("stored", ["one_row", "pairs"])
async def test_memory_off_before_the_sweep_sends_and_stamps_nothing(sm, monkeypatch, stored: str):
    # A lone row is never adjudicated, so only the read before the scan keeps its stamp away.
    if stored == "one_row":
        await seed([MARIA], user_id=USER, project=PROJECT)
    else:
        await _store_pairs()
    server = Server(adjudicator=[DUPLICATES])
    _serve(monkeypatch, server)
    await add_person(sm, monkeypatch)
    await switch_memory(sm, on=False)

    report = await _sweep(sm)

    assert (server.calls, report["reason"], report["enabled"]) == ([], OFF, True)
    assert (report["complete"], report["stamped"]) == (True, 0)
    assert await _untouched()


async def test_an_unread_memory_state_sends_nothing(sm, monkeypatch):
    await _store_pairs()
    server = Server(adjudicator=[DUPLICATES])
    _serve(monkeypatch, server)
    await add_person(sm, monkeypatch)
    _fail_the_read(monkeypatch)

    report = await _sweep(sm)

    assert (server.calls, report["reason"]) == ([], UNREAD)
    assert await _untouched()


@pytest.mark.parametrize("state", ["off", "unread", "on"])
@pytest.mark.parametrize("second", SECOND_REQUESTS)
async def test_the_sweep_sends_no_second_request_with_memory_off(
    sm, monkeypatch, second: str, state: str
):
    await _store_pairs()
    first = SECOND_REQUESTS[second]

    async def unread_after() -> Any:
        _fail_the_read(monkeypatch)
        return await first()

    replies = {"off": after_off(sm, first), "unread": unread_after, "on": first}
    server = Server(adjudicator=[replies[state], DUPLICATES])
    _serve(monkeypatch, server, failover=second == "failover_candidate")
    await add_person(sm, monkeypatch)

    report = await _sweep(sm)

    if state == "on":
        assert server.calls == ["adjudicator", "adjudicator"]
        assert (report["reason"], report["merged"]) == (None, 2)
        return
    assert server.calls == ["adjudicator"]
    assert report["reason"] == {"off": OFF, "unread": UNREAD}[state]
    assert (report["clusters"], report["merged"], report["stamped"]) == ([], 0, 0)
    assert (report["complete"], report["nextAfterId"]) == (False, None)
    assert await _untouched()
    assert (report["spendUsd"], await _sweep_cost(sm)) == (
        BATCH_CHARGE,
        pytest.approx(BATCH_CHARGE),
    )


@pytest.mark.parametrize("state", ["off", "unread"])
async def test_memory_off_during_the_last_request_applies_no_verdict(sm, monkeypatch, state: str):
    await _store_pairs()

    async def unread_after() -> Any:
        _fail_the_read(monkeypatch)
        return await DUPLICATES()

    replies = {"off": after_off(sm, DUPLICATES), "unread": unread_after}
    server = Server(adjudicator=[replies[state]])
    _serve(monkeypatch, server)
    await add_person(sm, monkeypatch)

    report = await _sweep(sm)

    assert server.calls == ["adjudicator"]
    assert report["reason"] == {"off": OFF, "unread": UNREAD}[state]
    assert (report["clusters"], report["merged"], report["stamped"]) == ([], 0, 0)
    assert (report["complete"], report["nextAfterId"]) == (False, None)
    assert await _untouched()
    assert (report["spendUsd"], await _sweep_cost(sm)) == (
        BATCH_CHARGE,
        pytest.approx(BATCH_CHARGE),
    )


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("state", ["off", "unread", "on"])
async def test_the_label_hook_sends_nothing_with_memory_off(
    sm, monkeypatch, state: str, dry_run: bool
):
    await _store_pairs()
    # A lone row after the pairs gets its stamp last, with no label.
    await seed([REGION_DUBLIN], user_id=USER, project=PROJECT)
    server = Server(adjudicator=[DUPLICATES], digest=[answer("labelled", 0.01)])
    _serve(monkeypatch, server)
    await add_person(sm, monkeypatch)
    register_label_hook(monkeypatch)
    # A real run writes one cluster at a time, and memory goes off before the second write. A dry
    # run hands all labels over in one write.
    name, last = ("emit_dry_labels", 1) if dry_run else ("_apply_merge", 2)
    real, writes = getattr(dedup_sweep, name), []

    async def change_before_the_last_write(*args: Any, **kwargs: Any) -> Any:
        writes.append(None)
        if len(writes) == last and state == "off":
            await switch_memory(sm, on=False)
        if len(writes) == last and state == "unread":
            _fail_the_read(monkeypatch)
        return await real(*args, **kwargs)

    monkeypatch.setattr(dedup_sweep, name, change_before_the_last_write)

    report = await dedup_sweep.run_dedup_sweep(sm, user_id=USER, project=PROJECT, dry_run=dry_run)

    # The server counts an unknown system prompt as a digest.
    sent = last if state == "on" else last - 1
    assert server.calls == ["adjudicator"] + ["digest"] * sent
    assert (report["spendUsd"], await _sweep_cost(sm)) == (
        BATCH_CHARGE,
        pytest.approx(BATCH_CHARGE),
    )
    written = 0 if dry_run else 2 if state == "on" else 1
    stored = await rows(USER)
    assert sum(not row.isLatest for row in stored) == written
    lone = int(state == "on" and not dry_run)
    assert sum(row.dedupCheckedAt is not None for row in stored) == 2 * written + lone
    if dry_run or state == "on":
        assert (report["reason"], report["complete"], len(report["clusters"])) == (None, True, 2)
        return
    assert report["reason"] == {"off": OFF, "unread": UNREAD}[state]
    assert (report["merged"], report["retired"], report["stamped"]) == (1, 1, 2)
    assert [view["action"] for view in report["clusters"]] == ["merged"]
    assert (report["complete"], report["nextAfterId"]) == (False, None)


async def test_a_refused_label_request_stores_no_stamp_of_a_kept_pair(sm, monkeypatch):
    await _store_pairs()
    server = Server(adjudicator=[DISTINCT], digest=[answer("labelled", 0.01)])
    _serve(monkeypatch, server)
    await add_person(sm, monkeypatch)
    register_label_hook(monkeypatch)

    async def turn_off() -> None:
        await switch_memory(sm, on=False)

    during(monkeypatch, dedup_sweep, "_stamp_only", turn_off, before=True)

    report = await _sweep(sm)

    assert (server.calls, report["reason"]) == (["adjudicator"], OFF)
    assert (report["clusters"], report["stamped"], report["complete"]) == ([], 0, False)
    assert await _untouched()


async def test_a_refusal_before_the_first_request_charges_nothing(sm, monkeypatch):
    await _store_pairs()
    server = Server(adjudicator=[DUPLICATES])
    _serve(monkeypatch, server)
    await add_person(sm, monkeypatch)

    async def turn_off() -> None:
        await switch_memory(sm, on=False)

    # Memory goes off after the read before the scan and before the first request.
    during(monkeypatch, dedup_sweep, "adjudicate", turn_off, before=True)

    report = await _sweep(sm)

    assert (server.calls, report["reason"]) == ([], OFF)
    assert (report["spendUsd"], await _sweep_cost(sm)) == (0.0, 0.0)
    assert await _untouched()
