"""The adjudicator charge of a digest commits before the write transaction, so a cancel must
not remove it."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from tests.test_failed_digest_spend import (  # noqa: F401 (fixtures)
    ADJUDICATOR_COST,
    DIGEST_COST,
    _a_digest_with_an_adjudicator_call,
    cancel_during_the_write,
    hold_a_charge_write,
    jobs,
    sm,
    stored_spend,
)


async def test_a_cancel_during_the_adjudicator_charge_keeps_the_charge(sm, monkeypatch) -> None:
    await _a_digest_with_an_adjudicator_call(sm, monkeypatch)
    entered, release = hold_a_charge_write(monkeypatch)

    await cancel_during_the_write(sm, entered, release)

    assert await jobs(sm) == [("pending", None)]
    assert await stored_spend(sm) == (DIGEST_COST + ADJUDICATOR_COST, 2)
