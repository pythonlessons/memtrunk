"""Enrichment makes no memory row that the retention sweep would delete again."""

# ruff: noqa: F811 -- the imported fixtures are requested by name

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory import hooks_cli
from memtrunk_memory.ingestion import backlog_cursor, enrichment, enrichment_backlog_cache
from memtrunk_memory.repositories import retention_skip, stats
from memtrunk_memory.shared.content_filters import is_harness_user_turn
from memtrunk_memory.shared.models import SessionMemoryArchive
from memtrunk_memory.shared.platform.logs import logger
from memtrunk_memory.shared.request_literals import _HARNESS_TURN_LITERALS, _SIDE_REQUEST_LITERALS
from tests import enrichment_retention_support as aged
from tests import parked_expiry_support as parked
from tests import test_digest_chunk_coverage as coverage
from tests.enrichment_retention_support import NEW_SESSION
from tests.erase_race_support import OTHER_PROJECT, PROJECT, USER, Sessionmaker

sm = coverage.sm

OLD_TURNS = {"first old turn", "second old turn"}


async def _seed(sm: Sessionmaker) -> None:
    await aged.capture(sm, "first old turn", 10)
    await aged.capture(sm, "second old turn", 9, role="assistant")
    await aged.capture(sm, "new turn", 0, session_id=NEW_SESSION)


async def _one_cycle(sm: Sessionmaker, monkeypatch, *, digests: bool) -> None:
    await aged.tick(sm)
    if digests:
        await aged.digest(sm, monkeypatch)
    await enrichment.run_memory_sweep(sm)


@pytest.mark.parametrize("digests", [True, False], ids=["digests_on", "digests_off"])
@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_deleted_row_does_not_come_again(sm, monkeypatch, mode: str, digests: bool) -> None:
    await aged.settings(mode, digests=digests)
    await _seed(sm)
    await _one_cycle(sm, monkeypatch, digests=digests)
    assert await aged.rows(sm) == {"new turn"}

    for _ in range(2):
        await aged.tick(sm)
        assert await aged.rows(sm) == {"new turn"}
        await enrichment.run_memory_sweep(sm)


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_late_turn_that_no_digest_covers_gets_its_row(sm, monkeypatch, mode: str) -> None:
    await aged.settings(mode, digests=True)
    await _seed(sm)
    await _one_cycle(sm, monkeypatch, digests=True)

    await aged.capture(sm, "newer than the digest", 8)
    await aged.capture(sm, "of another project", 11, project=OTHER_PROJECT)
    await aged.capture(sm, "of another session", 11, session_id="s-late")
    await aged.capture(sm, "covered by the digest", 11)
    await aged.capture(sm, "with no project", 11, project=None)
    await aged.capture(sm, "with no session", 11, session_id=None)
    await aged.capture(sm, "of another user", 11, user="other-user")
    await aged.tick(sm)

    made = await aged.rows(sm) - {"new turn"}
    expected = {
        "newer than the digest",
        "of another project",
        "of another session",
        "of another user",
    }
    if mode == "active-days":
        expected.add("with no project")  # The group with no project has no active day.
    assert made == expected


@pytest.mark.parametrize("fields", [{"originClass": "untrusted"}, {"sessionKind": "subagent"}])
async def test_a_turn_that_no_digest_reads_is_not_made_again(sm, fields: dict[str, Any]) -> None:
    await aged.settings(digests=True)
    await aged.capture(sm, "withheld", 10, **fields)
    owner = {"originClass": "owner", "sessionKind": "interactive"}
    await aged.capture(sm, "read by a digest later", 10, **owner)

    await aged.tick(sm)

    assert await aged.rows(sm) == {"read by a digest later"}


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_turn_of_a_client_program_does_not_come_again(sm, monkeypatch, mode: str) -> None:
    await aged.settings(mode, digests=True)
    await aged.capture(sm, "a turn of the person", 10)
    # Newer than the turn of the person, so that no digest covers them.
    for content in (f"{_HARNESS_TURN_LITERALS[0]} and the rest", *aged.CLIENT_FORMS):
        await aged.capture(sm, content, 9)
    await aged.capture(sm, "new turn", 0, session_id=NEW_SESSION)
    await aged.tick(sm)
    assert "a turn of the person" in await aged.rows(sm)
    await aged.digest(sm, monkeypatch)
    await enrichment.run_memory_sweep(sm)

    for _ in range(3):
        await aged.tick(sm)
        assert await aged.rows(sm) == {"new turn"}
        await aged.digest(sm, monkeypatch)
        await enrichment.run_memory_sweep(sm)


async def test_the_skip_rule_reads_client_text_as_the_digest_does(sm) -> None:
    await aged.settings(digests=True)
    literals = (*_SIDE_REQUEST_LITERALS, *_HARNESS_TURN_LITERALS)
    turns = [(f"{literal} number {n}", "user") for n, literal in enumerate(literals)]
    turns += [(literal.rstrip(), "user") for literal in literals if literal != literal.rstrip()]
    turns += [(f" \n\t{literals[0]} after white space  ", "user")]
    turns += [(f"I wrote: {literals[0]}", "user"), (literals[0].upper(), "user")]
    turns += [(f"{literals[1]} in a reply", "assistant")]
    turns += [(f"<system-reminder>note</system-reminder>\n{literals[1]} in an answer", "assistant")]
    turns += [(content, "user") for content in (*aged.CLIENT_FORMS, *aged.PERSON_FORMS)]
    for content, role in turns:
        await aged.capture(sm, content, 10, role=role)

    while await enrichment.enrich_batch(sm):
        pass

    read = {content for content, role in turns if not is_harness_user_turn(role, content)}
    assert len(read) == 6
    assert await aged.rows(sm) == read


@pytest.fixture
def judged(monkeypatch) -> list[str]:
    """The texts that the skip rule judges, one for each judgement."""
    texts: list[str] = []

    def judge(role: str, content: str) -> bool:
        texts.append(content)
        return is_harness_user_turn(role, content)

    monkeypatch.setattr(retention_skip, "is_harness_user_turn", judge)
    return texts


CLIENT = f"{_HARNESS_TURN_LITERALS[0]} of the client"


async def test_the_text_of_a_turn_is_read_once_until_a_sweep(sm, judged) -> None:
    await aged.settings(digests=True)
    await aged.capture(sm, CLIENT, 10)
    await aged.capture(sm, "of the person", 10)
    await aged.capture(sm, "withheld", 10, originClass="untrusted")
    await aged.capture(sm, "of the assistant", 10, role="assistant")
    await aged.capture(sm, "imported", 10, retentionExempt=True)
    await aged.capture(sm, "new turn", 0)
    archived = await aged.capture(sm, "archived", 10)
    async with sm() as session, session.begin():
        place = {"userId": USER, "role": "user", "tier": "working", "ts": aged.days_ago(10)}
        row = SessionMemoryArchive(memoryId=1, sessionContentId=archived, **place)
        row.archivedAt = aged.days_ago(0)
        session.add(row)

    await aged.tick(sm)
    await retention_skip.deleted_by_retention(sm)
    assert sorted(judged) == sorted([CLIENT, "of the person"])

    retention_skip.forget()
    await retention_skip.deleted_by_retention(sm)
    assert sorted(judged) == sorted([CLIENT, CLIENT, "of the person"])  # The person has a row.


async def test_the_verdicts_past_the_limit_are_read_again(sm, judged, monkeypatch) -> None:
    monkeypatch.setattr(retention_skip, "_MAX_VERDICTS", 1)
    monkeypatch.setattr(retention_skip, "_TURNS_PER_STATEMENT", 1)
    await aged.settings(digests=True)
    await aged.capture(sm, CLIENT, 10)
    await aged.capture(sm, f"{CLIENT} again", 10)

    await retention_skip.deleted_by_retention(sm)
    await retention_skip.deleted_by_retention(sm)

    assert len(judged) == 3
    assert len(retention_skip._verdicts) == 1
    await aged.tick(sm)
    assert await aged.rows(sm) == set()


async def test_a_sweep_during_the_read_of_the_texts_keeps_the_verdicts(sm, monkeypatch) -> None:
    await aged.settings(digests=True)
    await aged.capture(sm, CLIENT, 10)
    await retention_skip.deleted_by_retention(sm)
    await aged.capture(sm, f"{CLIENT} again", 10)

    def swept(role: str, content: str) -> bool:
        retention_skip.forget()
        return is_harness_user_turn(role, content)

    monkeypatch.setattr(retention_skip, "is_harness_user_turn", swept)
    await aged.tick(sm)

    assert await aged.rows(sm) == set()


async def test_no_client_text_in_the_inbox_keeps_the_other_conditions(sm) -> None:
    await aged.settings(digests=True)
    await aged.capture(sm, "of the person", 10)
    await aged.capture(sm, "withheld", 10, originClass="untrusted")

    await aged.tick(sm)

    assert await aged.rows(sm) == {"of the person"}


async def test_without_consolidation_no_text_is_read(sm, judged) -> None:
    await aged.settings()
    await aged.capture(sm, CLIENT, 10)

    await aged.tick(sm)

    assert await aged.rows(sm) == set()
    assert judged == []


async def test_a_newer_turn_that_is_no_digest_covers_nothing(sm) -> None:
    await aged.settings(digests=True)
    await aged.capture(sm, "new turn", 0)
    await aged.tick(sm)
    await aged.capture(sm, "old turn", 10)

    await aged.tick(sm)

    assert await aged.rows(sm) == {"new turn", "old turn"}


@pytest.mark.parametrize("mode", parked.MODES)
async def test_a_turn_that_the_sweep_never_deletes_gets_its_row(sm, mode: str) -> None:
    await aged.settings(mode)
    await aged.capture(sm, "new turn", 0, session_id=NEW_SESSION)
    await aged.tick(sm)

    await aged.capture(sm, "imported", 10, retentionExempt=True)
    await aged.capture(sm, "of a tool", 10, role="tool")
    await aged.tick(sm)

    assert await aged.rows(sm) == {"new turn", "imported", "of a tool"}


async def test_active_days_count_each_scope_on_its_own(sm) -> None:
    """A scope with two active days keeps the newest two. A scope with fewer keeps each turn."""
    await aged.settings("active-days", memoryRetentionDays=2)
    await aged.capture(sm, "day three", 3)
    await aged.capture(sm, "day zero", 0, session_id=NEW_SESSION)
    await aged.capture(sm, "no project, day three", 3, project=None)
    await aged.capture(sm, "no project, day zero", 0, project=None)
    await aged.tick(sm)
    seeded = await aged.rows(sm)

    await aged.capture(sm, "before the window", 10)
    await aged.capture(sm, "inside the window", 3)
    await aged.capture(sm, "no project, before the window", 10, project=None)
    await aged.capture(sm, "other project, one day", 10, project=OTHER_PROJECT)
    await aged.capture(sm, "other user", 10, user="other-user")
    retention_skip.forget()
    await aged.tick(sm)

    assert await aged.rows(sm) - seeded == {
        "inside the window",
        "other project, one day",
        "other user",
    }


@pytest.mark.parametrize("rescan", [0, 60], ids=["no_cursor", "cursor"])
async def test_a_longer_window_makes_the_turn_enrichable_again(
    sm, monkeypatch, rescan: int
) -> None:
    monkeypatch.setattr(backlog_cursor, "SETTLE_SECONDS", 0)
    await aged.settings(memoryEnrichmentRescanMinutes=rescan)
    old = await aged.capture(sm, "old turn", 10)
    await aged.tick(sm)
    await aged.tick(sm)
    assert await aged.rows(sm) == set()
    assert backlog_cursor._state.after_id == (old if rescan else 0)

    await aged.settings(memoryEnrichmentRescanMinutes=rescan, memoryRetentionDays=30)
    await aged.tick(sm)

    assert await aged.rows(sm) == {"old turn"}


@pytest.mark.parametrize(
    "change",
    [{"mode": "active-days"}, {"digests": True}],
    ids=["mode", "consolidation"],
)
async def test_a_change_of_a_retention_setting_resets_the_cursor(
    sm, monkeypatch, change: dict[str, Any]
) -> None:
    monkeypatch.setattr(backlog_cursor, "SETTLE_SECONDS", 0)
    await aged.settings(memoryEnrichmentRescanMinutes=60)
    await aged.capture(sm, "old turn", 10)
    await aged.tick(sm)
    await aged.tick(sm)

    await aged.settings(memoryEnrichmentRescanMinutes=60, **change)
    await aged.tick(sm)

    assert await aged.rows(sm) == {"old turn"}


async def test_the_lane_of_live_sessions_skips_the_same_turns(sm, monkeypatch) -> None:
    await aged.settings()
    await aged.capture(sm, "old turn", 10)
    await aged.capture(sm, "new turn", 0)
    monkeypatch.setattr(enrichment, "_LANE_ROW_LOOKBACK_SEC", 100 * 86_400)

    await aged.tick(sm)

    assert await aged.rows(sm) == {"new turn"}


@pytest.fixture
def day_reads(monkeypatch) -> list[list[str]]:
    """The users of each read of the active days."""
    reads: list[list[str]] = []
    real = retention_skip._read_scope_starts

    async def read(sm, users, days):
        reads.append(sorted(users))
        return await real(sm, users, days)

    monkeypatch.setattr(retention_skip, "_read_scope_starts", read)
    return reads


async def test_the_default_window_reads_no_active_days(sm, day_reads) -> None:
    await aged.settings("active-days", memoryRetentionDays=36500)
    await aged.capture(sm, "old turn", 100)

    await aged.tick(sm)

    assert await aged.rows(sm) == {"old turn"}
    assert day_reads == []


async def test_the_active_days_are_read_once_until_a_sweep(sm, day_reads, monkeypatch) -> None:
    await aged.settings("active-days")
    await aged.capture(sm, "new turn", 0)
    await aged.tick(sm)
    await aged.capture(sm, "old turn", 10)

    await aged.tick(sm)
    await aged.tick(sm)
    assert day_reads == [[USER]]

    await enrichment.run_memory_sweep(sm)
    await aged.tick(sm)
    assert day_reads == [[USER], [USER]]

    monkeypatch.setattr(retention_skip, "_CACHE_SECONDS", 0)
    await aged.tick(sm)
    assert day_reads == [[USER], [USER], [USER]]
    assert await aged.rows(sm) == {"new turn"}


async def test_the_scopes_over_the_limit_keep_their_turns_enrichable(sm, monkeypatch) -> None:
    await aged.settings("active-days")
    await aged.capture(sm, "new turn", 0)
    await aged.capture(sm, "other new turn", 0, project=OTHER_PROJECT)
    await aged.tick(sm)
    monkeypatch.setattr(retention_skip, "_MAX_SCOPES", 1)
    await aged.capture(sm, "old turn", 10)
    await aged.capture(sm, "other old turn", 10, project=OTHER_PROJECT)
    retention_skip.forget()

    await aged.tick(sm)

    assert len(await aged.rows(sm) & {"old turn", "other old turn"}) == 1


async def test_a_sweep_during_the_read_of_the_active_days_keeps_the_rule(sm, monkeypatch) -> None:
    await aged.settings("active-days")
    await aged.capture(sm, "new turn", 0)
    await aged.capture(sm, "other new turn", 0, user="other-user")
    await aged.tick(sm)
    await aged.capture(sm, "old turn", 10)
    await retention_skip.deleted_by_retention(sm)
    await aged.capture(sm, "other old turn", 10, user="other-user")
    real = retention_skip._read_scope_starts

    async def swept(*args: Any) -> Any:
        starts = await real(*args)
        retention_skip.forget()
        return starts

    monkeypatch.setattr(retention_skip, "_read_scope_starts", swept)
    await aged.tick(sm)

    assert await aged.rows(sm) == {"new turn", "other new turn"}


async def test_a_sweep_that_raises_drops_the_cached_active_days(sm, monkeypatch) -> None:
    await aged.settings("active-days")
    await aged.capture(sm, "new turn", 0)
    await aged.tick(sm)
    await aged.capture(sm, "old turn", 10)
    await retention_skip.deleted_by_retention(sm)
    assert retention_skip._scope_starts

    async def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise Failure

    monkeypatch.setattr(enrichment, "_sweep_live_memory", fail)
    with pytest.raises(Failure):
        await enrichment.run_memory_sweep(sm)

    assert not retention_skip._scope_starts


class Failure(Exception):
    pass


async def test_a_failed_read_of_the_windows_enriches_as_before(sm, monkeypatch) -> None:
    lines: list[str] = []
    monkeypatch.setattr(logger, "warn", lambda message, *_a, **_k: lines.append(message))
    await aged.settings("active-days")
    await aged.capture(sm, "new turn", 0)
    await aged.tick(sm)
    await aged.capture(sm, "old turn", 10)

    async def fail(*_args: Any) -> Any:
        raise Failure("quasarmarker")

    monkeypatch.setattr(retention_skip, "_read_scope_starts", fail)
    retention_skip.forget()
    await aged.tick(sm)

    assert "old turn" in await aged.rows(sm)
    assert any("Failure" in line for line in lines)
    assert not any("quasarmarker" in line for line in lines)


@pytest.mark.parametrize(
    "stored",
    [{"memoryRetentionDays": 0}, {"memoryRetentionDays": "1"}, {"memoryRetentionMode": "weekly"}],
    ids=["zero", "text", "mode"],
)
async def test_a_window_that_the_sweep_refuses_skips_no_turn(
    sm, monkeypatch, stored: dict[str, Any]
) -> None:
    await aged.settings()
    real = retention_skip.server_settings
    monkeypatch.setattr(retention_skip, "server_settings", lambda: real() | stored)
    await aged.capture(sm, "new turn", 0)
    await aged.tick(sm)
    await aged.capture(sm, "old turn", 10)

    await aged.tick(sm)

    assert await aged.rows(sm) == {"new turn", "old turn"}


async def test_a_retention_hold_skips_no_turn(sm, monkeypatch) -> None:
    await aged.settings()
    monkeypatch.setattr(retention_skip.extensions, "get_retention_hold", lambda: object)
    await aged.capture(sm, "old turn", 10)

    await aged.tick(sm)

    assert await aged.rows(sm) == {"old turn"}


async def test_the_backlog_counts_leave_out_the_skipped_turns(sm) -> None:
    await aged.settings()
    await aged.capture(sm, "old turn", 10)
    await aged.capture(sm, "new turn", 0)

    assert await enrichment_backlog_cache.get_enrichment_backlog(sm) == 1
    assert await stats.awaiting_embedding_by_project(sm, user_id=USER) == {PROJECT: 1}


async def test_the_local_drain_runs_no_sweep_and_skips_no_turn(sm) -> None:
    await aged.settings()
    await aged.capture(sm, "old turn", 10)
    assert await hooks_cli.unenriched_turns(USER) == 1

    assert await hooks_cli.drain_local_enrichment() == 1

    assert await aged.rows(sm) == {"old turn"}
    await aged.capture(sm, "old turn after the drain", 10)
    await aged.tick(sm)
    assert await aged.rows(sm) == {"old turn"}
