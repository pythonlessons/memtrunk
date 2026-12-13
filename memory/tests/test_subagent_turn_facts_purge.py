"""``subagent-turn-facts purge``: the dry run, the approval hash and the delete order."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select

from memtrunk_memory import __main__ as cli
from memtrunk_memory.ingestion import subagent_turn_facts_purge as purge
from memtrunk_memory.repositories import session_memory as repo
from memtrunk_memory.repositories import subagent_turn_fact_run as ledger
from memtrunk_memory.shared import runtime_config
from memtrunk_memory.shared.models import MemoryConcept, SessionMemory, SubagentTurnFactRun
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests.settings_support import reset_settings_caches

TS = "2026-01-01T10:00:00.000Z"


@pytest.fixture(autouse=True)
def _no_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(purge, "_BATCH_PAUSE_S", 0)


def _row(**change: Any) -> SessionMemory:
    return SessionMemory(
        **{
            "userId": "u1",
            "ts": TS,
            "role": "assistant",
            "tier": "working",
            "content": "text",
            "enrichedAt": TS,
        }
        | change
    )


def _hidden(report_id: int, **change: Any) -> SessionMemory:
    marker = {
        "role": "fact",
        "tier": "semantic",
        "isLatest": False,
        "originClass": "agent",
        "sessionKind": "subagent",
        "sourceIds": [report_id],
    }
    return _row(**marker | change)


def _run(report_id: int, *, user: str = "u1", mode: str = "shadow", arm: str | None = None):
    return SubagentTurnFactRun(
        userId=user,
        reportId=report_id,
        mode=mode,
        arm=arm or mode,
        status="ok",
        costUsd=0.1,
        createdAt=TS,
    )


async def _store(*rows: SessionMemory | SubagentTurnFactRun) -> list[int]:
    async with get_memory_sessionmaker()() as session:
        session.add_all(rows)
        await session.commit()
        return [row.id for row in rows]


async def _report(user: str = "u1") -> int:
    return (await _store(_row(userId=user, tier="working")))[0]


async def _seed_shadow(user: str = "u1", hidden: int = 2) -> tuple[int, list[int]]:
    """One shadow run: its report row, *hidden* hidden rows and its ledger row."""
    report = await _report(user)
    ids = await _store(*(_hidden(report, userId=user) for _ in range(hidden)))
    await _store(_run(report, user=user))
    return report, ids


async def _memory_ids() -> set[int]:
    async with get_memory_sessionmaker()() as session:
        return set(await session.scalars(select(SessionMemory.id)))


async def _ledger_count(user: str | None = None) -> int:
    stmt = select(func.count()).select_from(SubagentTurnFactRun)
    if user:
        stmt = stmt.where(SubagentTurnFactRun.userId == user)
    async with get_memory_sessionmaker()() as session:
        return await session.scalar(stmt) or 0


async def _dry_run(
    capsys: pytest.CaptureFixture[str], users: list[str] | None = None
) -> tuple[str, str]:
    await purge.run_purge(get_memory_sessionmaker(), users=users, approve=None)
    output = capsys.readouterr().out
    return output, re.search(r"purge_hash=(\w+)", output).group(1)


async def _apply(capsys: pytest.CaptureFixture[str], users: list[str] | None = None) -> str:
    _, plan_hash = await _dry_run(capsys, users)
    await purge.run_purge(get_memory_sessionmaker(), users=users, approve=plan_hash)
    return capsys.readouterr().out


async def test_the_purge_dry_run_deletes_nothing_and_prints_counts(db_engine, capsys):
    await _seed_shadow()
    before = await _memory_ids()
    output, plan_hash = await _dry_run(capsys)
    assert re.search(r"^u1\s+2\s+1$", output, re.MULTILINE)
    assert "hidden_rows=2 ledger_rows=1" in output
    assert len(plan_hash) == 64
    assert output.rstrip().endswith("dry run only: add --approve HASH to purge")
    assert "text" not in output.replace("hidden_rows", "")
    assert await _memory_ids() == before
    assert await _ledger_count() == 1


async def test_the_purge_deletes_only_hidden_rows_and_their_ledger_rows(db_engine, capsys):
    report, hidden = await _seed_shadow()
    live = await _store(_hidden(report, isLatest=True))
    kept = set(live) | {report}
    output = await _apply(capsys)
    assert output.rstrip().splitlines()[-1] == "purged hidden_rows=2 ledger_rows=1"
    assert await _memory_ids() == kept
    assert await _ledger_count() == 0
    assert not set(hidden) & await _memory_ids()


async def test_the_purge_never_deletes_a_row_that_is_not_hidden(db_engine, capsys):
    report, _ = await _seed_shadow(hidden=1)
    (successor,) = await _store(_hidden(report, isLatest=True))
    untouched = await _store(
        _hidden(report, supersededBy=successor),
        _hidden(report, originClass=None, sessionKind=None),
        _hidden(report, originClass="user"),
        _hidden(report, tier="working"),
        _hidden(report, isLatest=True),
        _hidden(report + 1000),
        _hidden(report, sourceIds=None),
        _hidden(report, sourceIds=[]),
        _hidden(report, sourceIds=[[report]]),
        _hidden(report, sourceIds=[str(report)]),
    )
    output = await _apply(capsys)
    assert "purged hidden_rows=1 ledger_rows=1" in output
    assert {report, successor, *untouched} <= await _memory_ids()
    assert len(await _memory_ids()) == 2 + len(untouched)


async def test_a_report_with_an_on_run_row_keeps_its_rows(db_engine, capsys):
    await _seed_shadow()
    report = await _report()
    (hidden,) = await _store(_hidden(report))
    await _store(_run(report), _run(report, mode="on", arm="on"))
    output = await _apply(capsys)
    assert "purged hidden_rows=2 ledger_rows=1" in output
    assert hidden in await _memory_ids()
    assert await _ledger_count() == 2


async def test_a_user_whose_only_report_has_an_on_run_row_has_nothing_to_purge(db_engine, capsys):
    report = await _report()
    await _store(_hidden(report), _run(report), _run(report, mode="on", arm="on"))
    assert "hidden_rows=0 ledger_rows=0" in await _apply(capsys)
    assert await _ledger_count() == 2


async def test_the_purge_without_user_id_covers_every_user_with_a_hidden_run(db_engine, capsys):
    await _seed_shadow("u1")
    await _seed_shadow("u2", hidden=3)
    report = await _report("u3")
    await _store(_run(report, user="u3", mode="on", arm="on"))
    output, _ = await _dry_run(capsys)
    assert re.search(r"^u1\s+2\s+1$", output, re.MULTILINE)
    assert re.search(r"^u2\s+3\s+1$", output, re.MULTILINE)
    assert "u3" not in output
    assert "purged hidden_rows=5 ledger_rows=2" in await _apply(capsys)
    assert await _ledger_count() == 1


async def test_the_holdout_arm_is_purged_like_the_shadow_arm(db_engine, capsys):
    report = await _report()
    await _store(_hidden(report), _run(report, mode="on", arm="holdout"))
    assert "purged hidden_rows=1 ledger_rows=1" in await _apply(capsys)


async def test_user_id_leaves_the_hidden_rows_of_other_users_alone(db_engine, capsys):
    await _seed_shadow("u1")
    _, other_hidden = await _seed_shadow("u2")
    output = await _apply(capsys, ["u1"])
    assert "purged hidden_rows=2 ledger_rows=1" in output
    assert set(other_hidden) <= await _memory_ids()
    assert await _ledger_count("u2") == 1
    assert await _ledger_count("u1") == 0


async def test_the_purge_works_when_the_mode_is_off(db_engine, capsys):
    assert runtime_config.subagent_turn_facts_mode() == "off"
    assert runtime_config.subagent_turn_facts_user_ids() == frozenset()
    await _seed_shadow()
    assert "purged hidden_rows=2 ledger_rows=1" in await _apply(capsys)


async def test_the_purge_refuses_a_wrong_hash(db_engine, capsys):
    await _seed_shadow()
    before = await _memory_ids()
    with pytest.raises(purge.PurgeError, match="approved hash does not equal the live plan hash"):
        await purge.run_purge(get_memory_sessionmaker(), users=None, approve="0" * 64)
    assert await _memory_ids() == before
    assert await _ledger_count() == 1


async def test_a_hash_of_an_old_plan_is_refused_after_the_counts_changed(db_engine, capsys):
    report, _ = await _seed_shadow()
    _, old_hash = await _dry_run(capsys)
    await _store(_hidden(report))
    with pytest.raises(purge.PurgeError):
        await purge.run_purge(get_memory_sessionmaker(), users=None, approve=old_hash)
    assert await _ledger_count() == 1


async def test_the_hash_depends_on_the_user_filter(db_engine, capsys):
    await _seed_shadow("u1")
    _, all_users = await _dry_run(capsys)
    _, one_user = await _dry_run(capsys, ["u1"])
    assert all_users != one_user


async def test_an_interrupted_purge_runs_again_to_completion(
    db_engine, capsys, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(purge, "_DELETE_BATCH", 1)
    await _seed_shadow(hidden=3)
    real, calls = repo.delete_subagent_hidden_rows, []

    async def stops_at_the_second_batch(session, *, user_id, ids):
        calls.append(ids)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return await real(session, user_id=user_id, ids=ids)

    with monkeypatch.context() as patch:
        patch.setattr(repo, "delete_subagent_hidden_rows", stops_at_the_second_batch)
        _, plan_hash = await _dry_run(capsys)
        with pytest.raises(RuntimeError):
            await purge.run_purge(get_memory_sessionmaker(), users=None, approve=plan_hash)
    capsys.readouterr()
    assert len(await _memory_ids()) == 1 + 2
    assert await _ledger_count() == 1, "the run rows stay until every hidden row is gone"
    assert "purged hidden_rows=2 ledger_rows=1" in await _apply(capsys)
    assert len(await _memory_ids()) == 1
    assert await _ledger_count() == 0


async def test_the_purge_scans_by_id_windows(db_engine, capsys, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(purge, "_PAGE_IDS", 3)
    await _store(_row(), _row(), _row())
    report = await _report()
    assert report > 3
    ids = []
    for _ in range(4):
        ids += await _store(_hidden(report))
        await _store(_row(), _row())
    await _store(_run(report))
    real, windows = repo.subagent_hidden_rows, []

    async def spy(session, *, user_id, after_id, upto_id):
        windows.append((after_id, upto_id))
        return await real(session, user_id=user_id, after_id=after_id, upto_id=upto_id)

    monkeypatch.setattr(repo, "subagent_hidden_rows", spy)
    assert "purged hidden_rows=4 ledger_rows=1" in await _apply(capsys)
    assert not set(ids) & await _memory_ids()
    assert len(windows) > 4
    assert all(upto - after <= 3 for after, upto in windows)
    assert min(after for after, _ in windows) == report - 1


async def test_the_purge_deletes_the_children_of_a_hidden_row(db_engine, capsys):
    report = await _report()
    (hidden,) = await _store(_hidden(report))
    await _store(_run(report), MemoryConcept(memoryId=hidden, userId="u1", concept="c"))
    await _apply(capsys)
    async with get_memory_sessionmaker()() as session:
        assert await session.scalar(select(func.count()).select_from(MemoryConcept)) == 0


async def test_the_owner_list_names_each_user_with_a_hidden_run_once(db_engine):
    await _store(
        _run(1, user="b"),
        _run(2, user="b", mode="on", arm="holdout"),
        _run(3, user="a", mode="on", arm="on"),
        _run(4, user="c"),
    )
    async with get_memory_sessionmaker()() as session:
        assert await ledger.hidden_run_user_ids(session) == ["b", "c"]


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    return file


def _main(*argv: str) -> int:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(list(argv))
    code = exit_info.value.code
    return 0 if code is None else int(code)


def test_main_maps_a_purge_error_to_exit_code_two(database, capsys):
    assert _main("db", "upgrade") == 0
    capsys.readouterr()
    assert _main("subagent-turn-facts", "purge", "--approve", "wrong") == 2
    captured = capsys.readouterr()
    assert "approved hash does not equal the live plan hash" in captured.err
    assert "purge_hash=" in captured.out


def test_main_prints_a_dry_run_and_exits_zero(database, capsys):
    assert _main("db", "upgrade") == 0
    capsys.readouterr()
    assert _main("subagent-turn-facts", "purge", "--user-id", "u1", "--user-id", "u2") == 0
    out = capsys.readouterr().out
    assert "hidden_rows=0 ledger_rows=0" in out
    assert "dry run only" in out


def test_main_names_a_database_error_by_type_only(database, capsys):
    assert _main("subagent-turn-facts", "purge") == 2
    assert "OperationalError" in capsys.readouterr().err


def test_the_command_group_needs_a_subcommand_and_takes_repeated_user_ids():
    args = cli._parser().parse_args(
        ["subagent-turn-facts", "purge", "--user-id", "a", "--user-id", "b", "--approve", "h"]
    )
    assert (args.users, args.approve) == (["a", "b"], "h")
    with pytest.raises(SystemExit) as exit_info:
        cli._parser().parse_args(["subagent-turn-facts"])
    assert exit_info.value.code == 2
