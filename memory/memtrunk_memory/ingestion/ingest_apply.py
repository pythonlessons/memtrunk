"""The apply half of an ingest: every write of an `ingest_plan.IngestPlan`, and no external call.

`ingest_plan.plan_ingest` decides without a transaction. `apply_ingest_plan` writes what it
decided, in the transaction of the caller or in short transactions of its own. Another writer can
change a stored row between the two. So a fold reads its row again here and builds on the current
values, and a retirement closes a row only while it is latest.

No read here locks a row, because the lock order of repositories/restatement.py matters.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared.platform import metrics
from ..shared.platform.clock import now_iso
from .dedup_label_hook import emit_ingest_labels
from .ingest_plan import FACT_BASE_CONFIDENCE, FACT_BASE_IMPORTANCE, IngestPlan

_REINFORCE_IMPORTANCE_STEP: Final = 0.1


def _strengthened(row: Mapping[str, Any]) -> dict[str, Any]:
    """The confidence and the importance of *row* after one more claim states it."""
    old_conf = row.get("confidence") or FACT_BASE_CONFIDENCE
    importance = (row.get("importance") or FACT_BASE_IMPORTANCE) + _REINFORCE_IMPORTANCE_STEP
    new_conf = min(1.0, old_conf + 0.1 * (1.0 - old_conf))
    return {"confidence": new_conf, "importance": min(importance, 1.0)}


def _merged_sources(row: Mapping[str, Any], claim: Mapping[str, Any]) -> list[int]:
    return sorted(set(row.get("sourceIds") or []) | set(claim["sourceIds"]))


async def _fold_into_match(
    sm: async_sessionmaker[AsyncSession],
    match: dict[str, Any],
    plan: IngestPlan,
    claim: Mapping[str, Any],
    *,
    session: AsyncSession | None = None,
) -> None:
    """Fold a new claim INTO *match* instead of storing it as a fact of its own — the verbatim
    restatement and an adjudicated DUPLICATE alike (lesson-strengthening): asymptotic
    confidence, importance bump, decay anchor advanced to wall clock.

    A stored row is read again first, so the fold builds on its current confidence, importance
    and sources. An earlier fold of this batch or of another writer is therefore kept.

    The match takes the sources of *claim* only when both come from one session. A claim of
    another session is stored as a restatement of the match (repositories/restatement.py), so an
    erase of one session keeps what the other one states. The row's ``ts`` stays put; only
    ``lastReinforcedAt`` moves — re-stamping ``ts`` would make a merely-touched stale claim
    look freshly observed to recall's temporal window. A match still pending in this batch has
    no id yet and is merged in place on its dict, with no DB write of its own.

    *session*: when given, the writes flush onto it and the CALLER commits, joining the caller's
    shared transaction. When omitted (default): its own session + commit.
    """
    from ..repositories.restatement import fold_session, place_claim, stored_rows  # noqa: PLC0415
    from ..repositories.session_memory import reinforce_fact  # noqa: PLC0415

    if (fact_id := match.get("id")) is None:
        match.update(_strengthened(match), sourceIds=_merged_sources(match, claim))
        return
    async with fold_session(sm, session, plan.user_id) as writer:
        current = await stored_rows(writer, plan.user_id, [fact_id], with_hidden=True)
        if row := current.get(fact_id):
            match.update({key: row[key] for key in ("confidence", "importance", "sourceIds")})
        values = _strengthened(match)
        joins = await place_claim(
            writer,
            fact_id=fact_id,
            seen=plan.targets.get(fact_id),
            claim=claim,
            current_model=plan.model,
            strengthen=_strengthened,
        )
        merged = _merged_sources(match, claim) if joins else match.get("sourceIds")
        await reinforce_fact(
            writer,
            fact_id=fact_id,
            source_ids=merged if joins else None,
            touch_iso=now_iso(),
            **values,
        )
    match.update(values, sourceIds=merged)


async def _resolve_pending(session: AsyncSession, plan: IngestPlan) -> None:
    """Give each candidate that the earlier plan inserted the id of its row, and read those rows
    as targets. This transaction inserted them, so no erase can take one before the commit.

    On a SQLite file with no table rebuild yet (shared/platform/sqlite_ids.py), such a row can get
    the id of a stored target that an erase removed during a call. That target is then noted as
    gone, so ``require_targets`` discards the write."""
    from ..repositories.restatement import stored_rows  # noqa: PLC0415

    offered = [*plan.verbatim_folds, *(c for _, by_ref in plan.staged for c in by_ref.values())]
    for row in offered:
        if (inserted := plan.pending.get(row.get("id", 0))) is not None:
            row["id"] = inserted["id"]
    ids = [row["id"] for row in plan.pending.values()]
    inserted_rows = await stored_rows(session, plan.user_id, ids, with_hidden=True)
    plan.targets.update(
        {row_id: None if row_id in plan.targets else row for row_id, row in inserted_rows.items()}
    )


async def apply_ingest_plan(
    sm: async_sessionmaker[AsyncSession],
    plan: IngestPlan,
    *,
    source_ids: list[int],
    session: AsyncSession | None = None,
) -> int:
    """Write what *plan* decided about claims from *source_ids* and return ``plan.changed``. A
    plan can be applied once.

    Verbatim folds reinforce their matches first. Each adjudicated DUPLICATE folds its claim
    away. Every other claim keeps its row, and a REFINEMENT or CORRECTION also retires one
    committed row, at most once per batch. A row that another writer closed meanwhile keeps its
    successor, and the new claim retires nothing. The surviving rows, their concepts and the
    retirements are written together, so a crash never retires a row whose successor is
    missing.

    *session*: when given, every write joins it and the CALLER commits. That caller calls
    ``restatement.require_targets`` before the commit, so nothing is stored when a row that a
    claim folded into or retired is gone. A plan that was made after another plan needs the
    session on which that plan was applied.
    """
    from ..repositories.restatement import (  # noqa: PLC0415
        expect_target,
        require_targets,
        retire_latest,
    )
    from ..repositories.session_memory import insert_concepts, insert_memories  # noqa: PLC0415

    user_id, event_ts = plan.user_id, plan.event_ts
    for row in (*plan.new_rows, *plan.verbatim_claims):
        row["sourceIds"] = list(source_ids)
    if plan.pending:
        assert session is not None
        await _resolve_pending(session, plan)
    for verbatim, claim in zip(plan.verbatim_folds, plan.verbatim_claims, strict=True):
        await _fold_into_match(sm, verbatim, plan, claim, session=session)
        metrics.record_fact_ingest_outcome("band1_reinforce")
    # (stale row, its successor's row dict, outcome) — resolved to ids and written only once the
    # successor exists, inside the same transaction (see below).
    intents: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    retired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    # Staged rows an adjudicated DUPLICATE folded away, keyed by identity: two claims in
    # one batch can carry equal dicts, so `list.remove` could drop the wrong one.
    folded: set[int] = set()
    # Committed ids already retired by this batch. A stored row offered as a candidate to
    # two claims must not be retired twice — the second write would overwrite the first
    # successor pointer and leave two latest rows contradicting each other.
    retired_ids: set[int] = set()
    # Every outcome below describes a row the end-of-batch insert has yet to write, so it
    # is only true once that insert commits — a failed batch must credit nothing it rolled
    # back. A fold commits on its own and is counted immediately.
    deferred_outcomes = list(plan.deferred_outcomes)
    for (new_row, by_ref), verdict in zip(plan.staged, plan.verdicts):
        target = by_ref.get(verdict.ref) if verdict.ref is not None else None
        if target is None:
            deferred_outcomes.append(verdict.outcome)
            continue
        if verdict.decision == "DUPLICATE":
            folded.add(id(new_row))
            await _fold_into_match(sm, target, plan, new_row, session=session)
            metrics.record_fact_ingest_outcome(verdict.outcome)
            continue
        target_id = target.get("id")
        if target_id is None or target_id in retired_ids:
            deferred_outcomes.append("adjudicated_distinct")
            continue
        retired_ids.add(target_id)
        intents.append((target, new_row, verdict.outcome))
    new_rows = [row for row in plan.new_rows if id(row) not in folded]

    if new_rows:

        async def _write_new_rows(s: AsyncSession) -> None:
            ids = await insert_memories(s, new_rows, current_model=plan.model)
            for row_id, row in zip(ids, new_rows):
                row["id"] = row_id
            concept_rows = [
                {"memoryId": row["id"], "userId": user_id, "concept": concept}
                for row in new_rows
                for concept in (row.get("concepts") or [])
            ]
            if concept_rows:
                await insert_concepts(s, concept_rows)
            # Retirements ride the SAME transaction as the successors they point at:
            # committing them first would leave a crash window where the old claim is
            # retired and its replacement was never written, and the user loses the
            # knowledge outright. tvalidEnd is the successor's validity start —
            # COALESCE(tvalid, ts), and nothing writes tvalid, so event_ts (every new
            # row's ts) is exactly that.
            for stale_row, successor, outcome in intents:
                expect_target(s, stale_row["id"], plan.targets.get(stale_row["id"]))
                if await retire_latest(
                    s,
                    memory_id=stale_row["id"],
                    new_id=successor["id"],
                    tvalid_end=event_ts,
                    user_id=user_id,
                ):
                    retired.append((stale_row, successor))
                    deferred_outcomes.append(outcome)
                else:
                    deferred_outcomes.append("adjudicated_distinct")

        if session is not None:
            await _write_new_rows(session)
        else:
            async with sm() as owned:
                await _write_new_rows(owned)
                await require_targets(owned, user_id)
                await owned.commit()
    if session is not None:
        await emit_ingest_labels(
            session,
            user_id=user_id,
            project=plan.project,
            source_session_id=plan.source_session_id,
            role=plan.role,
            claim_pairs=plan.claim_pairs,
            staged=plan.staged,
            verdicts=plan.verdicts,
            folded=folded,
            supersede_intents=retired,
        )
    for outcome in deferred_outcomes:
        metrics.record_fact_ingest_outcome(outcome)
    return plan.changed
