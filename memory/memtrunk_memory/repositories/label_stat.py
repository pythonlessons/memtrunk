"""Repository for MemoryLabelStat rows (cumulative memory outcome-label aggregates).

Rows hold only scope ids, counts and label enums — never recalled content, never query
text, never rendered block text. Upsert-increments via the
dialect INSERT ... ON CONFLICT DO UPDATE construct, one statement per distinct key,
mirroring recall_stat.record_summary — minus its UTC-day bucket, because this table is
cumulative by design (see the model docstring for why it has no retention sweeper).

Every function is self-scoped: it takes user_id and never reads or writes another user's
rows. The caller opens the session and commits; nothing here commits.

label_aggregate is the read side, for the memory-outcome overview
(memory/admin/reads.py). It needs no SQL-side SUM/GROUP BY: the composite primary key
already guarantees at most one row per (scopeKind, scopeKey, userId, label), so `count`
on each row IS the cumulative total for that combination — a plain SELECT plus an
in-Python fold is enough.

Outcome instrument v2 writes an entirely separate set of ".v2" scope kinds, so a
v1 label (scored against full stored content, v1 reply join) and a v2 label (scored against
the rendered prefix, composite reply join) can never fold into the same count. v1 readers —
label_aggregate and the auto-recall suppression predicate — never look at them;
label_aggregate_v2 is the only reader.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any, Final, cast

from sqlalchemy import CursorResult, String, case, cast as sql_cast, delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..shared.models import MemoryLabelStat, SessionMemory

# byScopeKind breakdown axes — deliberately excludes "memory" (cardinality: one row per
# memory id is not a meaningful breakdown axis; it is the lossless source for the
# top-level totals instead).
_ROW_SCOPE_KINDS = ("tier", "knowledgeType", "ageBucket", "project")

# Scope kinds keyed on a memory id as text — the ones a memory/session/project delete must
# clear. Both versions, because "memory.v2" is "memory"'s structural twin on the same ids.
MEMORY_SCOPE_KINDS: Final = ("memory", "memory.v2")
_ROW_SCOPE_KINDS_V2: Final = tuple(f"{kind}.v2" for kind in _ROW_SCOPE_KINDS)
PAIRED_TIER_SCOPE: Final = "pairedTier.v2"
PLACEBO_TIER_SCOPE: Final = "placeboTier.v2"


async def record_labels(
    session: AsyncSession,
    *,
    user_id: str,
    seen_at: str,
    labels: Sequence[tuple[str, str | None, str]],
) -> None:
    """Upsert-increment one scoring pass's outcome labels for the RECALLING *user_id*.

    *labels* is a sequence of (scopeKind, scopeKey, label) triples; a repeated triple
    within one call increments that row once per occurrence, folded through a Counter into
    a single statement per distinct key. A scopeKey of None is stored under the ""
    sentinel (mirrors MemoryRecallStat.project's "" for "no project") since a nullable
    column cannot sit in a composite primary key.

    *count* accumulates across calls; *lastSeenAt* is a plain overwrite — the question it
    answers is "when was this scope last labelled", not "how long has it been labelled".
    """
    deltas: Counter[tuple[str, str, str]] = Counter()
    for scope_kind, scope_key, label in labels:
        deltas[(scope_kind, scope_key or "", label)] += 1

    insert = pg_insert if session.bind.dialect.name == "postgresql" else sqlite_insert
    for (scope_kind, scope_key, label), count in deltas.items():
        stmt = insert(MemoryLabelStat).values(
            scopeKind=scope_kind,
            scopeKey=scope_key,
            userId=user_id,
            label=label,
            count=count,
            lastSeenAt=seen_at,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                MemoryLabelStat.scopeKind,
                MemoryLabelStat.scopeKey,
                MemoryLabelStat.userId,
                MemoryLabelStat.label,
            ],
            set_={
                "count": MemoryLabelStat.count + stmt.excluded["count"],
                "lastSeenAt": stmt.excluded["lastSeenAt"],
            },
        )
        await session.execute(stmt)


async def delete_memory_labels_for_project(
    session: AsyncSession, *, user_id: str, project: str | None
) -> int:
    """Delete this user's scopeKind='memory' / 'memory.v2' label rows for one project's memories.

    Orphan cleanup for the project-delete seam (memory/admin/projects.py), NOT a
    retention sweep — memory_label_stat has none by design. MUST run BEFORE
    session_memory.delete_by_project inside the same transaction: scopeKey is the memory
    id as text and these aggregate rows carry no memoryId of their own, so the doomed id
    set only exists while the parent rows do. The ids stay inside SQL (cast to text
    server-side) rather than being materialized: a large project can hold six figures of
    memories, well past Postgres' bind-parameter ceiling for an IN list.

    *project* None targets the "(none)" NULL-project bucket, reproducing
    session_memory.delete_null_project's predicate — both branches must select the same
    memory set the content delete does, or a label row outlives its memory. The coarser
    scopeKinds are deliberately untouched: they aggregate over memories from every
    project, so a single project's delete does not invalidate them.
    """
    clause = (
        SessionMemory.project.is_(None) if project is None else SessionMemory.project == project
    )
    doomed = select(sql_cast(SessionMemory.id, String)).where(
        SessionMemory.userId == user_id, clause
    )
    result = await session.execute(
        delete(MemoryLabelStat).where(
            MemoryLabelStat.userId == user_id,
            MemoryLabelStat.scopeKind.in_(MEMORY_SCOPE_KINDS),
            MemoryLabelStat.scopeKey.in_(doomed),
        )
    )
    return cast(CursorResult[Any], result).rowcount or 0


async def suppressed_memory_ids(
    session: AsyncSession, *, user_id: str, min_neutral: int
) -> frozenset[str]:
    """Memory ids (as text scope keys) this user has seen *min_neutral*+ times without one
    attribution — the auto-recall suppression predicate (see shared/recall_suppression.py).

    Aggregated in SQL rather than folded in Python like ``label_aggregate``: that read is a
    whole-corpus rollup for one overview request, this one runs on the RECALL path, where
    returning only the (normally few) qualifying keys instead of every label row is what
    keeps the cost proportional to the answer. The composite primary key means at most one
    row per label per scope, so each ``SUM`` folds at most two rows per group.

    Both sums match a literal label string, so any value that is neither ``"neutral"`` nor
    ``"attributed"`` contributes 0 to each and is inert here — the predicate neither counts
    an unrecognized label toward the threshold nor lets one immunize a memory.

    Scoped to ``scopeKind='memory'``: the coarse scopeKinds (tier, knowledgeType,
    ageBucket, project) aggregate across many memories, so a neutral streak there says
    nothing about any single row and reading them would suppress whole categories at once.
    """
    neutral = func.sum(case((MemoryLabelStat.label == "neutral", MemoryLabelStat.count), else_=0))
    attributed = func.sum(
        case((MemoryLabelStat.label == "attributed", MemoryLabelStat.count), else_=0)
    )
    rows = await session.execute(
        select(MemoryLabelStat.scopeKey)
        .where(MemoryLabelStat.userId == user_id, MemoryLabelStat.scopeKind == "memory")
        .group_by(MemoryLabelStat.scopeKey)
        .having(neutral >= min_neutral)
        .having(attributed == 0)
    )
    return frozenset(rows.scalars())


def _row_breakdown(labels: Counter[str]) -> dict[str, Any]:
    """One scopeKey's (or the top-level memory-scoped) three-way label breakdown.

    ``total`` stays the MEASURABLE base — attributed plus neutral — and excludes
    ``unscored``, which counts rendered rows the detector could not evaluate at all (no
    resolvable memory content, or one side under the length floor). Those rows are not
    evidence a memory went unused, so folding them into ``total`` would dilute
    ``attributionRate`` rather than correct it.

    ``labelRows`` is every counted label value, recognized or not (``Counter.total()``),
    so a future unrecognized label still dilutes ``scoredShare`` — the coverage figure,
    ``total / labelRows`` — instead of silently vanishing from both ends of the fraction.
    Both rates are ``None``, never ``0.0``, when their OWN denominator is zero — a literal
    zero would claim a measurement nobody made.
    """
    attributed = labels.get("attributed", 0)
    neutral = labels.get("neutral", 0)
    total = attributed + neutral
    label_rows = labels.total()
    return {
        "attributed": attributed,
        "neutral": neutral,
        "unscored": labels.get("unscored", 0),
        "total": total,
        "labelRows": label_rows,
        "attributionRate": (attributed / total) if total else None,
        "scoredShare": (total / label_rows) if label_rows else None,
    }


async def label_aggregate(session: AsyncSession, user_id: str) -> dict[str, Any]:
    """Read-side rollup of this user's MemoryLabelStat rows, for the memory-outcome
    overview (memory/admin/reads.py).

    Top-level totals/rates are sourced from scopeKind='memory' alone — the only
    lossless scope kind (the worker always writes a memory-scoped label for every
    resolvable rendered id, but skips tier/knowledgeType/ageBucket for the rendered
    ids whose row no longer resolves by scoring time).

    ``totalLabeled`` is the measurable base, not every label row: an unscored rendered row
    lands in ``unscored`` beside it rather than in ``attributionRate``'s denominator.
    ``labelRows`` sums every label value and is ``scoredShare``'s own denominator.
    """
    rows = (
        await session.execute(
            select(
                MemoryLabelStat.scopeKind,
                MemoryLabelStat.scopeKey,
                MemoryLabelStat.label,
                MemoryLabelStat.count,
            ).where(MemoryLabelStat.userId == user_id)
        )
    ).all()

    memory_totals: Counter[str] = Counter()
    by_scope: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for scope_kind, scope_key, label, count in rows:
        if scope_kind == "memory":
            memory_totals[label] += count
        elif scope_kind in _ROW_SCOPE_KINDS:
            by_scope[scope_kind][scope_key][label] += count

    memory_breakdown = _row_breakdown(memory_totals)
    return {
        "totalLabeled": memory_breakdown["total"],
        "attributed": memory_breakdown["attributed"],
        "neutral": memory_breakdown["neutral"],
        "unscored": memory_breakdown["unscored"],
        "labelRows": memory_breakdown["labelRows"],
        "attributionRate": memory_breakdown["attributionRate"],
        "scoredShare": memory_breakdown["scoredShare"],
        "byScopeKind": {
            scope_kind: {
                scope_key: _row_breakdown(labels)
                for scope_key, labels in by_scope[scope_kind].items()
            }
            for scope_kind in _ROW_SCOPE_KINDS
        },
    }


def _placebo_excess_row(paired: Counter[str], placebo: Counter[str]) -> dict[str, Any]:
    """One tier's paired-vs-placebo readout: the REAL attribution rate against the PLACEBO
    rate for the SAME rendered rows, scored against a same-user, different-session reply.

    The worker writes a pair only when BOTH sides were measurable (otherwise it writes an
    ``unscored`` pair), so ``paired.total == placebo.total`` by construction and ``n`` is the
    one shared measured denominator; the excluded-pair count is ``unscored``. Both sides still
    go through _row_breakdown so their coverage stays visible.

    ``placeboExcess`` is the FRACTIONAL rate difference (0.05 == 5 percentage points) and
    ``placeboExcessPp`` the same figure ×100; both None when either side has no measurable
    base. It is an overlap signal — how much more a reply shares text with the memory than an
    unrelated same-length reply does — not causal proof and not an answer-quality score.
    """
    paired_breakdown = _row_breakdown(paired)
    placebo_breakdown = _row_breakdown(placebo)
    paired_rate = paired_breakdown["attributionRate"]
    placebo_rate = placebo_breakdown["attributionRate"]
    excess = None if paired_rate is None or placebo_rate is None else paired_rate - placebo_rate
    return {
        "paired": paired_breakdown,
        "placebo": placebo_breakdown,
        "n": paired_breakdown["total"],
        "placeboExcess": excess,
        "placeboExcessPp": None if excess is None else excess * 100,
    }


async def label_aggregate_v2(session: AsyncSession, user_id: str) -> dict[str, Any] | None:
    """Read-side rollup of this user's outcome-instrument-v2 labels, or None when the user
    has none (so a caller can leave its v1 payload byte-identical until v2 is in use).

    Same _row_breakdown shape as the v1 rollup, sourced from the ".v2" scope kinds alone, with
    byScopeKind keyed WITHOUT the suffix (the enclosing object already says v2), plus
    ``placeboExcess``: per tier, the paired vs placebo rates (see _placebo_excess_row).
    """
    rows = (
        await session.execute(
            select(
                MemoryLabelStat.scopeKind,
                MemoryLabelStat.scopeKey,
                MemoryLabelStat.label,
                MemoryLabelStat.count,
            ).where(
                MemoryLabelStat.userId == user_id,
                MemoryLabelStat.scopeKind.in_(
                    ("memory.v2", *_ROW_SCOPE_KINDS_V2, PAIRED_TIER_SCOPE, PLACEBO_TIER_SCOPE)
                ),
            )
        )
    ).all()
    if not rows:
        return None
    memory_totals: Counter[str] = Counter()
    by_scope: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    paired: dict[str, Counter[str]] = defaultdict(Counter)
    placebo: dict[str, Counter[str]] = defaultdict(Counter)
    for scope_kind, scope_key, label, count in rows:
        if scope_kind == "memory.v2":
            memory_totals[label] += count
        elif scope_kind == PAIRED_TIER_SCOPE:
            paired[scope_key][label] += count
        elif scope_kind == PLACEBO_TIER_SCOPE:
            placebo[scope_key][label] += count
        else:
            by_scope[scope_kind][scope_key][label] += count
    memory = _row_breakdown(memory_totals)
    return {
        "totalLabeled": memory["total"],
        "attributed": memory["attributed"],
        "neutral": memory["neutral"],
        "unscored": memory["unscored"],
        "labelRows": memory["labelRows"],
        "attributionRate": memory["attributionRate"],
        "scoredShare": memory["scoredShare"],
        "byScopeKind": {
            scope_kind.removesuffix(".v2"): {
                scope_key: _row_breakdown(labels)
                for scope_key, labels in by_scope[scope_kind].items()
            }
            for scope_kind in _ROW_SCOPE_KINDS_V2
        },
        "placeboExcess": {
            tier: _placebo_excess_row(paired[tier], placebo[tier])
            for tier in sorted(paired.keys() | placebo.keys())
        },
    }


__all__ = [
    "MEMORY_SCOPE_KINDS",
    "PAIRED_TIER_SCOPE",
    "PLACEBO_TIER_SCOPE",
    "record_labels",
    "delete_memory_labels_for_project",
    "label_aggregate",
    "label_aggregate_v2",
    "suppressed_memory_ids",
]
