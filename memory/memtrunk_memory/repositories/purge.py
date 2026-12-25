"""User-scoped memory purge — the GDPR Art. 17 erasure primitive.

The schema carries ZERO foreign keys (schema-wide convention — see MemoryConcept), so
nothing at the database level cascades and nothing constrains a wrong WHERE. Erasure is
therefore ENTIRELY application-enforced and ``_PURGE_MODELS`` below IS the
erasure boundary: a user-scoped memory table missing from that tuple is silently
un-erasable. The gateway's own user-scoped tables (session_content, session_import,
session_repo, tool_event, tool_usage_stat, project_link, project_link_removal, notification)
are not memory's: the purge route erases them through the host's ``capture_erasure`` repository,
resyncs the principal mirror that reflected the links it just deleted, and only then calls
memory's purge, merging the counts into one response.

Every in-scope table denormalizes the owning user (``userId``; ``memory_event`` names it
``subjectUserId``), so each is purged by one flat predicate, with no join back to a parent. One table
is the exception: ``memory_injection_signal`` has no owner column, so ``_scope`` reaches it through the user's
injection events, and the drain must delete the signals BEFORE the events, because an
event that is gone leaves its signals with no handle. That predicate appears exactly ONCE in this
module (in ``_scope``); every table and both the count and the delete path go through it.

The drain deletes the source rows first: the capture turns, then the memories and their archive
copies, then the rows that derive from them. A worker can wait for a model call while the purge
runs. It checks its sources before it writes (see repositories/erase_guard.py). Each batch takes
the erase lock of the user first. So a writer that committed before the lock of a later batch is in
reach of that batch, and a writer after it finds no source. The chunks, concepts and entity
mentions of a memory go in the transaction of its batch. A drain that stops part-way can leave other
derived rows, and the re-run removes them by ``userId``. One table drains before the sources and
again after them: the tool excerpts, because the erasure provider can delete them.

An add-on stores rows from three source tables: the capture turns, the memories and the injection
events. The transaction that deletes the last rows of one of them first calls ``erase_user`` of the
erasure provider. See "Erase safety for hooks" in shared/extensions.py.

Deletes drain in bounded batches with a commit per batch: a single
unbounded DELETE across memory_capture_turn/session_memory holds one long snapshot
and can exceed the memory-pool statement_timeout, which rolls the whole
statement back so it never converges. A partial drain is safe to resume — the
predicate carries no cursor state, so re-running finishes the job.

Completion is MEASURED, never assumed. The drain walks tables sequentially, and the capture
seams keep writing into already-drained tables. Callers therefore
re-run ``count_by_user`` afterwards and report what is left, rather than letting
the response attest a completeness the drain cannot observe.

Scope is content — not consent, not controls. Three rules decide membership, each
with a table that turns on it:

* A row whose ABSENCE is permissive is preserved, never erased. user_project_memory
  (the gateway's table; the route reports its count as ``consentPreserved``)
  holds the per-project opt-outs — recall, session_content capture,
  tool_event capture and the deep-memory
  off-exception — and every one of them defaults to ON when the row is missing, so
  deleting it would silently re-enable capture on the exact project the user had
  switched off and restart accumulating what was just erased. Preserving it is the
  privacy-preserving direction; erasing a still-active user's consent record
  belongs to account deletion, not to a memory purge. Mirrors
  session_memory.delete_by_project, which likewise erases content and leaves the
  consent row standing. The route reports the count so the choice is visible
  instead of looking like a missed table. memory_project_share is the
  mirror-image case despite looking similar (it is also a per-project opt-in
  row): its ABSENCE means "not pooled with anyone", the private and
  least-exposed default, so — unlike user_project_memory — deleting a purged
  user's membership widens nothing, and it is erased normally. project_standalone is
  preserved on the same rule as user_project_memory: the row asserts "this path is a
  project in its own right", and its ABSENCE re-enables the descendant->root fold
  (in the host application's project resolver) onto the very ancestor the user
  separated the path from — erasing it would silently re-merge a deliberately separated
  subtree's future capture and recall into its parent's scope. It also carries no content
  of its own (a project key and a timestamp), which is the third rule below independently.
* A credential table is excluded when the credential is SHARED or pool-bearing —
  other users draw on it. proxy_key, account_share_grant and the three *_account
  tables are keyed on ownerUserId, where deleting the row destroys somebody else's
  access rather than the subject's personal data. The subject's own PRIVATE
  credential config is personal data and IS erased: user_summarizer_config carries
  the user's endpoint key (sealed, or legacy plaintext) and nobody else reads it.
* A ledger of the subject's own activity is erased even when it carries no content.
  subagent_turn_fact_run holds counts, a model name, a prompt hash and a cost for each of the
  subject's finished subagent runs, keyed on userId. Those rows describe what the subject did,
  and they hold no content, like memory_injection_event and memory_recall_stat, which are erased
  too. The ledger is not a control. The spend cap rides digest_spend_daily, not this table. The
  ledger is also the done marker of its stage, and erasing it cannot cause a second paid run,
  because the same purge erases the agent_reported row that names the run.
* A control or ledger carrying no content is excluded. digest_spend_daily is the
  durable per-(user, day) accumulator behind dailyDigestSpendCapUsd;
  purging it resets the counter mid-day and silently releases a spend control —
  the same reason usage_history stays. memory_attempt_fence is retained for the
  same reason: erasing a fence row would reset its attempt counter and re-open a bounded
  paid attempt. It holds no content; whether its sessionId/project hints should be erased
  is not decided yet. memory_usefulness_backfill_run is retained as a spend control for the
  same reason (its counters bound a paid backfill); its per-judgement items carry session and
  label data and ARE erased.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

from sqlalchemy import CursorResult, Row, Table, delete, func, inspect, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..shared import extensions
from .erase_guard import lock_for_erase
from ..shared.models import (
    ConsolidationJob,
    MemoryAgentReport,
    MemoryCaptureTurn,
    MemoryConcept,
    MemoryDedupLabel,
    MemoryEntity,
    MemoryEntityMention,
    MemoryEvent,
    MemoryInjectionEvent,
    MemoryInjectionQuery,
    MemoryInjectionSignal,
    MemoryLabelStat,
    MemoryProjectShare,
    MemoryRecallStat,
    MemoryRecallTotal,
    MemoryRelation,
    MemoryServiceApiKey,
    MemoryUsefulnessBackfillItem,
    MemoryUsefulnessCrosscheck,
    MemoryUsefulnessJudgement,
    MemoryUsefulnessLabel,
    UsefulnessSettlement,
    UsefulnessToolExcerpt,
    ProjectMemorySource,
    SessionMemory,
    SessionMemoryArchive,
    SessionMemoryChunk,
    SubagentTurnFactRun,
    UserSummarizerConfig,
)

# Typed Any, not type[Base]: there is no expressible static type for "declarative
# class carrying a userId column", and a Protocol cannot also satisfy delete()/
# inspect(). The tuple's literal membership is what a reviewer audits.
_PURGE_MODELS: Final[tuple[Any, ...]] = (
    # Sources first, then the rows that derive from them. A worker that waits for a model call
    # checks these sources before it writes, so this order is what stops it from writing into a
    # table that the drain already passed. The capture turns are the source of the memories, and
    # the memories are the source of the rest.
    MemoryCaptureTurn,
    SessionMemory,
    # Inactive copies of expired memories: verbatim text of the owner, so the purge reaches them.
    # After the memories, because the retention sweep moves a memory here in one transaction.
    SessionMemoryArchive,
    MemoryAgentReport,
    MemoryUsefulnessCrosscheck,
    MemoryUsefulnessBackfillItem,
    MemoryEntityMention,
    MemoryRelation,
    MemoryConcept,
    SessionMemoryChunk,
    MemoryEntity,
    # Judge-only scrubbed tool_result excerpts: user content, keyed on userId alone.
    UsefulnessToolExcerpt,
    # Dedup adjudication labels: ids, hashes and enums, plus claim text only when an add-on stores
    # it. Keyed on userId alone, so the purge reaches every row whatever project it names.
    MemoryDedupLabel,
    # Subagent turn-facts run ledger: counts, a model name, a prompt hash and a cost, no text.
    # Keyed on userId alone, so the purge reaches every row.
    SubagentTurnFactRun,
    # Independent per-user memory-domain tables — no parent/child relationship.
    MemoryRecallStat,
    # The recall totals of the user: two counts and a start time, no text. Keyed on userId alone.
    MemoryRecallTotal,
    ConsolidationJob,
    ProjectMemorySource,
    MemoryProjectShare,
    UserSummarizerConfig,
    MemoryEvent,
    # The subject's own standalone-service credential: erasing the user must also stop their key
    # from writing new memory (only its hash and prefix are stored, never the key).
    MemoryServiceApiKey,
    # The per-event scorer rows. They carry no owner column, so they go first, while the events
    # that name the owner still exist.
    MemoryInjectionSignal,
    # Memory-injection-quality instrument (leak-free — carries no
    # content, only ids/counts/enums, but is still userId-scoped and in the erasure
    # boundary like every other table here).
    MemoryInjectionEvent,
    # The recall query text one injection event used: user content (scrubbed, capped), kept
    # apart from the content-free event row above and erased with the owner's data.
    MemoryInjectionQuery,
    # Memory outcome-learning store (leak-free — ids/counts/enums only, and
    # cumulative rather than per-event, but keyed on the RECALLING userId and therefore
    # in the erasure boundary exactly like memory_recall_stat). This purge is the one
    # sanctioned bulk delete against it: the table has no retention sweeper by design.
    MemoryLabelStat,
    UsefulnessSettlement,
    MemoryUsefulnessLabel,
    MemoryUsefulnessJudgement,
)

PURGE_TABLES: Final[tuple[str, ...]] = tuple(m.__tablename__ for m in _PURGE_MODELS)

# The tables that a hook checks before it stores a row.
_SOURCE_MODELS: Final = (MemoryCaptureTurn, SessionMemory, MemoryInjectionEvent)
_MEMORY_CHILDREN: Final = (SessionMemoryChunk, MemoryConcept, MemoryEntityMention)

_BATCH: Final = 1000


class MemoryPurgeError(Exception):
    """A purge that stopped part-way, carrying what it had already deleted.

    With no FKs and a commit per batch, a mid-drain failure leaves the user's
    memory torn across tables. The operator needs both the table it died on and
    the partial counts to audit the damage and decide to re-run.
    """

    def __init__(self, *, table: str, deleted: dict[str, int]) -> None:
        self.table = table
        self.deleted = deleted
        super().__init__(f"memory purge stopped on {table}")


def _scope(model: Any, user_id: str) -> Any:
    """The ONE scoping predicate every purged table is selected by."""
    if model is MemoryInjectionSignal:
        owned = select(MemoryInjectionEvent.id).where(MemoryInjectionEvent.userId == user_id)
        return MemoryInjectionSignal.eventId.in_(owned)
    return (model.subjectUserId if model is MemoryEvent else model.userId) == user_id


async def count_by_user(sm: async_sessionmaker[AsyncSession], user_id: str) -> dict[str, int]:
    """Rows this user owns in every purgeable table — the count-only preview.

    Iterates the same _PURGE_MODELS under the same _scope predicate as
    delete_by_user, so a preview can never describe a different table set than
    the purge that follows it.
    """
    async with sm() as session:
        return {
            model.__tablename__: await session.scalar(
                select(func.count()).select_from(model).where(_scope(model, user_id))
            )
            or 0
            for model in _PURGE_MODELS
        }


async def _delete_rows(
    session: AsyncSession, model: Any, user_id: str, rows: Sequence[Row[Any]]
) -> dict[str, int]:
    """Delete *rows*, the primary keys of one batch of *model*, and the children of a memory."""
    targets = [delete(model).where(tuple_(*inspect(model).primary_key).in_(map(tuple, rows)))]
    if model is SessionMemory:
        ids = [row.id for row in rows]
        targets += [
            delete(child).where(child.userId == user_id, child.memoryId.in_(ids))
            for child in _MEMORY_CHILDREN
        ]
    counts: dict[str, int] = {}
    for statement in targets:
        result = cast(CursorResult[Any], await session.execute(statement))
        counts[cast(Table, statement.table).name] = result.rowcount or 0
    return counts


async def _drain(
    sm: async_sessionmaker[AsyncSession],
    model: Any,
    user_id: str,
    batch: int,
    deleted: dict[str, int],
) -> None:
    """Delete this user's rows from one table in bounded batches and add the counts to *deleted*.

    One transaction per batch, so progress is durable if a later batch fails.
    Batches by primary-key tuple, which is uniform across the scalar-id tables and
    the composite-PK daily aggregates alike (row-value IN is supported by both
    Postgres and SQLite). The read decides which batch is the last one, because a
    second writer can change the row count of the delete.
    """
    pk = list(inspect(model).primary_key)
    last = False
    while not last:
        async with sm() as session, session.begin():
            await lock_for_erase(session, user_id)
            doomed = select(*pk).where(_scope(model, user_id)).limit(batch)
            rows = (await session.execute(doomed)).all()
            if (last := len(rows) < batch) and model in _SOURCE_MODELS:
                await extensions.erasure_provider().erase_user(session, user_id=user_id)
            counts = await _delete_rows(session, model, user_id, rows) if rows else {}
        for table, count in counts.items():
            deleted[table] += count


async def delete_by_user(
    sm: async_sessionmaker[AsyncSession], user_id: str, *, batch: int = _BATCH
) -> dict[str, int]:
    """Erase every memory-domain row owned by *user_id*; return per-table counts.

    Irreversible and NOT atomic — each table drains in its own committed batches
    (see the module docstring). Every key in PURGE_TABLES is present in the result
    even at zero, so an operator diffing two purges can see a table that went
    silently missing from the inventory. A child row that goes with its memory counts
    under its own table. Raises MemoryPurgeError carrying the partial counts if a table
    or the erasure provider fails; re-running resumes from whatever survived.

    The returned counts are what THIS call deleted, never a completeness claim —
    a live writer can re-materialize rows behind the drain. Callers re-run
    count_by_user afterwards to measure what is actually left.
    """
    if batch < 1:
        # .limit(0) reads nothing and the `len(rows) < batch` terminator is then
        # never true — the drain would spin forever inside the request handler.
        raise ValueError("batch must be >= 1")
    # One statement binds each key of a batch, and asyncpg refuses more than 32767.
    batch = min(batch, _BATCH)
    await extensions.erasure_provider().before_erasure(user_id)
    deleted = dict.fromkeys(PURGE_TABLES, 0)
    # A provider can delete excerpts in ``erase_user``, so a first drain counts them before that.
    for model in (UsefulnessToolExcerpt, *_PURGE_MODELS):
        table = model.__tablename__
        try:
            await _drain(sm, model, user_id, batch, deleted)
        except Exception as exc:
            raise MemoryPurgeError(table=table, deleted=deleted) from exc
    return deleted


@dataclass(frozen=True, slots=True)
class PurgeReport:
    """What a user purge did on memory's side, without raising.

    ``deleted`` is what THIS call removed (or, on a dry run, what it would). ``remaining`` is
    a post-drain re-count, ``None`` when the drain stopped on ``failed_table`` and a count on
    the same failing pool would only lose the partial evidence. Re-running resumes: every
    table delete is stateless.
    """

    deleted: dict[str, int]
    remaining: dict[str, int] | None
    failed_table: str | None


async def purge_user(
    sm: async_sessionmaker[AsyncSession], user_id: str, *, dry_run: bool = False
) -> PurgeReport:
    """Erase (or, with *dry_run*, only count) every memory-owned row of *user_id*."""
    if dry_run:
        counts = await count_by_user(sm, user_id)
        return PurgeReport(counts, counts, None)
    try:
        deleted = await delete_by_user(sm, user_id)
    except MemoryPurgeError as exc:
        return PurgeReport(dict.fromkeys(PURGE_TABLES, 0) | exc.deleted, None, exc.table)
    return PurgeReport(deleted, await count_by_user(sm, user_id), None)


__all__ = [
    "PURGE_TABLES",
    "MemoryPurgeError",
    "PurgeReport",
    "count_by_user",
    "delete_by_user",
    "purge_user",
]
