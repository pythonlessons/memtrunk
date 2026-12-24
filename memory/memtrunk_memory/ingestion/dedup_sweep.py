"""Retro dedup sweep — LLM adjudication over ALREADY-STORED durable knowledge.

The adjudicator only ever sees a claim at INGEST, against the candidates stored
at that moment. Everything ingested before it shipped, and every pair whose two halves
arrived in different digests, was never compared by anything but cosine — and cosine folded
none of it (folding precision measured low even at a strict cosine threshold, and the
lexical retirement predicate retired none of the known duplicates). So the corpus carries
cross-session duplicates that no future ingest will ever revisit. This module is the retro
pass: cluster the stored rows by cosine, hand each cluster to the SAME adjudicator, and fold
the ones it rules DUPLICATE.

It is the most destructive path in the memory pipeline — it retires rows nobody is currently
writing — so every property below is a safety property, not a feature:

- **Soft close-out only.** A loser gets ``isLatest=false`` + ``supersededBy`` +
  ``tvalidEnd`` through `supersede_memory`. Nothing here DELETEs, ever. A loser of another
  session than the survivor also gets the tier ``restated``.
- **Default ON, dry-run first.** ``memoryDedupSweepEnabled`` (env default True) is a hard
  no-op gate, and the route defaults ``dryRun=true``: the preview is the common case, the
  inverse of the user purge's confirm-first posture, because there is nothing to confirm
  until an operator has read the verdicts.
- **Bounded per invocation.** At most ``memoryDedupSweepMaxClustersPerCall`` clusters. The
  adjudicator's own per-batch retirement cap does NOT bind here (it counts
  REFINEMENT/CORRECTION, and a sweep acts on DUPLICATE), so this cap is the only thing
  between one steered reply and a mass fold. ``complete: false`` tells the caller to re-fire.
- **Idempotent + resumable** through ``session_memory."dedupCheckedAt"``: only the rows a
  verdict actually spoke about are stamped — the seed, plus the ONE candidate its ref named
  (DUPLICATE/REFINEMENT/CORRECTION) — in the SAME transaction as the merge, so a re-run
  neither re-adjudicates a judged pair nor re-spends on it; an invocation that dies mid-corpus
  loses only the cluster it was writing, since each cluster commits on its own. A candidate
  the verdict never named — every DISTINCT verdict's ref is unconditionally None, and a
  cluster of three-plus always has candidates a single ref cannot cover — is left unstamped
  on purpose: stamping it would exempt it from ever being judged, so a later pass seeds its
  own cluster from it instead. Convergence still holds: every adjudicated cluster stamps at
  least its seed, so the unswept population strictly shrinks every pass; an operator who wants
  to re-open a judged pair clears its stamp.
- **Its own budget.** ``memoryDedupSweepDailySpendCapUsd`` (default $1.00) is checked BEFORE
  the adjudication batch and accrued after it, in a `digest_spend` bucket of its own (see
  `_SPEND_BUCKET_SUFFIX`). Nested, not shared: the adjudicator separately charges the
  daily digest bucket for the same call, so sweep spend is bounded by the smaller of
  the two caps and can never eat the consolidation worker's budget.
- **Clusters never span projects.** The seed's own project (exact, NULL-safe) scopes its
  cluster, so a retro fold can never retire one project's knowledge in favour of another's —
  the leak the ingest path already closed, closed here by construction rather than by the
  caller remembering to pass a project.

Dry-run mutates no memory row — no supersede, no reinforce, no ``dedupCheckedAt`` stamp
(stamping a preview would make the next real run skip rows it never processed). It does
still call the LLM and still accrues spend: those tokens are genuinely spent, and a preview
that under-reported the bill would be the wrong lie.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..repositories.erase_guard import SourceErasedError, require_sources, surviving
from ..shared import extensions
from ..shared.dedup_label_batch import LabelClaim
from ..shared.platform.logs import logger
from ..shared.platform.clock import now_iso
from ..shared.text_scrub import scrub_for_storage
from ..clients.embedder_client import current_embedder_model
from ..shared.runtime_config import (
    bool_setting,
    get_settings,
    optional_float_setting,
    optional_int_setting,
)
from .adjudicator import (
    ClaimPair,
    StoredClaim,
    Verdict,
    adjudicate,
    effective_adjudicator_confidence_bar,
    effective_dedup_candidate_floor,
)
from .dedup_label_hook import LabelRun, claim_for, emit_dedup_labels
from .fact_quality import claim_reject_reason
from .summarizer_resolution import adjudication_available_for

# Suffix appended to the UTC day in the sweep's `digest_spend_daily` bucket key. That table
# is keyed (userId, bucketDay) with no room for a second dimension, so the sweep namespaces
# the day rather than taking a table of its own: a new user-scoped table would also have to
# be classified in the user purge inventory, and this accumulator holds nothing but a
# running dollar estimate and a call count — no content, nothing to erase. Nothing reads
# bucketDay as a date (only its two writers format it), so a suffixed key is inert.
_SPEND_BUCKET_SUFFIX = "#dedup-sweep"
# Charged per adjudicated cluster into the sweep's own bucket. Deliberately the
# adjudicator's own unpriced-model floor rather than a token estimate: it can only
# OVER-charge, and over-charging a destructive sweep's budget stops it sooner.
_ESTIMATED_COST_PER_CLUSTER_USD = 0.005
# Candidates retrieved per seed — the cluster is seed + neighbours, so this caps cluster
# width. Sized so a full batch of clusters still fits one adjudication reply.
_NEIGHBOURS_PER_SEED = 5
# Seed rows fetched per invocation, as a multiple of the cluster cap. Wider than the cap
# because a seed absorbed as another seed's neighbour never forms a cluster of its own — a
# window of exactly the cap would report `complete: false` forever on a corpus of tight
# clusters. The +1 in the query is the peek that tells "the window covered everything" from
# "there is more".
_SEED_WINDOW_FACTOR = 4
# Seed queries that may hit the memory pool's statement timeout before one call stops. Each
# timed-out seed spends the whole budget (5 s by default), so the cap bounds the DB time one
# call can burn on cold seeds.
_MAX_SEED_TIMEOUTS_PER_CALL = 3
# Rows per statement of the debris census. A page of this size reads at most about 1,800 blocks
# cold through the partial index, far under the statement budget.
_DEBRIS_CENSUS_PAGE_ROWS = 2_000


@dataclass(frozen=True, slots=True)
class _Cluster:
    """One seed row plus the stored rows it will be adjudicated against."""

    seed: dict[str, Any]
    neighbours: list[dict[str, Any]]


_LabelWrite = Callable[[AsyncSession], Awaitable[None]]


def sweep_enabled() -> bool:
    """Live admin gate for the retro dedup sweep (env default ON — it spends LLM calls)."""
    return bool_setting(
        "memoryDedupSweepEnabled", default=get_settings().memory_dedup_sweep_enabled
    )


def effective_sweep_max_clusters() -> int:
    return optional_int_setting(
        "memoryDedupSweepMaxClustersPerCall",
        env_default=get_settings().memory_dedup_sweep_max_clusters_per_call,
        lo=1,
        hi=200,
    )


def effective_sweep_spend_cap_usd() -> float:
    return optional_float_setting(
        "memoryDedupSweepDailySpendCapUsd",
        env_default=get_settings().memory_dedup_sweep_daily_spend_cap_usd,
        lo=0.0,
        hi=1_000_000.0,
    )


def _specificity_key(row: dict[str, Any]) -> tuple[int, str, int, int]:
    """Sort key electing a cluster's survivor — the HIGHEST key wins.

    (1) Longest content. Inside a pair the adjudicator has ruled to hold the same knowledge,
    the longer text is the one carrying the extra qualifier, scope or unit — the "strictly
    more specific" direction the adjudicator's own REFINEMENT definition uses — and length is
    the only specificity signal available without a second LLM call. (2) Newer `ts`: of two
    statements of the same knowledge the later one is at least as current. (3) More
    reinforcements: better corroborated. (4) Lower id, negated, purely so the election is
    deterministic when everything else ties.
    """
    return (
        len(str(row.get("content") or "")),
        str(row.get("ts") or ""),
        int(row.get("reinforcements") or 0),
        -int(row["id"]),
    )


def _cluster_view(
    cluster: _Cluster,
    *,
    verdict: Verdict,
    similarity: float,
    survivor: dict[str, Any] | None = None,
    losers: list[dict[str, Any]] | None = None,
    action: str,
    reason: str,
) -> dict[str, Any]:
    """One cluster's line in the operator report — ids, verdict and scores only.

    Deliberately carries NO claim text: the report is returned over HTTP and copied into an
    audit row, and fact content belongs in neither.
    """
    return {
        "seedId": cluster.seed["id"],
        "project": cluster.seed.get("project"),
        "memberIds": [cluster.seed["id"], *(row["id"] for row in cluster.neighbours)],
        "decision": verdict.decision,
        "confidence": verdict.confidence,
        "outcome": verdict.outcome,
        "similarity": similarity,
        "survivorId": survivor["id"] if survivor is not None else None,
        "loserIds": [row["id"] for row in (losers or [])],
        "action": action,
        "reason": reason,
    }


async def _collect_clusters(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    embedding_model: str,
    project: str | None,
    floor: float,
    max_clusters: int,
    after_id: int | None,
) -> tuple[list[_Cluster], bool, int | None, list[int]]:
    """(clusters, truncated, cursor, ids of seeds timed out) for one invocation — the whole
    candidate-generation half.

    A row already absorbed into an earlier cluster is skipped, so clusters are disjoint
    within a run. Each cluster is scoped to the SEED'S OWN project: the indexed candidate
    query applies the inclusive recall scope (own project OR global), which is right for
    recall and wrong for a destructive fold, so the rows it returns are narrowed to exact
    project equality here. *truncated* is True when the cluster cap cut the batch short or
    the seed window came back full — either way there is more corpus to sweep. *cursor* is
    the highest seed id this call examined, a seed absorbed into an earlier cluster or timed
    out included, or *after_id* when it examined none.

    A seed whose neighbour query hits the statement timeout is listed, joins no cluster and
    is never stamped, so a later call tries it again. At `_MAX_SEED_TIMEOUTS_PER_CALL` such
    seeds the call stops and reports *truncated*. Any other error propagates.
    """
    from ..repositories.session_memory import (  # noqa: PLC0415
        is_statement_timeout,
        nearest_semantic_facts,
        unswept_derived_rows,
    )

    window = max_clusters * _SEED_WINDOW_FACTOR + 1
    seeds = await unswept_derived_rows(
        sm,
        user_id=user_id,
        embedding_model=embedding_model,
        project=project,
        limit=window,
        after_id=after_id,
    )
    clusters: list[_Cluster] = []
    consumed: set[int] = set()
    cursor = after_id
    timed_out: list[int] = []
    for seed in seeds:
        if seed["id"] in consumed:
            cursor = seed["id"]
            continue
        if len(clusters) >= max_clusters:
            return clusters, True, cursor, timed_out
        cursor = seed["id"]
        consumed.add(seed["id"])
        try:
            candidates = await nearest_semantic_facts(
                sm,
                user_id=user_id,
                query_vector=list(seed["embedding"]),
                embedding_model=embedding_model,
                project=seed["project"],
                limit=_NEIGHBOURS_PER_SEED + 1,
                min_similarity=floor,
            )
        except Exception as exc:  # noqa: BLE001 — reraised unless the seed query timed out
            if not is_statement_timeout(exc):
                raise
            timed_out.append(seed["id"])
            logger.warn(
                f"[MemoryDedupSweep] seed {seed['id']} timed out ({len(timed_out)} this call)"
            )
            if len(timed_out) >= _MAX_SEED_TIMEOUTS_PER_CALL:
                return clusters, True, cursor, timed_out
            continue
        neighbours = [
            row
            for row in candidates
            if row["id"] not in consumed and row.get("project") == seed["project"]
        ][:_NEIGHBOURS_PER_SEED]
        consumed.update(row["id"] for row in neighbours)
        clusters.append(_Cluster(seed=seed, neighbours=neighbours))
    return clusters, len(seeds) >= window, cursor, timed_out


def _pair_for(cluster: _Cluster) -> ClaimPair:
    """The seed judged against its neighbours, under batch-local references.

    The adjudicator never sees a database id (see `adjudicator.StoredClaim`), so a ref is
    the neighbour's 1-based index within THIS cluster and the caller maps it back.
    """
    return ClaimPair(
        text=str(cluster.seed.get("content") or ""),
        knowledge_type=str(cluster.seed.get("knowledgeType") or "fact"),
        stored=[
            StoredClaim(
                ref=index,
                content=str(row.get("content") or ""),
                tier=str(row.get("tier") or ""),
                knowledge_type=str(row.get("knowledgeType") or ""),
                similarity=float(row.get("similarity") or 0.0),
            )
            for index, row in enumerate(cluster.neighbours, start=1)
        ],
    )


async def _apply_merge(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    survivor: dict[str, Any],
    losers: list[dict[str, Any]],
    stamp_ids: list[int],
    checked_iso: str,
    write_labels: _LabelWrite,
) -> None:
    """Fold *losers* into *survivor* and stamp the cluster, all in ONE transaction.

    Raises ``SourceErasedError`` and writes nothing when a member was erased during the
    adjudicator call. The merge would otherwise put erased ids into the lineage of the survivor,
    or hide a live row behind an erased one.

    *write_labels* hands the cluster's labels to the registered hook in a savepoint of that
    transaction, so a hook failure leaves the fold and the stamp intact.

    The survivor absorbs the SUM of every member's reinforcement counts (each loser's
    corroborations are real observations of the same knowledge — a bare +1 would drop them
    all) and the max of their importances. Each loser is SOFT closed out, pointing at the
    survivor. The survivor takes the sources of the losers of its own session only. A loser of
    another session keeps its sources and becomes a restatement of the survivor
    (repositories/restatement.py), so an erase of one session keeps what the other one states.
    The restatements of every loser move to the survivor.

    ``tvalidEnd`` is the sweep's wall clock, NOT the survivor's validity start as on the
    ingest path: a retro sweep routinely elects an OLDER row as survivor, and the ingest
    convention would then stamp an end BEFORE the loser's own `ts` — an inverted interval. A
    folded duplicate did not become false, it became redundant, and that happened now.
    """
    from ..repositories.restatement import adopt, demote, sharing_session  # noqa: PLC0415
    from ..repositories.session_memory import (  # noqa: PLC0415
        reinforce_fact,
        stamp_dedup_checked,
        supersede_memory,
    )

    members = [survivor, *losers]
    loser_ids = [row["id"] for row in losers]
    async with sm() as session:
        await require_sources(session, user_id, members)
        merged = await sharing_session(session, user_id, survivor["id"], loser_ids)
        owners = [survivor, *(row for row in losers if row["id"] in merged)]
        lineage = sorted({int(sid) for row in owners for sid in (row.get("sourceIds") or [])})
        # Restatements first, then facts. See the lock order in repositories/restatement.py.
        await adopt(session, user_id, survivor["id"], loser_ids)
        await reinforce_fact(
            session,
            fact_id=survivor["id"],
            importance=max(float(row.get("importance") or 0.0) for row in members),
            source_ids=lineage,
            touch_iso=checked_iso,
            reinforcements=sum(int(row.get("reinforcements") or 0) for row in members) + 1,
        )
        for loser in losers:
            await supersede_memory(
                session,
                memory_id=loser["id"],
                user_id=user_id,
                new_id=survivor["id"],
                tvalid_end=checked_iso,
            )
        await demote(session, user_id, set(loser_ids) - merged)
        await stamp_dedup_checked(
            session, memory_ids=stamp_ids, user_id=user_id, checked_iso=checked_iso
        )
        await write_labels(session)
        await session.commit()


async def _stamp_only(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    rows: list[dict[str, Any]],
    checked_iso: str,
    write_labels: _LabelWrite,
) -> None:
    """Mark a cluster swept without touching it — every non-merging verdict's write. Raises
    ``SourceErasedError`` when a row of *rows* was erased during the adjudicator call."""
    from ..repositories.session_memory import stamp_dedup_checked  # noqa: PLC0415

    async with sm() as session:
        await require_sources(session, user_id, rows)
        await stamp_dedup_checked(
            session,
            memory_ids=[row["id"] for row in rows],
            user_id=user_id,
            checked_iso=checked_iso,
        )
        await write_labels(session)
        await session.commit()


def _note_report_read_failure(read: str, exc: Exception, *, timed_out: bool) -> None:
    """Log a failed report-only read by exception type and timeout flag, never the message."""
    logger.warn(f"[MemoryDedupSweep] {read} failed: {type(exc).__name__} timeout={timed_out}")


async def _debris_census(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, project: str | None
) -> dict[str, Any] | None:
    """Read-only count of LATEST derived rows that are structurally malformed claims.

    The legacy extractive-summarizer debris (list fragments, mid-sentence cuts, agent
    self-narration) that predates the structural quality gate. Counted so an operator can
    SEE that population — this sweep retires none of it, deliberately:
    `claim_reject_reason` is a STRUCTURAL predicate, and bad structure is not evidence that
    the knowledge inside is wrong.

    The count is exact: every latest derived row of the scope, classified on its full text.
    The rows come in keyset pages of `_DEBRIS_CENSUS_PAGE_ROWS`, one statement and one pooled
    connection per page, so no statement reads the whole owner corpus.

    None means a page read failed. The census only fills in the report, so a failure must not
    stop the paid work behind it.
    """
    from ..repositories.session_memory import (  # noqa: PLC0415
        is_statement_timeout,
        latest_derived_text_page,
    )

    by_reason: Counter[str] = Counter()
    last_id = 0
    try:
        while True:
            page = await latest_derived_text_page(
                sm,
                user_id=user_id,
                project=project,
                after_id=last_id,
                limit=_DEBRIS_CENSUS_PAGE_ROWS,
            )
            by_reason.update(
                reason
                for _, content in page
                if (reason := claim_reject_reason(content)) is not None
            )
            if len(page) < _DEBRIS_CENSUS_PAGE_ROWS:
                break
            last_id = page[-1][0]
    except Exception as exc:  # noqa: BLE001 — a report-only read must never stop the sweep
        _note_report_read_failure("debris census", exc, timed_out=is_statement_timeout(exc))
        return None
    return {"total": by_reason.total(), "byReason": dict(sorted(by_reason.items()))}


async def _report_count(
    sm: async_sessionmaker[AsyncSession],
    *,
    read: str,
    user_id: str,
    embedding_model: str,
    project: str | None,
    up_to_id: int | None = None,
) -> int | None:
    """One report-only count of the seed predicate, or None when it failed.

    It runs after the paid adjudication, so a failure must not throw away the clusters, the
    stamps and the audit row of the call.
    """
    from ..repositories.session_memory import (  # noqa: PLC0415
        count_unswept_derived,
        is_statement_timeout,
    )

    try:
        return await count_unswept_derived(
            sm, user_id=user_id, embedding_model=embedding_model, project=project, up_to_id=up_to_id
        )
    except Exception as exc:  # noqa: BLE001 — a report-only read must never stop the sweep
        _note_report_read_failure(read, exc, timed_out=is_statement_timeout(exc))
        return None


async def _remaining(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, embedding_model: str, project: str | None
) -> int | None:
    """The report's ``remaining``, or None when the count failed."""
    return await _report_count(
        sm,
        read="remaining count",
        user_id=user_id,
        embedding_model=embedding_model,
        project=project,
    )


async def _unswept_before_cursor(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    embedding_model: str,
    project: str | None,
    after_id: int | None,
) -> int | None:
    """The report's ``unsweptBeforeCursor``, or None when the count failed.

    With no cursor nothing lies before it, so the answer is 0 and no read runs.
    """
    if after_id is None:
        return 0
    return await _report_count(
        sm,
        read="unswept-before-cursor count",
        user_id=user_id,
        embedding_model=embedding_model,
        project=project,
        up_to_id=after_id,
    )


# Tells "the census did not run" (a no-op gate: empty census) from None ("the census read failed").
_GATE_DEBRIS: Any = object()


def _report(
    *,
    user_id: str,
    project: str | None,
    dry_run: bool,
    enabled: bool = True,
    reason: str | None = None,
    clusters: list[dict[str, Any]] | None = None,
    singletons: int = 0,
    merged: int = 0,
    retired: int = 0,
    stamped: int = 0,
    remaining: int | None = None,
    complete: bool = True,
    budget_exhausted: bool = False,
    spend_usd: float = 0.0,
    debris: dict[str, Any] | None = _GATE_DEBRIS,
    next_after_id: int | None = None,
    seeds_timed_out_ids: list[int] | None = None,
    unswept_before_cursor: int | None = None,
) -> dict[str, Any]:
    """The one response/audit shape, so a no-op and a full sweep answer identically.

    ``remaining`` is None when it was not measured (the no-op gates run no query at all, and a
    failed count is not a measurement) — never 0, which would claim a swept corpus the sweep
    never looked at. It counts rows with no ``dedupCheckedAt`` stamp, so it does NOT fall during
    dry runs. ``debris`` is None when it was not measured: a call with an ``after_id`` skips the
    census, and a failed census read gives None too. The first call of a pass measures it, and
    the no-op gates report an empty census. ``nextAfterId`` is the highest seed id the call examined, or the ``after_id``
    it was given when it examined none: pass it as the next call's ``after_id`` to judge new
    seeds, on a real run too. ``seedsTimedOutIds`` lists the seeds whose neighbour query hit the
    statement timeout, in examination order, and ``seedsTimedOut`` counts them: they were
    examined, skipped and left unstamped. ``unsweptBeforeCursor`` counts the unswept rows at or
    below the cursor the call was given. It is None when it was not measured, like ``remaining``.
    """
    views = clusters or []
    timed_out_ids = seeds_timed_out_ids or []
    return {
        "userId": user_id,
        "project": project,
        "dryRun": dry_run,
        "enabled": enabled,
        "reason": reason,
        "scanned": len(views) + singletons,
        "singletons": singletons,
        "adjudicated": len(views),
        "clusters": views,
        "merged": merged,
        "reported": sum(view["action"] == "reported" for view in views),
        "retired": retired,
        "stamped": stamped,
        "remaining": remaining,
        "complete": complete,
        "budgetExhausted": budget_exhausted,
        "spendUsd": round(spend_usd, 6),
        "debris": {"total": 0, "byReason": {}} if debris is _GATE_DEBRIS else debris,
        "nextAfterId": next_after_id,
        "seedsTimedOut": len(timed_out_ids),
        "seedsTimedOutIds": timed_out_ids,
        "unsweptBeforeCursor": unswept_before_cursor,
    }


async def run_dedup_sweep(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    project: str | None = None,
    dry_run: bool = True,
    after_id: int | None = None,
) -> dict[str, Any]:
    """Adjudicate one bounded batch of *user_id*'s stored duplicate clusters.

    Returns the operator report (see `_report`) — ids, verdicts and counts, never claim text.
    ``complete: false`` means re-fire: the per-call cluster cap truncated the batch, more
    unswept rows remain, the daily sweep budget stopped it, or the call stopped at its third
    timed-out seed. One or two timed-out seeds leave ``complete`` true and show only in
    `seedsTimedOut` and `seedsTimedOutIds`. A dry run stamps nothing, and a real run leaves a
    timed-out seed unstamped. Both re-fire with *after_id* set to the previous report's
    ``nextAfterId``. A call with *after_id* skips the debris census and reports
    ``debris: None``, so only the first call of a pass measures it. After ``complete`` is true,
    a new pass with no *after_id* is needed while ``unsweptBeforeCursor`` or ``remaining`` is
    above 0.

    *project* narrows the sweep to one project; None sweeps every project, still clustering
    strictly within each. Every DUPLICATE verdict clearing
    ``memoryDedupAdjudicatorConfidenceBar`` folds its pair; every other verdict — DISTINCT, a
    below-bar one, and REFINEMENT/CORRECTION (a retro sweep has no newer claim to store, so
    it has no business retiring anything on that evidence) — is reported and left alone.
    """
    if not sweep_enabled():
        return _report(
            user_id=user_id,
            project=project,
            dry_run=dry_run,
            next_after_id=after_id,
            enabled=False,
            reason="memoryDedupSweepEnabled is off",
        )
    if (model := current_embedder_model()) is None:
        return _report(
            user_id=user_id,
            project=project,
            dry_run=dry_run,
            next_after_id=after_id,
            reason="no embedder model — stored vectors cannot be compared",
        )
    # Ahead of the scan on purpose: without it every pair fail-opens to DISTINCT while
    # _charge_sweep still bills the batch — budget spent to fold nothing.
    # enabled stays True, like the embedder-model check above and unlike the toggle check:
    # the frontend renders a hardcoded "the retro dedup sweep is off" string for enabled=False
    # and the server's own reason only for enabled + reason, so enabling would make the UI lie.
    if not await adjudication_available_for(sm, user_id):
        return _report(
            user_id=user_id,
            project=project,
            dry_run=dry_run,
            next_after_id=after_id,
            reason=(
                "no adjudication-capable summarizer resolves for the adjudicator task — nothing "
                "can fold until a candidate covering the Adjudicator task is configured in the "
                "Summarizer card on the Memory page"
            ),
        )

    debris = (
        None if after_id is not None else await _debris_census(sm, user_id=user_id, project=project)
    )
    clusters, truncated, cursor, timed_out_ids = await _collect_clusters(
        sm,
        user_id=user_id,
        embedding_model=model,
        project=project,
        floor=effective_dedup_candidate_floor(),
        max_clusters=effective_sweep_max_clusters(),
        after_id=after_id,
    )
    pairs = [_pair_for(cluster) for cluster in clusters if cluster.neighbours]
    bucket_day = datetime.now(UTC).strftime("%Y-%m-%d") + _SPEND_BUCKET_SUFFIX
    spent = await _sweep_spend(sm, user_id=user_id, bucket_day=bucket_day)
    if pairs and spent >= effective_sweep_spend_cap_usd():
        return _report(
            user_id=user_id,
            project=project,
            dry_run=dry_run,
            next_after_id=after_id,
            reason="daily sweep spend cap reached",
            remaining=await _remaining(sm, user_id=user_id, embedding_model=model, project=project),
            unswept_before_cursor=await _unswept_before_cursor(
                sm, user_id=user_id, embedding_model=model, project=project, after_id=after_id
            ),
            complete=False,
            budget_exhausted=True,
            spend_usd=spent,
            debris=debris,
            seeds_timed_out_ids=timed_out_ids,
        )

    verdicts = await adjudicate(sm, user_id=user_id, pairs=pairs)
    if pairs:
        spent = await _charge_sweep(
            sm, user_id=user_id, bucket_day=bucket_day, clusters=len(pairs), spent=spent
        )
    views, singletons, merged, retired, stamped = await _apply_verdicts(
        sm, user_id=user_id, clusters=clusters, verdicts=verdicts, dry_run=dry_run
    )
    return _report(
        user_id=user_id,
        project=project,
        dry_run=dry_run,
        clusters=views,
        singletons=singletons,
        merged=merged,
        retired=retired,
        stamped=stamped,
        remaining=await _remaining(sm, user_id=user_id, embedding_model=model, project=project),
        unswept_before_cursor=await _unswept_before_cursor(
            sm, user_id=user_id, embedding_model=model, project=project, after_id=after_id
        ),
        complete=not truncated,
        spend_usd=spent,
        debris=debris,
        next_after_id=cursor,
        seeds_timed_out_ids=timed_out_ids,
    )


async def _apply_verdicts(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    clusters: list[_Cluster],
    verdicts: list[Verdict],
    dry_run: bool,
) -> tuple[list[dict[str, Any]], int, int, int, int]:
    """Apply — or in dry-run merely describe — one verdict per adjudicated cluster.

    Returns (cluster views, singletons, clusters merged, rows retired, rows stamped). Only the
    rows a verdict actually spoke about are stamped: the seed, plus the ONE neighbour its ref
    named (never true of DISTINCT — see `adjudicator.Verdict.ref`). A cluster with no
    neighbour was never adjudicated at all: its seed is stamped as checked and counted as a
    singleton, which is what makes a second pass over a fully-swept corpus spend nothing. Every
    OTHER neighbour a cluster showed the adjudicator is deliberately left unstamped, so a later
    pass can seed its own cluster from it instead of being permanently exempted by a verdict
    that was never about it.

    With a registered ``dedup_labels`` hook, each adjudicated cluster's label goes to it in the
    transaction of the cluster's write. A dry run collects them and hands them over once, in a
    transaction of its own that touches no memory row.

    A cluster whose seed or named neighbour was erased during the adjudicator call gets no write
    and no label. Its view reads ``skipped``. In a dry run only an erased seed drops the label,
    because a label holds the text of its seed and only the ids of the neighbours.
    """
    bar = effective_adjudicator_confidence_bar()
    checked_iso = now_iso()
    adjudicated = iter(verdicts)
    views: list[dict[str, Any]] = []
    singletons = merged = retired = stamped = 0
    labels_on = extensions.get_dedup_labels() is not None
    run = LabelRun.new()
    dry_claims: list[LabelClaim] = []
    dry_seeds: list[dict[str, Any]] = []
    for cluster in clusters:
        target: dict[str, Any] | None = None
        survivor: dict[str, Any] | None = None
        losers: list[dict[str, Any]] = []
        label_claims: list[LabelClaim] = []
        if not cluster.neighbours:
            singletons += 1
        elif (verdict := next(adjudicated, None)) is not None:
            target = (
                cluster.neighbours[verdict.ref - 1]
                if verdict.ref is not None and 1 <= verdict.ref <= len(cluster.neighbours)
                else None
            )
            scored = target if target is not None else cluster.neighbours[0]
            similarity = float(scored.get("similarity") or 0.0)
            if target is None or verdict.decision != "DUPLICATE":
                views.append(
                    _cluster_view(
                        cluster,
                        verdict=verdict,
                        similarity=similarity,
                        action="reported",
                        reason=(
                            f"{verdict.decision} — no fold" if target is not None else "no target"
                        ),
                    )
                )
            elif verdict.confidence < bar:
                views.append(
                    _cluster_view(
                        cluster,
                        verdict=verdict,
                        similarity=similarity,
                        action="reported",
                        reason=f"confidence {verdict.confidence:.2f} below the {bar:.2f} bar",
                    )
                )
            else:
                ranked = sorted([cluster.seed, target], key=_specificity_key, reverse=True)
                survivor, losers = ranked[0], ranked[1:]
                views.append(
                    _cluster_view(
                        cluster,
                        verdict=verdict,
                        similarity=similarity,
                        survivor=survivor,
                        losers=losers,
                        action="wouldMerge" if dry_run else "merged",
                        reason="kept the most specific member",
                    )
                )
            if labels_on and (
                claim := _cluster_label_claim(
                    cluster, verdict, merged=survivor is not None, dry_run=dry_run
                )
            ):
                label_claims.append(claim)
        if dry_run:
            merged += survivor is not None
            dry_claims += label_claims
            dry_seeds += [cluster.seed] if label_claims else []
            continue
        write_labels = partial(
            emit_dedup_labels,
            run=run,
            user_id=user_id,
            session_id=None,
            source_path="retro-sweep",
            claims=label_claims,
        )
        stamp_rows = [cluster.seed] if target is None else [cluster.seed, target]
        stamp_ids = [row["id"] for row in stamp_rows]
        try:
            if survivor is not None and losers:
                await _apply_merge(
                    sm,
                    user_id=user_id,
                    survivor=survivor,
                    losers=losers,
                    stamp_ids=stamp_ids,
                    checked_iso=checked_iso,
                    write_labels=write_labels,
                )
                merged += 1
                retired += len(losers)
            else:
                await _stamp_only(
                    sm,
                    user_id=user_id,
                    rows=stamp_rows,
                    checked_iso=checked_iso,
                    write_labels=write_labels,
                )
        except SourceErasedError:
            logger.info(f"[MemoryDedupSweep] cluster of seed {cluster.seed['id']} skipped")
            if cluster.neighbours:
                views[-1].update(
                    action="skipped", survivorId=None, loserIds=[], reason="a row was erased"
                )
            continue
        stamped += len(stamp_ids)
    await _emit_dry_labels(sm, run=run, user_id=user_id, claims=dry_claims, seeds=dry_seeds)
    return views, singletons, merged, retired, stamped


def _cluster_label_claim(
    cluster: _Cluster, verdict: Verdict, *, merged: bool, dry_run: bool
) -> LabelClaim | None:
    """The label claim of one adjudicated cluster under the seed's project, or None.

    None means the model gave no answer or the build failed. A failure is logged by type only.
    """
    seed = cluster.seed
    try:
        return claim_for(
            text=scrub_for_storage(str(seed.get("content") or "")),
            project=seed["project"],
            tier=seed.get("tier"),
            knowledge_type=seed.get("knowledgeType"),
            incoming_memory_id=seed["id"],
            applied=("wouldMerge" if dry_run else "folded") if merged else "reported",
            candidates=dict(enumerate(cluster.neighbours, start=1)),
            verdict=verdict,
        )
    except Exception as exc:  # fail-open: a label build must never decide the sweep
        logger.warn(f"[MemoryDedupSweep] label build failed: {type(exc).__name__}")
        return None


async def _emit_dry_labels(
    sm: async_sessionmaker[AsyncSession],
    *,
    run: LabelRun,
    user_id: str,
    claims: list[LabelClaim],
    seeds: list[dict[str, Any]],
) -> None:
    """Hand a dry run's claims to the hook in one short transaction that touches no memory row.
    A claim holds the text of its seed, so only a seed of *seeds* that survives keeps its claim."""
    if not claims:
        return
    try:
        async with sm() as session:
            alive = await surviving(session, user_id, seeds)
            claims = [claim for claim in claims if claim.incoming_memory_id in alive]
            await emit_dedup_labels(
                session,
                run=run,
                user_id=user_id,
                session_id=None,
                source_path="retro-sweep",
                claims=claims,
                dry_run=True,
            )
            await session.commit()
    except Exception as exc:  # fail-open: a preview report must not depend on the label hook
        logger.warn(f"[MemoryDedupSweep] dry-run label write failed: {type(exc).__name__}")


async def _sweep_spend(
    sm: async_sessionmaker[AsyncSession], *, user_id: str, bucket_day: str
) -> float:
    """Today's accrued sweep spend, or the cap itself on a lookup failure — err toward NOT
    spending, exactly as the daily digest gate does."""
    from ..repositories import digest_spend  # noqa: PLC0415

    try:
        return await digest_spend.get_daily_cost(sm, user_id=user_id, bucket_day=bucket_day)
    except Exception as exc:  # noqa: BLE001 — a budget outage must never authorize spend
        logger.warn(f"[MemoryDedupSweep] budget lookup failed: {type(exc).__name__}")
        return effective_sweep_spend_cap_usd()


async def _charge_sweep(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    bucket_day: str,
    clusters: int,
    spent: float,
) -> float:
    """Accrue this invocation's adjudication estimate and return the new running total.

    Charged whether or not the reply was usable — a prompt that reliably fails still spent
    tokens, and charging only successes would leave that unbounded.
    """
    from ..repositories import digest_spend  # noqa: PLC0415

    cost = _ESTIMATED_COST_PER_CLUSTER_USD * clusters
    try:
        await digest_spend.add_daily_cost(sm, user_id=user_id, bucket_day=bucket_day, cost_usd=cost)
    except Exception as exc:  # noqa: BLE001 — accounting must not decide the verdicts
        logger.warn(f"[MemoryDedupSweep] spend accounting failed: {type(exc).__name__}")
    return spent + cost


__all__ = ["run_dedup_sweep", "sweep_enabled"]
