"""The plan half of `ingest_facts`: every read and every external call, and no write.

`plan_ingest` embeds the claims, retrieves the dedup candidates of each claim, decides the
cheap verbatim folds and runs the one batched adjudicator call. It returns an `IngestPlan`.
`ingest_apply.apply_ingest_plan` turns that plan into writes. A caller that needs the
decisions without the writes calls `plan_ingest` alone and reads the plan.

No transaction is open during the embedding call or the adjudicator call. The stored rows are
read in short sessions that close before each call. So the apply step reads each target again.

This module must not import `consolidation` at module level, because `consolidation` imports
this module. The collaborators that tests patch on `consolidation` arrive through `PlanHooks`.
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Final, NamedTuple, cast

from sqlalchemy import text as sql_text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession, async_sessionmaker

from ..clients.embedder_client import current_embedder_model, embed_documents_off_loop, get_embedder
from ..shared.platform.clock import now_iso
from ..shared.runtime_config import get_settings, optional_int_setting
from ..shared.text_scrub import scrub_derived_text
from .adjudicator import (
    ClaimPair,
    StoredClaim,
    Verdict,
    adjudicate,
    effective_dedup_candidate_floor,
    effective_semantic_duplicate_ceiling,
)
from .concepts import extract_concepts

FACT_BASE_CONFIDENCE: Final = 0.6
FACT_BASE_IMPORTANCE: Final = 0.6
PROCEDURE_BASE_IMPORTANCE: Final = 0.6


async def apply_worker_statement_timeout(session: AsyncSession, timeout_ms: int) -> None:
    """Raise this transaction's statement_timeout above the memory-pool listener's 5s default,
    for the rest of *session*'s transaction.

    A later ``SET LOCAL`` in the same transaction supersedes the listener's ``after_begin``
    value. Under PgBouncer transaction pooling a session-level GUC would not reliably reach the
    statement that needs it. The worker calls this first in each write transaction and in each
    short session that reads for a plan. Every other memory-pool transaction keeps the default.
    Postgres only, because SQLite has no ``statement_timeout``. *timeout_ms* is an int from
    validated settings bounds, so the f-string is no injection surface. ``SET`` rejects bind
    parameters. A failure propagates, because keeping the 5s default silently is the bug that
    this exists to fix.
    """
    if cast(AsyncEngine | AsyncConnection, session.bind).dialect.name != "postgresql":
        return
    await session.execute(sql_text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))


@asynccontextmanager
async def _reading(
    sm: async_sessionmaker[AsyncSession], timeout_ms: int | None
) -> AsyncIterator[AsyncSession]:
    """A short session for the reads of a plan. The caller closes it before its next slow call."""
    async with sm() as session:
        if timeout_ms is not None:
            await apply_worker_statement_timeout(session, timeout_ms)
        yield session


def procedure_ingest_kwargs(procedures: list[str]) -> dict[str, Any]:
    """The claims, tier, role and importance that the procedural tier ingests *procedures* with."""
    return {
        "facts": [{"text": text, "type": "workflow"} for text in procedures],
        "tier": "procedural",
        "role": "procedure",
        "importance": PROCEDURE_BASE_IMPORTANCE,
    }


def effective_dedup_candidates_per_fact() -> int:
    """Stored candidates offered to the adjudicator per incoming claim."""
    return optional_int_setting(
        "memoryDedupCandidatesPerFact",
        env_default=get_settings().memory_dedup_candidates_per_fact,
        lo=1,
        hi=25,
    )


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity (mirrors repositories.session_memory's private helper)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def find_duplicate(
    fact: str,
    vec: list[float] | None,
    existing: list[dict[str, Any]],
    threshold: float,
) -> tuple[dict[str, Any] | None, float]:
    """The BEST existing row *fact* matches and that row's similarity, else (None, 0.0).

    Embedding cosine when both sides have vectors; exact casefolded-text equality
    (similarity 1.0) as the degraded no-embedder fallback (better than inserting
    obvious dupes). Best rather than first: `verbatim_match` bands the returned score
    against the duplicate ceiling, and a first-match scan could hand back a merely
    related row and hide a verbatim twin sitting behind it. The score rides alongside
    rather than being stamped onto the row: rows returned out of the pending in-batch
    list are handed to `insert_memories` verbatim, where a stray key would reach the
    ORM constructor.
    """
    fact_key = fact.casefold().strip()
    scored: list[tuple[dict[str, Any], float]] = []
    for row in existing:
        other_vec = row.get("embedding")
        if vec is not None and other_vec is not None:
            if (score := _cosine(vec, list(other_vec))) >= threshold:
                scored.append((row, score))
        elif str(row.get("content") or "").casefold().strip() == fact_key:
            scored.append((row, 1.0))
    return max(scored, key=lambda pair: pair[1]) if scored else (None, 0.0)


def verbatim_match(
    text: str,
    vec: list[float] | None,
    candidates: list[dict[str, Any]],
    existing: list[dict[str, Any]],
    ceiling: float,
) -> dict[str, Any] | None:
    """The stored row *text* merely RESTATES, or None — the one fold that needs no LLM.

    Three legs, most deterministic signal first. (1) EXACT casefolded text identity against
    the indexed candidates and every committed-or-pending row: the embedder is not
    batch-reproducible (byte-identical text re-embeds anywhere across ~0.7-1.0
    cosine), so a verbatim repeat routinely lands under *ceiling* and would double-insert,
    while identity is a signal that nondeterminism cannot perturb. (2) the best indexed
    candidate at or above *ceiling*. (3) a same-batch pending row at or above *ceiling* —
    those are invisible to the indexed query, which reads committed state only.

    *existing* carries this batch's pending rows too (they are appended as they are staged),
    so leg 1 covers them, and leg 3 cosine-scans them for a non-identical restatement.
    """
    key = text.casefold().strip()
    exact = next(
        (
            row
            for row in (*candidates, *existing)
            if str(row.get("content") or "").casefold().strip() == key
        ),
        None,
    )
    if exact is not None:
        return exact
    if candidates and float(candidates[0].get("similarity") or 0.0) >= ceiling:
        return candidates[0]
    return find_duplicate(text, vec, [row for row in existing if row.get("id") is None], ceiling)[0]


@dataclass(frozen=True, slots=True)
class PlanHooks:
    """The collaborators of `plan_ingest` that a caller may substitute.

    `consolidation._plan_hooks` fills every field from its own module globals at call time,
    so a test that patches one of those names on `consolidation` still reaches the plan.
    A caller outside `consolidation` uses the defaults.
    """

    embed: Callable[..., Awaitable[list[list[float] | None]]] = embed_documents_off_loop
    get_embedder: Callable[[], Any] = get_embedder
    current_model: Callable[[], str | None] = current_embedder_model
    verbatim_match: Callable[
        [str, list[float] | None, list[dict[str, Any]], list[dict[str, Any]], float],
        dict[str, Any] | None,
    ] = verbatim_match
    adjudicate: Callable[..., Awaitable[list[Verdict]]] = adjudicate
    now_iso: Callable[[], str] = now_iso


DEFAULT_HOOKS: Final = PlanHooks()


@dataclass(slots=True)
class IngestPlan:
    """Everything the apply step needs, decided and with nothing written.

    *verbatim_folds* lists, in claim order, the rows that the cheap verbatim path folds new
    claims into. An entry is either a committed row (it has an ``id``, so apply reinforces it
    in the database) or a pending row of this plan (no ``id`` yet, so apply merges it in place).
    The same row can appear more than once.

    *verbatim_claims* holds the row of each of those claims, in the same order. *targets* holds
    each committed row that a claim can fold into, as it was read before the adjudicator call.

    *pending* holds the rows that the earlier plan will insert, keyed by the negative id under
    which this plan offers each of them. Apply replaces that id with the id of the insert.

    *new_rows* are the rows apply may insert, one for each claim that did not fold verbatim.
    No row of the plan has ``sourceIds``. Apply sets them.
    *staged* holds the claims among them that have candidates, as ``(new_row, by_ref)``.
    *by_ref* maps the batch-local reference that the prompt showed to the candidate row.
    *claim_pairs* and *verdicts* run in the same order as *staged*.

    *deferred_outcomes* holds the outcome labels already known at plan time. *changed* is the
    count that `ingest_facts` returns. Apply consumes a plan once, because it mutates the
    planned rows.
    """

    user_id: str
    project: str | None
    role: str
    event_ts: str
    source_session_id: str | None
    model: str | None
    verbatim_folds: list[dict[str, Any]]
    verbatim_claims: list[dict[str, Any]]
    targets: dict[int, dict[str, Any]]
    pending: dict[int, dict[str, Any]]
    new_rows: list[dict[str, Any]]
    staged: list[tuple[dict[str, Any], dict[int, dict[str, Any]]]]
    claim_pairs: list[ClaimPair]
    verdicts: list[Verdict]
    deferred_outcomes: list[str]
    changed: int


class PlanOutcome(NamedTuple):
    """What apply would do with a plan, read from the plan without a write."""

    rows: list[dict[str, Any]]
    folded: int
    would_supersede: int


def _decided(plan: IngestPlan) -> tuple[set[int], set[int]]:
    """The staged rows, by identity, that a DUPLICATE verdict folds away, and the ids of the
    stored rows that a REFINEMENT or CORRECTION retires.

    Walks the verdicts the way `ingest_apply.apply_ingest_plan` does.
    """
    folded_rows: set[int] = set()
    retired: set[int] = set()
    for (new_row, by_ref), verdict in zip(plan.staged, plan.verdicts):
        if (target := by_ref.get(verdict.ref) if verdict.ref is not None else None) is None:
            continue
        if verdict.decision == "DUPLICATE":
            folded_rows.add(id(new_row))
        elif (target_id := target.get("id")) is not None:
            retired.add(target_id)
    return folded_rows, retired


def plan_outcome(plan: IngestPlan) -> PlanOutcome:
    """The rows *plan* would insert, the claims it folds and the retirements it would write.
    The rows leave out the restatement that a fold into a fact of another session writes.
    """
    folded_rows, retired = _decided(plan)
    rows = [row for row in plan.new_rows if id(row) not in folded_rows]
    return PlanOutcome(rows, len(plan.verbatim_folds) + len(folded_rows), len(retired))


def _candidate(ref: int, row: dict[str, Any]) -> dict[str, Any]:
    """The pending *row* of an earlier plan, as a stored row is offered to a claim."""
    return {"id": ref, **{k: row[k] for k in ("content", "tier", "knowledgeType", "project")}}


async def plan_ingest(
    sm: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    facts: list[dict[str, Any]],
    event_ts: str,
    project: str | None,
    tier: str,
    role: str,
    importance: float,
    source_session_id: str | None = None,
    origin_class: str | None = None,
    row_extra: dict[str, Any] | None = None,
    after: IngestPlan | None = None,
    statement_timeout_ms: int | None = None,
    hooks: PlanHooks = DEFAULT_HOOKS,
) -> IngestPlan:
    """Decide what `ingest_facts` will do with *facts*, and write nothing.

    Per claim, candidates are RETRIEVED (never decided) by cosine: the indexed, cross-tier
    `nearest_semantic_facts` down to ``memoryDedupCandidateFloor``, capped at
    ``memoryDedupCandidatesPerFact``. A VERBATIM restatement (`verbatim_match`: exact text,
    or cosine at or above ``memory_semantic_duplicate_ceiling``) is planned as a fold, with no
    LLM. Every other claim WITH candidates goes to the batched LLM adjudicator in ONE call.
    A claim with no candidate is planned as a plain insert.

    Each claim text gets the storage scrub first, so the embedding, the duplicate match, the
    adjudicator prompt and the new row hold the scrubbed text. A claim that is only a redaction
    is dropped.

    All claim texts are embedded in ONE batched call. The degraded no-embedder path (no model
    yet, or this claim's embed failed) contributes no candidates, so it plans a plain insert.

    *after* is the plan that the caller applies before this one, on the same session. This plan
    then sees its outcome. A row that *after* inserts is a candidate as a stored row is, and a
    row that *after* retires is none.

    *statement_timeout_ms* is the statement timeout of the reads here. None keeps the default
    of the pool. The adjudicator reads its spend and its summarizer chain in its own sessions.

    *row_extra* adds columns to every NEW row. A fold never adds them to its match. The
    restatement that a fold can write is a new row and carries them.
    """
    # Per call, so a patched repository function reaches the plan.
    from ..repositories.restatement import stored_rows  # noqa: PLC0415
    from ..repositories.session_memory import (  # noqa: PLC0415
        get_semantic_facts,
        nearest_semantic_facts,
    )

    ceiling = effective_semantic_duplicate_ceiling()
    floor = effective_dedup_candidate_floor()
    per_claim = effective_dedup_candidates_per_fact()
    changed = 0
    texts = [
        (claim, text)
        for claim in facts
        if (text := scrub_derived_text(str(claim.get("text") or "")))
    ]
    retired = _decided(after)[1] if after else set()
    rows = plan_outcome(after).rows if after else []
    pending = {-number: row for number, row in enumerate(rows, start=1)}
    async with _reading(sm, statement_timeout_ms) as session:
        stored = await get_semantic_facts(
            sm,
            user_id=user_id,
            project=project,
            session=session,
            texts=[text for _claim, text in texts],
        )
    existing = [row for row in stored if row["id"] not in retired]
    existing += [_candidate(ref, row) for ref, row in pending.items()]
    vecs = await hooks.embed(
        hooks.get_embedder(),
        [text for _claim, text in texts],
        log_prefix=f"consolidation:{role}s",
    )
    model = hooks.current_model()
    verbatim_folds: list[dict[str, Any]] = []
    verbatim_claims: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    # Outcomes of rows the end-of-batch insert has yet to write: true only once that insert
    # commits, so apply records them last.
    deferred_outcomes: list[str] = []
    # Per adjudicated claim: its staged row, and its candidate rows keyed by the batch-local
    # reference the prompt showed them under (never a database id, see adjudicator.StoredClaim).
    staged: list[tuple[dict[str, Any], dict[int, dict[str, Any]]]] = []
    claim_pairs: list[ClaimPair] = []
    next_ref = 1
    async with _reading(sm, statement_timeout_ms) as session:
        for (claim, text), vec in zip(texts, vecs):
            knowledge_type = claim.get("type") or "fact"
            candidates: list[dict[str, Any]] = []
            if model is not None and vec is not None:
                candidates = await nearest_semantic_facts(
                    sm,
                    user_id=user_id,
                    query_vector=vec,
                    embedding_model=model,
                    project=project,
                    limit=per_claim + len(retired),
                    min_similarity=floor,
                    session=session,
                )
                candidates = [row for row in candidates if row["id"] not in retired]
                if after and after.model == model:
                    near = [
                        {**_candidate(ref, row), "similarity": score}
                        for ref, row in pending.items()
                        if row["embedding"] is not None
                        and (score := _cosine(vec, row["embedding"])) >= floor
                    ]
                    candidates = sorted(
                        [*candidates, *near], key=lambda row: row["similarity"], reverse=True
                    )
                candidates = candidates[:per_claim]
            new_row = {
                "sessionContentId": None,
                "userId": user_id,
                "sessionId": None,  # cross-session by construction
                "ts": event_ts,
                "role": role,
                "content": text,
                "embedding": vec,
                "importance": importance,
                "concepts": extract_concepts(text),
                "enrichedAt": hooks.now_iso(),
                "tier": tier,
                "knowledgeType": knowledge_type,
                "confidence": float(claim.get("confidence") or FACT_BASE_CONFIDENCE),
                "isLatest": True,
                "project": project,
                "originClass": origin_class,
                **(row_extra or {}),
            }
            if (
                match := hooks.verbatim_match(text, vec, candidates, existing, ceiling)
            ) is not None:
                verbatim_folds.append(match)
                verbatim_claims.append(new_row)
                changed += 1
                continue
            new_rows.append(new_row)
            existing.append(new_row)
            changed += 1
            if not candidates:
                deferred_outcomes.append("insert_only")
                continue
            by_ref = dict(enumerate(candidates, start=next_ref))
            next_ref += len(candidates)
            claim_pairs.append(
                ClaimPair(
                    text=text,
                    knowledge_type=knowledge_type,
                    stored=[
                        StoredClaim(
                            ref=ref,
                            content=str(row.get("content") or ""),
                            tier=str(row.get("tier") or ""),
                            knowledge_type=str(row.get("knowledgeType") or ""),
                            similarity=float(row.get("similarity") or 0.0),
                        )
                        for ref, row in by_ref.items()
                    ],
                )
            )
            staged.append((new_row, by_ref))

        matched = [*verbatim_folds, *(row for _, by_ref in staged for row in by_ref.values())]
        texts_read = {
            row_id: row["content"] for row in matched if (row_id := row.get("id")) and row_id > 0
        }
        targets = await stored_rows(session, user_id, texts_read, with_hidden=True)
        # SQLite can give the id of a candidate to a new row between its read and this one.
        targets = {i: row for i, row in targets.items() if row["content"] == texts_read[i]}
    verdicts = await hooks.adjudicate(sm, user_id=user_id, pairs=claim_pairs)
    return IngestPlan(
        user_id=user_id,
        project=project,
        role=role,
        event_ts=event_ts,
        source_session_id=source_session_id,
        model=model,
        verbatim_folds=verbatim_folds,
        verbatim_claims=verbatim_claims,
        targets=targets,
        pending=pending,
        new_rows=new_rows,
        staged=staged,
        claim_pairs=claim_pairs,
        verdicts=verdicts,
        deferred_outcomes=deferred_outcomes,
        changed=changed,
    )


async def plan_tiers(
    sm: async_sessionmaker[AsyncSession],
    *,
    facts: list[dict[str, Any]],
    procedures: list[str],
    chain: bool = True,
    progress: Callable[[str], Awaitable[None]] | None = None,
    **common: Any,
) -> list[IngestPlan]:
    """Plan the fact tier, then the procedural tier, and write nothing. An empty tier has no plan.

    With *chain*, the second plan sees what the first one will do. Apply both in this order on one
    session. Without it, each tier is planned against the stored rows only. *progress* is told
    about each plan. *common* holds the other arguments of `plan_ingest`.
    """
    plans: list[IngestPlan] = []
    tiers = (
        {"facts": facts, "tier": "semantic", "role": "fact", "importance": FACT_BASE_IMPORTANCE},
        procedure_ingest_kwargs(procedures),
    )
    for tier in tiers:
        if not tier["facts"]:
            continue
        after = plans[-1] if chain and plans else None
        plans.append(plan := await plan_ingest(sm, **tier, **common, after=after))
        if progress is not None:
            await progress(f"{plan.role}s_plan")
    return plans
