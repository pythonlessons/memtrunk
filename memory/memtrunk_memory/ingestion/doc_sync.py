"""Apply harvested document events to the knowledge tier: replace-on-change, delete on invalidate.

The gateway extracts documents from proxied requests, redacts and hashes them, and hands the rows
here; everything below that line (chunking, concept tags, the knowledge rows themselves) is
memory's. A row is idempotent on ``(user_id, project, doc_path, doc_hash)``: an unchanged hash is
a no-op. Embedding is deferred, so rows land without a vector and the re-embed sweep picks them up.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..shared.platform.engine import get_memory_sessionmaker
from ..repositories.session_memory import (
    delete_knowledge_path,
    get_knowledge_doc_hashes,
    insert_concepts,
    insert_memories,
)
from ..shared.capture import DocSyncResult, DocSyncRow
from ..shared.chunking import chunk_markdown, effective_knowledge_chunk_chars
from ..shared.platform.clock import now_iso
from ..shared.platform.logs import logger
from .concepts import extract_concepts


async def _apply(row: DocSyncRow, stored: dict[str, str]) -> bool:
    """Apply one row in its own transaction; False when the stored hash already matches."""
    async with get_memory_sessionmaker()() as session:
        if row.kind != "invalidate" and stored.get(row.doc_path) == row.doc_hash:
            return False
        await delete_knowledge_path(
            session, doc_path=row.doc_path, user_id=row.user_id, project=row.project
        )
        if row.kind == "invalidate":
            await session.commit()
            return True
        contents = [
            f"[{row.doc_path} § {heading}] {chunk}" if heading else f"[{row.doc_path}] {chunk}"
            for heading, chunk in chunk_markdown(
                row.content or "", max_chars=effective_knowledge_chunk_chars()
            )
        ]
        tags = [extract_concepts(content) for content in contents]
        rows = [
            {
                "sessionContentId": None,
                "userId": row.user_id,
                "project": row.project,
                "sessionId": f"doc:{row.doc_path}",
                "ts": row.ts,
                "role": "doc",
                "content": content,
                "embedding": None,
                "importance": None,
                "concepts": concepts,
                "enrichedAt": now_iso(),
                "tier": "knowledge",
                "docPath": row.doc_path,
                "docHash": row.doc_hash,
                "sourceSession": row.source_session,
            }
            for content, concepts in zip(contents, tags, strict=True)
        ]
        if rows:
            ids = await insert_memories(session, rows, current_model=None)
            if concept_rows := [
                {"memoryId": memory_id, "userId": row.user_id, "concept": concept}
                for memory_id, concepts in zip(ids, tags, strict=True)
                for concept in concepts
            ]:
                await insert_concepts(session, concept_rows)
        await session.commit()
        return True


async def sync_doc_rows(rows: Sequence[DocSyncRow]) -> DocSyncResult | None:
    """Apply every row; a row that raises is counted as failed and never blocks the rest.

    None when the stored-hash lookup fails or EVERY row failed (indistinguishable from an outage,
    so the caller retries the whole batch); otherwise the per-row counts, where ``failed`` rows
    are poison to drop.
    """
    sm = get_memory_sessionmaker()
    try:
        paths_by_scope: dict[tuple[str, str | None], list[str]] = {}
        for row in rows:
            scope_paths = paths_by_scope.setdefault((row.user_id, row.project), [])
            if row.kind == "content":
                scope_paths.append(row.doc_path)
        stored = {
            (user_id, project): await get_knowledge_doc_hashes(
                sm, user_id=user_id, project=project, doc_paths=paths
            )
            for (user_id, project), paths in paths_by_scope.items()
        }
    except Exception as exc:  # noqa: BLE001 - fail-open: the caller retries
        logger.warn(f"[DocSync] stored-hash lookup failed: {type(exc).__name__}", exc_info=True)
        return None
    applied = unchanged = failed = 0
    for row in rows:
        try:
            if await _apply(row, stored[(row.user_id, row.project)]):
                applied += 1
            else:
                unchanged += 1
        except Exception as exc:  # noqa: BLE001 - one poison document must not block the batch
            failed += 1
            logger.warn(f"[DocSync] dropping poison doc row: {type(exc).__name__}", exc_info=True)
    return None if rows and failed == len(rows) else DocSyncResult(applied, unchanged, failed)
