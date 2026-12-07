"""Recall health, label stats and memory browse."""

from __future__ import annotations

from ..repositories.label_stat import label_aggregate, label_aggregate_v2
from ..repositories.recall_stat import health_aggregate as recall_health_aggregate
from ..repositories.stats import (
    awaiting_consolidation_by_project as stats_awaiting_consolidation_by_project,
    awaiting_embedding_by_project as stats_awaiting_embedding_by_project,
    browse_entities as stats_browse_entities,
    browse_memories as stats_browse_memories,
    count_knowledge_docs as stats_count_knowledge_docs,
    embed_backlog as stats_embed_backlog,
    entity_subgraph as stats_entity_subgraph,
    graph_counts as stats_graph_counts,
    knowledge_type_counts as stats_knowledge_type_counts,
    project_counts as stats_project_counts,
    tier_counts as stats_tier_counts,
)


__all__: list[str] = [
    "label_aggregate",
    "label_aggregate_v2",
    "recall_health_aggregate",
    "stats_awaiting_consolidation_by_project",
    "stats_awaiting_embedding_by_project",
    "stats_browse_entities",
    "stats_browse_memories",
    "stats_count_knowledge_docs",
    "stats_embed_backlog",
    "stats_entity_subgraph",
    "stats_graph_counts",
    "stats_knowledge_type_counts",
    "stats_project_counts",
    "stats_tier_counts",
]
