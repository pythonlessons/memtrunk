"""The admin operations, the observability snapshot and the console settings view."""

from __future__ import annotations

from ..admin.envelope import (
    AdminBinary,
    AdminResult,
    AdminStream,
    AuditEvent,
    MemoryActor,
    MemoryAdminError,
)
from ..admin.observability import EmbedderHealthSummary, MemoryObservability, WorkerLabels
from ..admin.observability import observe as memory_observability
from ..admin.observability import worker_labels as memory_worker_labels
from ..admin.registry import ADMIN_OPERATIONS
from ..admin.registry import admin_binary as memory_admin_binary
from ..admin.registry import admin_call as memory_admin_call
from ..admin.registry import admin_stream as memory_admin_stream
from ..admin.settings_view import embedder_health_view, memory_settings_view
from ..admin.summarizer import (
    SUMMARIZER_TASKS as MEMORY_SUMMARIZER_TASKS,
)
from ..admin.summarizer import (
    pending_endpoint_rows as memory_pending_endpoint_rows,
)
from ..admin.summarizer import (
    store_endpoint as memory_store_endpoint,
)

__all__: list[str] = [
    "ADMIN_OPERATIONS",
    "AdminBinary",
    "AdminResult",
    "AdminStream",
    "AuditEvent",
    "EmbedderHealthSummary",
    "MEMORY_SUMMARIZER_TASKS",
    "MemoryActor",
    "MemoryAdminError",
    "MemoryObservability",
    "WorkerLabels",
    "embedder_health_view",
    "memory_admin_binary",
    "memory_admin_call",
    "memory_admin_stream",
    "memory_observability",
    "memory_pending_endpoint_rows",
    "memory_settings_view",
    "memory_store_endpoint",
    "memory_worker_labels",
]
