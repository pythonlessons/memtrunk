"""Host-facing runtime glue: memory's own database engines and cache-invalidation listener, metrics
exposition and mirror, worker heartbeats, HTTP clients, and the request-scoped ambient state
(correlation id, no-persist) the host binds around a request."""

from __future__ import annotations

from ..shared.platform.engine import (
    MemoryPoolConfig,
    dispose_memory_engine,
    get_memory_engine,
    get_memory_sessionmaker,
    init_memory_engine,
    memory_database_url,
    memory_direct_database_url,
    memory_pool_config,
    reset_memory_engine_for_testing,
    use_memory_engine,
)
from ..shared.platform.engine import get_direct_engine as get_memory_direct_engine
from ..shared.platform.http import aclose_http_clients as aclose_memory_http_clients
from ..shared.platform.invalidation import start_listener as start_memory_invalidation_listener
from ..shared.platform.invalidation import stop_listener as stop_memory_invalidation_listener
from ..shared.platform.metrics import apply_jobs_metric_totals as apply_memory_jobs_metric_totals
from ..shared.platform.metrics import drain_jobs_metric_pending as drain_memory_jobs_metric_pending
from ..shared.platform.metrics import mirrored_series_kinds as memory_mirrored_series_kinds
from ..shared.platform.metrics import render as render_memory_metrics
from ..shared.platform.periodic import snapshot_heartbeats as snapshot_memory_heartbeats
from ..shared.request_context import bind_no_persist as bind_memory_no_persist
from ..shared.request_context import bind_request_id as bind_memory_request_id
from ..shared.request_context import reset_no_persist as reset_memory_no_persist
from ..shared.request_context import reset_request_id as reset_memory_request_id


__all__: list[str] = [
    "MemoryPoolConfig",
    "aclose_memory_http_clients",
    "apply_memory_jobs_metric_totals",
    "bind_memory_no_persist",
    "bind_memory_request_id",
    "dispose_memory_engine",
    "drain_memory_jobs_metric_pending",
    "get_memory_direct_engine",
    "get_memory_engine",
    "get_memory_sessionmaker",
    "init_memory_engine",
    "memory_database_url",
    "memory_direct_database_url",
    "memory_mirrored_series_kinds",
    "memory_pool_config",
    "render_memory_metrics",
    "reset_memory_engine_for_testing",
    "reset_memory_no_persist",
    "reset_memory_request_id",
    "snapshot_memory_heartbeats",
    "start_memory_invalidation_listener",
    "stop_memory_invalidation_listener",
    "use_memory_engine",
]
