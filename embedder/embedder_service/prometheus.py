"""Prometheus 0.0.4 metrics registry for the embedder service."""

from __future__ import annotations

import threading

_DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
_PROM_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _prom_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class _MetricsRegistry:
    """Thread-safe Prometheus 0.0.4 exposition collector scoped per app instance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, str], int] = {}
        self._duration_buckets: dict[tuple[str, str], list[int]] = {}
        self._duration_counts: dict[tuple[str, str], int] = {}
        self._duration_sums: dict[tuple[str, str], float] = {}
        self._queue_full: dict[str, int] = {}

    def observe_http(self, method: str, route: str, status: int, duration_sec: float) -> None:
        req_key = (method, route, str(status))
        hist_key = (method, route)
        with self._lock:
            self._requests[req_key] = self._requests.get(req_key, 0) + 1
            buckets = self._duration_buckets.setdefault(hist_key, [0] * len(_DURATION_BUCKETS))
            for idx, bound in enumerate(_DURATION_BUCKETS):
                if duration_sec <= bound:
                    buckets[idx] += 1
            self._duration_counts[hist_key] = self._duration_counts.get(hist_key, 0) + 1
            self._duration_sums[hist_key] = self._duration_sums.get(hist_key, 0.0) + duration_sec

    def inc_queue_full(self, op: str) -> None:
        with self._lock:
            self._queue_full[op] = self._queue_full.get(op, 0) + 1

    def render(self, *, embedder_ready: bool, reranker_ready: bool) -> str:
        with self._lock:
            requests = dict(self._requests)
            buckets = {k: list(v) for k, v in self._duration_buckets.items()}
            counts = dict(self._duration_counts)
            sums = dict(self._duration_sums)
            queue_full = dict(self._queue_full)

        lines = [
            "# HELP memtrunk_embedder_http_requests_total Total HTTP requests handled by the embedder service.",
            "# TYPE memtrunk_embedder_http_requests_total counter",
        ]
        for (method, route, status), count in sorted(requests.items()):
            lines.append(
                f'memtrunk_embedder_http_requests_total{{method="{_prom_escape(method)}",'
                f'route="{_prom_escape(route)}",status="{_prom_escape(status)}"}} {count}'
            )

        lines.extend([
            "# HELP memtrunk_embedder_http_request_duration_seconds HTTP request latency in seconds.",
            "# TYPE memtrunk_embedder_http_request_duration_seconds histogram",
        ])
        for (method, route), counts_by_bound in sorted(buckets.items()):
            m_esc, r_esc = _prom_escape(method), _prom_escape(route)
            total = counts[(method, route)]
            for bound, bucket_count in zip(_DURATION_BUCKETS, counts_by_bound, strict=True):
                lines.append(
                    f'memtrunk_embedder_http_request_duration_seconds_bucket{{method="{m_esc}",'
                    f'route="{r_esc}",le="{bound}"}} {bucket_count}'
                )
            lines.append(
                f'memtrunk_embedder_http_request_duration_seconds_bucket{{method="{m_esc}",'
                f'route="{r_esc}",le="+Inf"}} {total}'
            )
            lines.append(
                f'memtrunk_embedder_http_request_duration_seconds_count{{method="{m_esc}",'
                f'route="{r_esc}"}} {total}'
            )
            lines.append(
                f'memtrunk_embedder_http_request_duration_seconds_sum{{method="{m_esc}",'
                f'route="{r_esc}"}} {sums[(method, route)]:.6f}'
            )

        lines.extend([
            "# HELP memtrunk_embedder_queue_full_total Requests rejected because the worker queue was full.",
            "# TYPE memtrunk_embedder_queue_full_total counter",
        ])
        for op in sorted({"embed", "rerank", *queue_full}):
            lines.append(
                f'memtrunk_embedder_queue_full_total{{op="{_prom_escape(op)}"}} {queue_full.get(op, 0)}'
            )

        lines.extend([
            "# HELP memtrunk_embedder_model_ready Whether each model role is currently ready (1=ready, 0=unavailable).",
            "# TYPE memtrunk_embedder_model_ready gauge",
            f'memtrunk_embedder_model_ready{{role="embedder"}} {1 if embedder_ready else 0}',
            f'memtrunk_embedder_model_ready{{role="reranker"}} {1 if reranker_ready else 0}',
        ])
        return "\n".join(lines) + "\n"
