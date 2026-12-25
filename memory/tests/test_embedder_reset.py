"""``reset_model_singletons`` also clears the state that the parts of the embedder client hold: the
once-only warning of a too-long endpoint list and the cached health of each URL."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from memtrunk_memory.clients import embedder_endpoints, embedder_router
from memtrunk_memory.clients.embedder_client import reset_model_singletons

URL = "http://embedder.test:8080"


def test_a_reset_lets_a_too_long_endpoint_list_warn_again(monkeypatch: pytest.MonkeyPatch) -> None:
    count = embedder_endpoints.MAX_EMBEDDER_ENDPOINTS + 1
    entries = [{"url": f"http://embedder{i}.test"} for i in range(count)]
    monkeypatch.setattr(embedder_endpoints, "list_setting", lambda key: entries)
    warn = MagicMock()
    monkeypatch.setattr(embedder_endpoints.logger, "warn", warn)
    embedder_endpoints.effective_embedder_endpoints()
    embedder_endpoints.effective_embedder_endpoints()
    assert warn.call_count == 1
    reset_model_singletons()
    embedder_endpoints.effective_embedder_endpoints()
    assert warn.call_count == 2


def test_a_reset_reads_the_health_of_a_url_again(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = AsyncMock(return_value={URL: "unhealthy"})
    monkeypatch.setattr(embedder_router, "_fetch_health_snapshot_async", snapshot)
    assert not embedder_router._endpoint_believed_healthy(URL)
    snapshot.return_value = {URL: "ok"}
    assert not embedder_router._endpoint_believed_healthy(URL), "the cached answer still holds"
    reset_model_singletons()
    assert embedder_router._endpoint_believed_healthy(URL)
