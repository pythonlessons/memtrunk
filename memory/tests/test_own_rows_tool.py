"""``memory_recall`` with ``own_rows_only`` and its other arguments, also with the local selection
step. Each call equals the same call outside a pool."""

from __future__ import annotations

from typing import Any

import pytest

from memtrunk_memory.injection import local_selection, recall_injection
from memtrunk_memory.shared import selection_artifact
from memtrunk_memory.shared.platform.clock import iso_after_seconds
from tests import own_rows_scenarios
from tests.project_pool_support import ANN, BOB, remove, setup, tool_recall
from tests.selection_stub import needs_numpy
from tests.settings_support import reset_settings_caches
from tests.test_local_selection import _install, _knob, _vector
from tests.test_recall_loop_scope import PROJECT, providers  # noqa: F401


@pytest.fixture
def local_gate(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """The local selection step with a stand-in model that keeps every row."""

    async def vectors(_sessionmaker: Any, *, user_id: str, ids: list[int]) -> dict[int, Any]:
        return {row_id: _vector(100 + row_id) for row_id in ids}

    _install(tmp_path, monkeypatch, threshold=0.0001)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "fake")
    reset_settings_caches()
    monkeypatch.setattr(
        local_selection, "current_embedder_model", lambda: selection_artifact.ENCODER_NAME
    )
    monkeypatch.setattr(local_selection, "fetch_owner_vectors", vectors)
    _knob(monkeypatch, "on")


def _without_time(result: dict[str, Any]) -> dict[str, Any]:
    if "selection" not in result:
        return result
    return result | {"selection": result["selection"] | {"scoreMs": 0}}


async def _equals_outside_a_pool(monkeypatch: pytest.MonkeyPatch, arguments: Any) -> dict[str, Any]:
    await own_rows_scenarios.seed_pool()
    now = iso_after_seconds(0)
    monkeypatch.setattr(recall_injection, "now_iso", lambda: now)
    pooled = await tool_recall(**arguments)
    assert any(item["shared"] for item in pooled["items"])

    own = await tool_recall(own_rows_only=True, **arguments)
    for user_id in (ANN, BOB):
        await remove(user_id)
    outside = await tool_recall(**arguments)

    assert outside["items"]
    assert _without_time(own) == _without_time(outside) | {"ownRowsOnly": True}
    return own


_ARGUMENTS = {
    "tiers": {"tiers": ["episodic"]},
    "k": {"k": 2},
    "max_chars": {"max_chars": 900},
}


@pytest.mark.parametrize("name", _ARGUMENTS)
async def test_the_tool_with_another_argument_equals_one_outside_a_pool(
    db_session, monkeypatch, name
):
    await setup(db_session)

    await _equals_outside_a_pool(monkeypatch, _ARGUMENTS[name])


@needs_numpy
@pytest.mark.parametrize("name", [None, *_ARGUMENTS])
async def test_the_tool_with_local_selection_equals_one_outside_a_pool(
    db_session, monkeypatch, local_gate, name
):
    await setup(db_session)

    own = await _equals_outside_a_pool(monkeypatch, _ARGUMENTS.get(name, {}))

    # The step chooses the rows, but it does not run with tiers.
    assert own["selection"]["applied"] is (name != "tiers")
