"""The local selection provider: the setting, the default rule, the provider and the seam.

The artifact is the stand-in that ``tests/selection_stub.py`` builds. A test registers its hash in
the pin registry with ``monkeypatch``. The module points the package data directory at an empty
folder and names the local embedder, so the real bundled file never loads here and the default
rule does not depend on the ``local`` extra. ``tests/test_selection_bundled.py`` covers the real
file.
"""

from __future__ import annotations

import hashlib
import random
import threading
import time
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from memtrunk_memory import hooks_cli
from memtrunk_memory.injection import local_selection as ls
from memtrunk_memory.injection import recall_injection as ri
from memtrunk_memory.shared import extensions
from memtrunk_memory.shared import selection_artifact as art
from memtrunk_memory.shared.selection import NoSelection, RecallContext, Selection
from memtrunk_memory.shared.selection_scoring import MAX_CANDIDATES, SelectionError
from memtrunk_memory.shared.settings import MemorySettings
from tests.selection_stub import (
    build_stub,
    canonical_bytes,
    install_model_cache,
    needs_numpy,
    stub_pin,
)
from tests.settings_support import reset_settings_caches
from tests.test_extension_selection_seam import _RecordingProvider, _Run

_QUERY_TEXT = "how does the tunnel script restart the proxy"


def _vector(seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.randint(-64, 64) / 64 for _ in range(384)]


_QUERY = _vector(1)
_STORED = {1: _vector(2), 2: _vector(3), 3: _vector(4)}


@pytest.fixture(autouse=True)
def stand_in_places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(art, "bundled_directory", lambda: tmp_path / "no-package-data")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    reset_settings_caches()


def _install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, threshold: float | None = None
) -> Path:
    """Write the stand-in below the cache, register its pin and point the settings at the cache."""
    stub = build_stub() if threshold is None else build_stub(threshold=threshold)
    digest, size = stub_pin(stub)
    directory = tmp_path / "selection"
    directory.mkdir(exist_ok=True)
    (directory / f"{digest}.json").write_bytes(canonical_bytes(stub))
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {digest: size})
    monkeypatch.setattr(art, "bundled_directory", lambda: tmp_path / "no-package-data")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(install_model_cache(tmp_path)))
    reset_settings_caches()
    return directory / f"{digest}.json"


def _knob(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("MEMORY_LOCAL_SELECTION", raising=False)
    else:
        monkeypatch.setenv("MEMORY_LOCAL_SELECTION", value)
    reset_settings_caches()


def _context(rows: int = 3, *, pool: list[int] | None = None) -> RecallContext:
    return RecallContext(
        rows=[
            {
                "id": i,
                "content": f"row {i} about the tunnel script",
                "tier": "episodic",
                "role": "user",
                "ts": "2026-07-10T09:00:00.000Z",
            }
            for i in range(1, rows + 1)
        ],
        pool_ids=pool or list(range(1, rows + 1)),
        features_by_id={1: {"denseScore": 0.8, "lexicalScore": 2.5, "lexicalRank": 1}},
        user_id="owner",
        session_id="s",
        query_text=_QUERY_TEXT,
        raw_query=_QUERY_TEXT,
        question_type=None,
        request_now="2026-10-01T00:00:00.000Z",
        effective_project=None,
        scoped_project=None,
    )


@pytest.fixture
def armed(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The embedder name and the stored vectors that the provider reads, with a call log."""
    calls: list[dict[str, Any]] = []

    async def fetch(_sessionmaker: Any, *, user_id: str, ids: list[int]) -> dict[int, list[float]]:
        calls.append({"user_id": user_id, "ids": ids})
        return {i: _STORED.get(i, _vector(10 + i)) for i in ids}

    monkeypatch.setattr(ls, "current_embedder_model", lambda: art.ENCODER_NAME)
    monkeypatch.setattr(ls, "fetch_owner_vectors", fetch)
    monkeypatch.setattr(ls, "get_memory_sessionmaker", lambda: None)
    return calls


async def _scores(provider: Any, ctx: RecallContext) -> dict[Any, float]:
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    selection = await provider.select(ctx, plan)
    assert selection is not None
    return selection.scores


def test_setting_defaults_to_off_and_is_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMORY_LOCAL_SELECTION", raising=False)
    settings = MemorySettings(_env_file=None)
    assert settings.memory_local_selection == "off"
    assert "memory_local_selection" not in settings.model_fields_set


@pytest.mark.parametrize("value", ["on", "off"])
def test_setting_takes_on_and_off(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", value)
    settings = MemorySettings(_env_file=None)
    assert settings.memory_local_selection == value
    assert "memory_local_selection" in settings.model_fields_set


def test_blank_setting_counts_as_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", "")
    settings = MemorySettings(_env_file=None)
    assert settings.memory_local_selection == "off"
    assert "memory_local_selection" not in settings.model_fields_set


def test_unknown_setting_value_is_an_error_that_names_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_SELECTION", "yes")
    with pytest.raises(ValidationError, match="MEMORY_LOCAL_SELECTION must be one of on, off"):
        MemorySettings(_env_file=None)


def test_default_rule_is_off_for_a_file_that_is_not_in_the_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = build_stub()
    directory = tmp_path / "selection"
    directory.mkdir()
    (directory / f"{stub_pin(stub)[0]}.json").write_bytes(canonical_bytes(stub))
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(install_model_cache(tmp_path)))
    _knob(monkeypatch, None)
    assert stub_pin(stub)[0] not in art.SELECTION_ARTIFACTS
    assert hooks_cli.local_selection_mode() == "off"
    _knob(monkeypatch, "on")
    assert hooks_cli.local_selection_mode() == "on"
    assert isinstance(ls.local_selection_provider(), NoSelection)


@needs_numpy
def test_default_rule_follows_the_installed_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, None)
    assert hooks_cli.local_selection_mode() == "on"
    _knob(monkeypatch, "off")
    assert hooks_cli.local_selection_mode() == "off"
    assert isinstance(ls.local_selection_provider(), NoSelection)


@needs_numpy
def test_default_rule_needs_numpy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, None)
    monkeypatch.setattr(art.importlib.util, "find_spec", lambda name: None)
    assert hooks_cli.local_selection_mode() == "off"


@needs_numpy
@pytest.mark.parametrize("provider", ["none", "remote", "fake"])
def test_default_rule_needs_the_local_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    _install(tmp_path, monkeypatch)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", provider)
    _knob(monkeypatch, None)
    assert hooks_cli.local_selection_mode() == "off"


@needs_numpy
def test_factory_returns_the_provider_once_per_file_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    provider = ls.local_selection_provider()
    assert isinstance(provider, ls.LocalSelectionProvider)
    assert ls.local_selection_provider() is provider


def test_factory_is_off_when_the_artifact_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(install_model_cache(tmp_path)))
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {"0" * 64: 10})
    _knob(monkeypatch, "on")
    assert isinstance(ls.local_selection_provider(), NoSelection)
    assert caplog.text == ""


def test_factory_is_off_and_says_so_once_when_the_artifact_does_not_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    data = b'{"format":1}'
    digest = hashlib.sha256(data).hexdigest()
    (tmp_path / "selection").mkdir()
    (tmp_path / "selection" / f"{digest}.json").write_bytes(data)
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {digest: len(data)})
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(install_model_cache(tmp_path)))
    _knob(monkeypatch, "on")
    with caplog.at_level("WARNING", logger="memtrunk_memory"):
        for _ in range(3):
            assert isinstance(ls.local_selection_provider(), NoSelection)
    assert caplog.text.count("the artifact did not load (schema)") == 1


@needs_numpy
async def test_plan_names_the_recall_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    plan = await ls.local_selection_provider().plan("owner", "s")
    assert plan is not None
    overrides = plan.recall_overrides()
    assert overrides == {
        "pool_k": 150,
        "candidates_override": 150,
        "rerank": False,
        "query_vector_out": [],
    }
    assert overrides["query_vector_out"] is plan.query_vector


@needs_numpy
@pytest.mark.parametrize(
    "refusal",
    [
        ("effective_injection_max_chars", lambda: 4000),
        ("recall_exclude_subagent_working_days", lambda: 1),
        ("recall_exclude_digested_raw_days", lambda: 7),
    ],
)
async def test_plan_refuses_budgets_the_artifact_does_not_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: tuple[str, Any]
) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    provider = ls.local_selection_provider()
    assert await provider.plan("owner", "s") is not None
    monkeypatch.setattr(ls, *refusal)
    assert await provider.plan("owner", "s") is None


@needs_numpy
@pytest.mark.parametrize("budget", [8000, 9000, 24000])
async def test_plan_covers_every_budget_from_the_supported_floor_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    monkeypatch.setattr(ls, "effective_injection_max_chars", lambda: budget)
    assert await ls.local_selection_provider().plan("owner", "s") is not None


@pytest.fixture
def provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]) -> Any:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    return ls.local_selection_provider()


@needs_numpy
async def test_select_skips_without_a_query_vector_or_with_a_bad_row_count(
    provider: Any, armed: list[dict[str, Any]]
) -> None:
    plan = await provider.plan("owner", "s")
    assert await provider.select(_context(), plan) is None
    plan.query_vector[:] = _QUERY
    assert await provider.select(_context(0), plan) is None
    assert await provider.select(_context(MAX_CANDIDATES + 1), plan) is None
    assert await provider.select(_context(), None) is None
    assert armed == []
    assert await provider.select(_context(MAX_CANDIDATES), plan) is not None


@needs_numpy
async def test_select_skips_when_the_embedder_turns_out_to_be_another_model(
    provider: Any,
    armed: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(ls, "current_embedder_model", lambda: None)
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    monkeypatch.setattr(ls, "current_embedder_model", lambda: "another/encoder")
    with caplog.at_level("WARNING", logger="memtrunk_memory"):
        for _ in range(2):
            assert await provider.select(_context(), plan) is None
    assert armed == []
    assert caplog.text.count("not the one the artifact was made for") == 1


@needs_numpy
async def test_select_skips_when_the_stored_vectors_are_unavailable(
    provider: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(ls, "fetch_owner_vectors", none)
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    assert await provider.select(_context(), plan) is None


@needs_numpy
async def test_select_reads_the_vectors_of_the_owner_for_the_row_ids(
    provider: Any, armed: list[dict[str, Any]]
) -> None:
    await _scores(provider, _context())
    assert armed == [{"user_id": "owner", "ids": [1, 2, 3]}]


@needs_numpy
async def test_select_keeps_rows_at_or_above_the_threshold_best_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    everything = await _scores(ls.local_selection_provider(), _context(6))
    ordered = sorted(everything.values())
    threshold = (ordered[2] + ordered[3]) / 2
    assert len(set(ordered)) == 6
    ls.reset_for_testing()
    _install(tmp_path, monkeypatch, threshold=threshold)
    provider = ls.local_selection_provider()
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    selection = await provider.select(_context(6), plan)
    assert selection is not None
    assert selection.scores == pytest.approx(everything)
    kept = [row["id"] for row in selection.rows]
    assert kept == sorted(
        (i for i, p in everything.items() if p >= threshold), key=lambda i: -everything[i]
    )
    assert 0 < len(kept) < 6


@needs_numpy
async def test_select_keeps_a_row_whose_score_equals_the_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    everything = await _scores(ls.local_selection_provider(), _context(3))
    lowest = min(everything.values())
    ls.reset_for_testing()
    _install(tmp_path, monkeypatch, threshold=lowest)
    provider = ls.local_selection_provider()
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    selection = await provider.select(_context(3), plan)
    assert selection is not None and len(selection.rows) == 3


@needs_numpy
async def test_select_may_keep_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, armed: list[dict[str, Any]]
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.9999)
    _knob(monkeypatch, "on")
    provider = ls.local_selection_provider()
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    selection = await provider.select(_context(), plan)
    assert selection is not None and selection.rows == [] and len(selection.scores) == 3
    rendered = SimpleNamespace(text=None, rendered_ids=[], rendered_chars=[])
    assert provider.finalize(_context(), selection, rendered).gate_empty is True


@needs_numpy
def test_finalize_marks_an_empty_choice_only_after_scoring_ran(provider: Any) -> None:
    rendered = SimpleNamespace(text="x", rendered_ids=[2, 1], rendered_chars=[1, 1])
    passthrough = provider.finalize(_context(), Selection(rows=[]), rendered)
    assert (passthrough.gate_empty, passthrough.access_ids) == (False, None)
    scored = provider.finalize(_context(), Selection(rows=[{"id": 1}], scores={1: 0.9}), rendered)
    assert (scored.gate_empty, scored.access_ids) == (False, [2, 1])


@needs_numpy
def test_snapshot_and_control_scoring_are_empty(provider: Any) -> None:
    assert provider.snapshot(_context()) is None


@needs_numpy
async def test_an_expired_deadline_raises(provider: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ls, "_scoring_deadline", lambda started: monotonic() - 1.0)
    plan = await provider.plan("owner", "s")
    plan.query_vector[:] = _QUERY
    with pytest.raises(SelectionError, match="deadline"):
        await provider.select(_context(), plan)


@pytest.mark.parametrize(
    ("budget_ms", "elapsed", "left"),
    [(0, 5.0, 0.75), (6000, 0.0, 0.75), (6000, 5.5, 0.25), (6000, 5.9, -0.15)],
)
def test_scoring_deadline_is_the_cap_or_the_budget_that_is_left(
    monkeypatch: pytest.MonkeyPatch, budget_ms: int, elapsed: float, left: float
) -> None:
    monkeypatch.setattr(ls, "effective_recall_deadline_ms", lambda: budget_ms)
    monkeypatch.setattr(ls, "monotonic", lambda: 100.0)
    assert ls._scoring_deadline(100.0 - elapsed) - 100.0 == pytest.approx(left)


async def _recall_in_core(
    run: _Run, monkeypatch: pytest.MonkeyPatch, *, vector: list[float] | None
) -> Any:
    """Drive core with a recall double that fills the query vector like the real recall."""
    inner = ri.recall

    async def recall(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        if vector is not None and "query_vector_out" in kwargs:
            kwargs["query_vector_out"][:] = vector
        return await inner(*args, **kwargs)

    monkeypatch.setattr(ri, "recall", recall)
    return await run.recall()


@needs_numpy
async def test_core_delivers_the_rows_that_recall_chose_while_the_knob_is_off(
    db_engine_concurrent,
    monkeypatch: pytest.MonkeyPatch,
    armed: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "off")
    run = _Run(monkeypatch)
    await run.prepare()
    assert await _recall_in_core(run, monkeypatch, vector=_QUERY) is not None
    assert (await run.last_event())["renderedIds"] == [1, 2, 3]
    assert "pool_k" not in run.recall_kwargs[0] and armed == []


async def test_core_ignores_an_unregistered_file_even_with_the_knob_on(
    db_engine_concurrent,
    monkeypatch: pytest.MonkeyPatch,
    armed: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    stub = build_stub()
    (tmp_path / "selection").mkdir()
    (tmp_path / "selection" / f"{stub_pin(stub)[0]}.json").write_bytes(canonical_bytes(stub))
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(install_model_cache(tmp_path)))
    _knob(monkeypatch, "on")
    run = _Run(monkeypatch)
    await run.prepare()
    await _recall_in_core(run, monkeypatch, vector=_QUERY)
    assert (await run.last_event())["renderedIds"] == [1, 2, 3]
    assert "pool_k" not in run.recall_kwargs[0] and armed == []


@needs_numpy
async def test_core_applies_the_provider_when_it_is_on_and_installed(
    db_engine_concurrent,
    monkeypatch: pytest.MonkeyPatch,
    armed: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    run = _Run(monkeypatch)
    await run.prepare()
    assert await _recall_in_core(run, monkeypatch, vector=_QUERY) is not None
    kwargs = run.recall_kwargs[0]
    assert (kwargs["pool_k"], kwargs["candidates_override"], kwargs["rerank"]) == (150, 150, False)
    assert kwargs["query_vector_out"] == _QUERY
    event = await run.last_event()
    assert sorted(event["renderedIds"]) == [1, 2, 3]
    assert event["selectorExperiment"] is None
    assert armed and armed[0]["ids"] == [1, 2, 3]
    assert run.access == [event["renderedIds"]]


@needs_numpy
async def test_core_delivers_the_control_rows_when_scoring_raises(
    db_engine_concurrent,
    monkeypatch: pytest.MonkeyPatch,
    armed: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")

    def fail(*_args: Any, **_kwargs: Any) -> list[float]:
        raise SelectionError("numeric")

    monkeypatch.setattr(ls, "selection_scores", fail)
    run = _Run(monkeypatch)
    await run.prepare()
    await _recall_in_core(run, monkeypatch, vector=_QUERY)
    assert (await run.last_event())["renderedIds"] == [1, 2, 3]
    assert run.access == [[1, 2, 3]]


@needs_numpy
async def test_core_delivers_the_control_rows_after_an_expired_deadline(
    db_engine_concurrent,
    monkeypatch: pytest.MonkeyPatch,
    armed: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    monkeypatch.setattr(ls, "_scoring_deadline", lambda started: monotonic() - 1.0)
    run = _Run(monkeypatch)
    await run.prepare()
    await _recall_in_core(run, monkeypatch, vector=_QUERY)
    assert (await run.last_event())["renderedIds"] == [1, 2, 3]


@needs_numpy
async def test_core_skips_selection_when_recall_made_no_query_vector(
    db_engine_concurrent,
    monkeypatch: pytest.MonkeyPatch,
    armed: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    run = _Run(monkeypatch)
    await run.prepare()
    await _recall_in_core(run, monkeypatch, vector=None)
    assert (await run.last_event())["renderedIds"] == [1, 2, 3]
    assert armed == []


@needs_numpy
async def test_an_extension_provider_wins_over_the_local_provider(
    db_engine_concurrent,
    monkeypatch: pytest.MonkeyPatch,
    armed: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    assert isinstance(ls.local_selection_provider(), ls.LocalSelectionProvider)
    run = _Run(monkeypatch)
    extension_provider = _RecordingProvider(run.rows)
    await run.prepare(extensions.MemoryExtension(selection=extension_provider))
    await _recall_in_core(run, monkeypatch, vector=_QUERY)
    assert extension_provider.calls == ["plan", "select", "finalize", "snapshot", "score_control"]
    assert run.recall_kwargs[0]["pool_k"] == 7
    assert (await run.last_event())["renderedIds"] == [2, 1]
    assert armed == []
    assert ri._selection_provider() is extension_provider


def _stderr_lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return [line for line in capsys.readouterr().err.splitlines() if "selection" in line]


@needs_numpy
def test_the_default_rule_is_applied_to_the_settings_of_a_local_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(install_model_cache(tmp_path)))
    _knob(monkeypatch, None)
    hooks_cli._use_local_engine_selection()
    assert hooks_cli.get_memory_settings().memory_local_selection == "off"
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, None)
    hooks_cli._use_local_engine_selection()
    assert hooks_cli.get_memory_settings().memory_local_selection == "on"
    _knob(monkeypatch, "off")
    hooks_cli._use_local_engine_selection()
    assert hooks_cli.get_memory_settings().memory_local_selection == "off"


def test_a_hook_says_one_line_only_for_an_explicit_on_without_an_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(install_model_cache(tmp_path)))
    _knob(monkeypatch, None)
    hooks_cli._use_local_engine_selection()
    hooks_cli._announce_selection_not_ready()
    assert _stderr_lines(capsys) == []
    _knob(monkeypatch, "off")
    hooks_cli._use_local_engine_selection()
    hooks_cli._announce_selection_not_ready()
    assert _stderr_lines(capsys) == []
    _knob(monkeypatch, "on")
    hooks_cli._use_local_engine_selection()
    hooks_cli._announce_selection_not_ready()
    assert _stderr_lines(capsys) == [
        "memtrunk hook: MEMORY_LOCAL_SELECTION is on, but the selection artifact is not installed, "
        "so recall runs without selection."
    ]


@needs_numpy
def test_a_hook_names_the_embedder_for_an_explicit_on_without_the_local_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(tmp_path, monkeypatch)
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    _knob(monkeypatch, "on")
    hooks_cli._use_local_engine_selection()
    hooks_cli._announce_selection_not_ready()
    assert _stderr_lines(capsys) == [
        "memtrunk hook: MEMORY_LOCAL_SELECTION is on, but the local embedding model is not in "
        "use, so recall runs without selection."
    ]


@needs_numpy
def test_dropping_the_model_turns_a_default_selection_off_and_keeps_an_explicit_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, None)
    hooks_cli._use_local_engine_selection()
    assert hooks_cli.get_memory_settings().memory_local_selection == "on"
    hooks_cli._drop_model()
    assert hooks_cli.get_memory_settings().memory_local_selection == "off"
    assert hooks_cli._selection_status_lines() != []
    _knob(monkeypatch, "on")
    hooks_cli._use_local_engine_selection()
    hooks_cli._drop_model()
    assert hooks_cli.get_memory_settings().memory_local_selection == "on"


@needs_numpy
def test_a_hook_is_silent_for_an_explicit_on_with_an_installed_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, "on")
    hooks_cli._use_local_engine_selection()
    hooks_cli._announce_selection_not_ready()
    assert _stderr_lines(capsys) == []


def test_the_recall_hook_prints_the_line_and_other_hooks_do_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io
    import json

    from memtrunk_memory import __main__ as cli

    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'memory.db'}")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_RERANKER_PROVIDER", "none")
    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("MEMTRUNK_MEMORY_URL", raising=False)
    event = {
        "session_id": "s1",
        "cwd": "/work/zorblax",
        "hook_event_name": "UserPromptSubmit",
        "prompt": "what did we decide about the zorblaxian flumph allocator?",
    }

    def run(name: str) -> list[str]:
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
        with pytest.raises(SystemExit):
            cli.main(["hook", name, "--time-limit", "120"])
        return _stderr_lines(capsys)

    _knob(monkeypatch, "on")
    assert len(run("recall")) == 1
    assert run("capture-turn") == []
    _knob(monkeypatch, None)
    assert run("recall") == []


@needs_numpy
def test_status_prints_one_line_when_selection_is_off_for_want_of_an_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse

    monkeypatch.setenv("MEMORY_LOCAL_EMBEDDER_CACHE_DIR", str(install_model_cache(tmp_path)))
    line = ["selection: off, the selection artifact is not installed"]
    for value in (None, "on"):
        _knob(monkeypatch, value)
        assert hooks_cli._selection_status_lines() == line
    _knob(monkeypatch, "off")
    assert hooks_cli._selection_status_lines() == []
    _install(tmp_path, monkeypatch)
    _knob(monkeypatch, None)
    assert hooks_cli._selection_status_lines() == ["selection: on, artifact source: operator file"]

    async def status(_args: argparse.Namespace) -> dict[str, Any]:
        return {"dataDir": "~/.memtrunk"}

    monkeypatch.setattr(hooks_cli, "_status", status)
    monkeypatch.setattr(hooks_cli, "_status_lines", lambda _status: ["dataDir: ~/.memtrunk"])
    monkeypatch.setattr(art, "SELECTION_ARTIFACTS", {})
    _knob(monkeypatch, None)
    args = argparse.Namespace(data_dir="x", json=False)
    assert hooks_cli.run_status(args) == 0
    assert capsys.readouterr().out.splitlines()[-1] == line[0]
    args.json = True
    hooks_cli.run_status(args)
    assert "selection" not in capsys.readouterr().out


@needs_numpy
async def test_plan_refuses_when_the_embedder_is_another_model(
    provider: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert await provider.plan("owner", "s") is not None
    monkeypatch.setattr(ls, "current_embedder_model", lambda: "another/encoder")
    with caplog.at_level("WARNING", logger="memtrunk_memory"):
        assert await provider.plan("owner", "s") is None
        assert await provider.plan("owner", "s") is None
    assert caplog.text.count("not the one the artifact was made for") == 1
    monkeypatch.setattr(ls, "current_embedder_model", lambda: None)
    assert await provider.plan("owner", "s") is not None


@needs_numpy
async def test_core_leaves_recall_unchanged_when_the_embedder_is_another_model(
    db_engine_concurrent,
    monkeypatch: pytest.MonkeyPatch,
    armed: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    _install(tmp_path, monkeypatch, threshold=0.0001)
    _knob(monkeypatch, "on")
    monkeypatch.setattr(ls, "current_embedder_model", lambda: "another/encoder")
    run = _Run(monkeypatch)
    await run.prepare()
    await _recall_in_core(run, monkeypatch, vector=_QUERY)
    assert (await run.last_event())["renderedIds"] == [1, 2, 3]
    assert "pool_k" not in run.recall_kwargs[0] and armed == []


def test_two_threads_load_the_artifact_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.json"
    path.write_bytes(b"{}")
    loads: list[Path] = []

    def slow_load(file: Path) -> Any:
        loads.append(file)
        time.sleep(0.2)
        return object()

    monkeypatch.setattr(ls, "load_artifact", slow_load)
    results: list[Any] = []
    threads = [
        threading.Thread(target=lambda: results.append(ls._provider_for(path))) for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(loads) == 1
    assert len({id(provider) for provider in results}) == 1
