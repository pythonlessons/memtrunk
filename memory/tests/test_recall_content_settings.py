"""Where each content setting of the recall and live-sessions blocks reads its value from."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from memtrunk_memory.admin import settings_view
from memtrunk_memory.shared import knob_store, recall_content
from memtrunk_memory.shared.knob_defaults import MEMORY_ENV_SEEDED, MEMORY_KNOB_DEFAULTS
from memtrunk_memory.shared.knob_registry import KNOBS_BY_KEY
from tests.settings_support import reset_settings_caches

# Columns: setting, variable, reader, default, variable text, its parsed value, a stored value.
CASES: tuple[tuple[str, str, Callable[[], Any], Any, str, Any, Any], ...] = (
    (
        "memoryRecallRawTurnsEnabled",
        "MEMORY_RECALL_RAW_TURNS_ENABLED",
        recall_content.recall_raw_turns_enabled,
        False,
        "true",
        True,
        False,
    ),
    (
        "memoryRenderDirectiveRulesEnabled",
        "MEMORY_RENDER_DIRECTIVE_RULES_ENABLED",
        recall_content.render_directive_rules_enabled,
        False,
        "true",
        True,
        False,
    ),
    (
        "memoryRenderCurrencyEnabled",
        "MEMORY_RENDER_CURRENCY_ENABLED",
        recall_content.render_currency_enabled,
        False,
        "true",
        True,
        False,
    ),
    (
        "memoryInjectionMaxRows",
        "MEMORY_INJECTION_MAX_ROWS",
        recall_content.injection_max_rows,
        0,
        "7",
        7,
        0,
    ),
    (
        "memoryAgentReportedRecallEnabled",
        "MEMORY_AGENT_REPORTED_RECALL_ENABLED",
        recall_content.agent_reported_recall_enabled,
        False,
        "true",
        True,
        False,
    ),
    (
        "memoryAgentReportedRecallWeight",
        "MEMORY_AGENT_REPORTED_RECALL_WEIGHT",
        recall_content.agent_reported_recall_weight,
        1.0,
        "0.5",
        0.5,
        0.0,
    ),
    (
        "memoryAgentReportedMinScore",
        "MEMORY_AGENT_REPORTED_MIN_SCORE",
        recall_content.agent_reported_min_score,
        0.0,
        "0.75",
        0.75,
        0.0,
    ),
    (
        "memoryLiveSessionsSameProject",
        "MEMORY_LIVE_SESSIONS_SAME_PROJECT",
        recall_content.live_sessions_same_project,
        False,
        "true",
        True,
        False,
    ),
    (
        "memoryLiveSessionsShortPath",
        "MEMORY_LIVE_SESSIONS_SHORT_PATH",
        recall_content.live_sessions_short_path,
        False,
        "true",
        True,
        False,
    ),
)
KEYS = tuple(case[0] for case in CASES)


def _store(values: dict[str, Any]) -> None:
    knob_store._cache = values
    knob_store._normalized_cache = None


@pytest.mark.parametrize("case", CASES, ids=KEYS)
def test_default_env_and_stored_value(
    case: tuple[Any, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    key, env, read, default, text, env_value, stored = case
    _store({})
    monkeypatch.setenv(env, "")
    reset_settings_caches()
    assert read() == default

    monkeypatch.setenv(env, text)
    reset_settings_caches()
    assert read() == env_value

    # The store has priority over the environment, even when it holds False or 0.
    _store({key: stored})
    assert read() == stored


@pytest.mark.parametrize(
    ("key", "read", "stored", "effective"),
    [
        ("memoryInjectionMaxRows", recall_content.injection_max_rows, 500, 200),
        ("memoryInjectionMaxRows", recall_content.injection_max_rows, -3, 0),
        ("memoryAgentReportedRecallWeight", recall_content.agent_reported_recall_weight, 4, 1.0),
        ("memoryAgentReportedMinScore", recall_content.agent_reported_min_score, -1, 0.0),
    ],
)
def test_a_stored_number_out_of_range_is_clamped(
    key: str, read: Callable[[], Any], stored: float, effective: float
) -> None:
    _store({key: stored})

    assert read() == effective


def test_each_key_is_a_tri_state_knob_that_the_env_does_not_seed() -> None:
    assert all(KNOBS_BY_KEY[key].tri_state for key in KEYS)
    assert all(MEMORY_KNOB_DEFAULTS[key] is None for key in KEYS)
    assert not set(KEYS) & set(MEMORY_ENV_SEEDED)
    assert {key: KNOBS_BY_KEY[key].env_var for key in KEYS} == {c[0]: c[1] for c in CASES}


def test_the_settings_view_reports_the_value_in_effect() -> None:
    server = {"memoryInjectionMaxRows": 500, "memoryRenderCurrencyEnabled": True}
    _store(dict(server))

    view = settings_view.memory_settings_view(server)

    assert view["memoryInjectionMaxRows"] == 200
    assert view["memoryRenderCurrencyEnabled"] is True
    assert view["memoryRecallRawTurnsEnabled"] is False
    assert view["memoryAgentReportedRecallWeight"] == 1.0
    assert view["memoryLiveSessionsEnabled"] is False
    status = view["settingStatus"]
    assert status["memoryInjectionMaxRows"] == {"effective": 200, "inherited": False}
    assert status["memoryLiveSessionsShortPath"] == {"effective": False, "inherited": True}
    assert status["memoryLiveSessionsEnabled"] == {"effective": False, "inherited": True}
