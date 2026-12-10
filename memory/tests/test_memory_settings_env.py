"""MemorySettings against memory's own env template: an empty value for an optional key falls back
to the default, a valid value is read, an invalid non-empty value fails loudly at construction."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from memtrunk_memory.shared import runtime_config
from memtrunk_memory.shared.settings import MemorySettings

_TEMPLATE = Path(__file__).resolve().parents[1] / ".env.example"


def test_optional_memory_env_template_empty_values_use_defaults(monkeypatch: pytest.MonkeyPatch):
    entries = dict(
        line.split("=", 1)
        for line in _TEMPLATE.read_text().splitlines()
        if line and not line.startswith("#") and "=" in line
    )
    for key in (
        "MEMORY_LIVE_SESSIONS_ENABLED",
        "MEMORY_INJECTION_SIGNAL_BATCH_SIZE",
        "MEMORY_CONTAMINATION_SHADOW_ENABLED",
    ):
        assert entries[key] == ""
        monkeypatch.setenv(key, entries[key])
    settings = MemorySettings()
    assert settings.memory_live_sessions_enabled is False
    assert settings.memory_contamination_shadow_enabled is False
    assert settings.memory_injection_signal_batch_size == 500


@pytest.mark.parametrize("enabled,batch", [("true", "1"), ("false", "5000")])
def test_optional_memory_env_explicit_valid_values(enabled, batch, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMORY_LIVE_SESSIONS_ENABLED", enabled)
    monkeypatch.setenv("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", batch)
    settings = MemorySettings()
    assert settings.memory_live_sessions_enabled is (enabled == "true")
    assert settings.memory_injection_signal_batch_size == int(batch)


@pytest.mark.parametrize(
    "key,value",
    [
        ("MEMORY_LIVE_SESSIONS_ENABLED", "invalid"),
        ("MEMORY_CONTAMINATION_SHADOW_ENABLED", "invalid"),
        ("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "invalid"),
        ("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "0"),
        ("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", "5001"),
        ("MEMORY_INJECTION_SIGNAL_BATCH_SIZE", " "),
    ],
)
def test_optional_memory_env_invalid_nonempty_values_fail(
    key, value, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        MemorySettings()


def test_embedding_cache_path_is_empty_by_default_and_in_the_template(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("MEMORY_EMBEDDING_CACHE_PATH", raising=False)
    assert MemorySettings().memory_embedding_cache_path == ""
    assert "MEMORY_EMBEDDING_CACHE_PATH=\n" in _TEMPLATE.read_text()
    monkeypatch.setenv("MEMORY_EMBEDDING_CACHE_PATH", "")
    assert MemorySettings().memory_embedding_cache_path == ""


@pytest.mark.parametrize("value", ["/var/tmp/vectors.db", "~/vectors.db"])
def test_embedding_cache_path_takes_an_absolute_or_home_path(
    value: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MEMORY_EMBEDDING_CACHE_PATH", value)
    assert MemorySettings().memory_embedding_cache_path == value


@pytest.mark.parametrize("value", ["vectors.db", "./vectors.db", " "])
def test_embedding_cache_path_refuses_a_relative_path(value: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMORY_EMBEDDING_CACHE_PATH", value)
    with pytest.raises(ValidationError):
        MemorySettings()


def test_runtime_config_get_settings_late_binds_to_memory_settings(monkeypatch) -> None:
    """Looked up at call time, not bound at import, so patching get_memory_settings reaches every
    memory caller."""
    sentinel = object()
    monkeypatch.setattr("memtrunk_memory.shared.settings.get_memory_settings", lambda: sentinel)
    assert runtime_config.get_settings() is sentinel
