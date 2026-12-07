"""Cache reset for tests that change env-level settings.

Memory's settings are one lru_cache singleton; a test that sets an env var memory reads
(MEMTRUNK_PROCESS_ROLE, MEMORY_*) must clear it, so every such test goes through this one helper.
"""

from __future__ import annotations

import pytest

from memtrunk_memory.shared.settings import get_memory_settings


def reset_settings_caches() -> None:
    get_memory_settings.cache_clear()


def enable_auth(monkeypatch: pytest.MonkeyPatch, enabled: bool = True) -> None:
    """Pin auth_enabled on the live memory settings instance."""
    monkeypatch.setattr(get_memory_settings(), "auth_enabled", enabled)
