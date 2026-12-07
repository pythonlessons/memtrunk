"""The live admin gate for the session-pinned memory ledger (default ON).

Lives in ``shared`` so ``observability`` can read the same gate the injection path reads
without importing ``injection``: the outcome scorer's walk-forward is only sound
while the ledger replays frozen blocks into later requests.
"""

from __future__ import annotations

from .runtime_config import bool_setting, get_settings


def memory_ledger_enabled() -> bool:
    """Live admin gate for the ledger feature (default ON)."""
    return bool_setting("memoryLedgerEnabled", default=get_settings().memory_ledger_enabled)


__all__ = ["memory_ledger_enabled"]
