"""What kind of process memory runs in: the gateway's in-process library, or the standalone service.

Cross-worker invalidation stays inert in a library process while it is the only process
(``MEMTRUNK_PROCESS_ROLE=all``). The standalone service always publishes and listens: it shares
memory's database with other processes (its own api/worker split, and the gateway's in-process
workers until the cutover), whatever ``MEMTRUNK_PROCESS_ROLE`` that process was started with.
"""

from __future__ import annotations

_standalone_service = False


def mark_standalone_service(active: bool) -> None:
    """Declare this process the standalone Memory Service for as long as it serves."""
    global _standalone_service
    _standalone_service = active


def is_standalone_service() -> bool:
    return _standalone_service
