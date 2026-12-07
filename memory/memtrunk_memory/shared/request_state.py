from __future__ import annotations

from typing import Any, Protocol


class RequestStateCarrier(Protocol):
    @property
    def state(self) -> Any: ...
