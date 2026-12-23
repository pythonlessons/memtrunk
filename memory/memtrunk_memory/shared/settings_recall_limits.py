"""Env-level settings for the limits of the work of one recall.

``MemorySettings`` inherits these fields, so each env name is the field name in uppercase. Each
setting is opt-in: its default sets no limit. A value that the admin settings store holds wins
over the env value. ``recall_limits`` resolves the two.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings

MAX_RECALL_MS = 60_000
MAX_LEXICAL_TERMS = 200
MAX_LEXICAL_ROWS = 100_000
MAX_RECALL_CONCURRENT = 1000
MAX_RECALL_WAIT_MS = 60_000


class RecallLimitSettings(BaseSettings):
    # The longest time of one recall in milliseconds. 0 sets no limit.
    memory_recall_max_ms: Annotated[int, Field(ge=0, le=MAX_RECALL_MS)] = 0
    # True cancels a recall or a hop of the service when its client closes the connection.
    memory_recall_stop_on_disconnect: bool = False
    # The most recalls that search at the same time in one process. 0 sets no limit.
    memory_recall_max_concurrent: Annotated[int, Field(ge=0, le=MAX_RECALL_CONCURRENT)] = 0
    # The longest wait for a place in milliseconds. 0 sets no limit.
    memory_recall_max_wait_ms: Annotated[int, Field(ge=0, le=MAX_RECALL_WAIT_MS)] = 0
    # The two caps of the PostgreSQL lexical search. 0 sets no cap.
    memory_lexical_max_terms: Annotated[int, Field(ge=0, le=MAX_LEXICAL_TERMS)] = 0
    memory_lexical_max_rows: Annotated[int, Field(ge=0, le=MAX_LEXICAL_ROWS)] = 0
