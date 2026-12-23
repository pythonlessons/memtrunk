"""Env-level settings for the content of the recall block and of the live-sessions block.

``MemorySettings`` inherits these fields, so each env name is the field name in uppercase. Each
setting is opt-in: its default keeps the output of both blocks. A value that the admin settings
store holds wins over the env value. ``recall_content`` resolves the two.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field
from pydantic_settings import BaseSettings


class RecallContentSettings(BaseSettings):
    # Live-session awareness: a session sees a short status line for its OWN other live
    # sessions (same userId only — never cross-user) — short session id, workspace/branch,
    # last-activity age, and a structural tool/category focus, never prompt text or raw
    # content. Default OFF. Admin-tunable via the memoryLiveSessionsEnabled server setting;
    # this env field is only its "off unless an admin opts in" floor.
    memory_live_sessions_enabled: bool = False
    # True keeps captured turns in the block for a user with a full summarizer setup.
    memory_recall_raw_turns_enabled: bool = False
    # True moves typed rules to their own first section and adds one sentence to the header.
    memory_render_directive_rules_enabled: bool = False
    # True marks the newest line of each section that has two rows or more.
    memory_render_currency_enabled: bool = False
    # The most rows in the block. 0 sets no cap.
    memory_injection_max_rows: Annotated[int, Field(ge=0)] = 0
    # The three settings for agent reports in the recall.
    memory_agent_reported_recall_enabled: bool = False
    memory_agent_reported_recall_weight: float = Field(
        default=1.0, ge=0.0, le=1.0, allow_inf_nan=False
    )
    memory_agent_reported_min_score: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    # True lists only activity in the project of the request.
    memory_live_sessions_same_project: bool = False
    # True shows only the last part of a workspace path.
    memory_live_sessions_short_path: bool = False
