"""The fixed texts of the Claude Code client's own requests.

``content_filters`` matches them and states what each class means. The strings drift with client
versions, so they live in this one module.
"""

from __future__ import annotations

_SIDE_REQUEST_LITERALS: tuple[str, ...] = (
    "Describe your most recent action in 3-5 words",
    "CRITICAL: Respond with TEXT ONLY. Do NOT call an",
    "The user stepped away and is coming back",
    "[SUGGESTION MODE: Suggest what the user might naturally type next into Claude Code.]",
    "Perform a web search for the query:",
    "Web page content:\n---\n",
    "Stage 1 does NOT apply user intent or ALLOW exceptions",
    "Review the classification process and follow it carefully",
    "Err on the side of blocking. Your ENTIRE response MUST begin with <block>",
    "Err on the side of blocking. Stage 1 does NOT apply user intent or ALLOW exceptions",
)

_HARNESS_TURN_LITERALS: tuple[str, ...] = (
    "The previous response failed to produce a valid tool call",
    "[Your previous response had no visible output",
    "Output token limit hit. Resume directly — no apology, no recap of what you were doing.",
    "The coordinator sent a message while you were working:\n",
    'Another Claude session sent a message while you were working:\n<agent-message from="',
    "This session is being continued from a previous conversation that ran out of context.",
)

# Helpers whose user message has no fixed text. The system prompt identifies them.
_SIDE_REQUEST_SYSTEM_LITERALS: tuple[str, ...] = (
    "You write a 3-5 word progress label for a background agent, "
    "from short notes about what it is doing.",
)

# The two class-A literals an agent-selection denylist would key on.
CLIENT_UTILITY_PROMPTS: tuple[tuple[str, str], ...] = (
    ("claude-code", _SIDE_REQUEST_LITERALS[0]),
    ("claude-code", _SIDE_REQUEST_LITERALS[1]),
)
