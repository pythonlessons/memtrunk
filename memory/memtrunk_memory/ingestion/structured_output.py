"""Structured-output request seam for summarizer candidates.

Lets a caller ask a summarizer
candidate for schema-constrained JSON through the best mechanism its wire protocol
supports (Anthropic's ``output_config.format`` / OpenAI's ``response_format``), with a
fallback ladder onto a plain prompted completion when the candidate's protocol has no
such mechanism, or when a schema-constrained attempt is rejected outright. The reply is
always returned as ordinary text — JSON output still arrives as a text block
(Anthropic) or message content (OpenAI), so response parsing is unchanged; this module
only decides what to ask for, never how to parse what comes back.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ..shared.platform.logs import logger
from .summarizer import AdjudicationCapable, ApiSummarizer, SummarizerPermanentError


@dataclass(frozen=True)
class StructuredSpec:
    """A named JSON schema a caller wants the next completion constrained to."""

    name: str
    schema: Mapping[str, Any]


@dataclass(frozen=True)
class StructuredReply:
    """A completion's raw text plus which path produced it: "schema" when the
    candidate's wire protocol accepted a schema-constrained request as-is, "prompted"
    when the candidate exposes no such mechanism, or when a schema-constrained attempt
    was rejected outright and this module fell back to a plain completion on the SAME
    candidate."""

    text: str
    mode: Literal["schema", "prompted"]


def request_fields(protocol: str, spec: StructuredSpec) -> dict[str, Any]:
    """Per-protocol structured-output request fields for *spec*, merged into an
    ``ApiSummarizer`` request body via its ``extra_body`` seam.

    "anthropic" -> Anthropic's GA ``output_config.format`` (NOT the deprecated
    ``output_format``, which needs a beta header and would 400 without one). "openai"
    -> a strict ``response_format`` json_schema. Any other protocol (no
    structured-output mechanism known here) -> ``{}``, which tells the caller to fall
    back to a plain prompted completion."""
    if protocol == "anthropic":
        return {"output_config": {"format": {"type": "json_schema", "schema": spec.schema}}}
    if protocol == "openai":
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": spec.name, "strict": True, "schema": spec.schema},
            }
        }
    return {}


async def complete_structured(
    candidate: AdjudicationCapable,
    system: str,
    prompt: str,
    *,
    spec: StructuredSpec,
    max_tokens: int,
) -> StructuredReply:
    """Ask *candidate* to complete *system*/*prompt* constrained to *spec*, through
    whichever mechanism its wire protocol supports, falling back to a plain prompted
    completion on the SAME candidate when none exists or a schema-constrained attempt
    is rejected outright.

    Only ``ApiSummarizer`` exposes a wire protocol this module can target —
    ``FakeSummarizer`` always gets a plain prompted call, unchanged.
    A ``SummarizerPermanentError`` whose ``status`` is 400 or 422 — a deterministic
    rejection of the schema-constrained request itself, never a money or availability
    failure — retries once, plain, on the same candidate; any other status (including
    ``None``), and every transient/quota/unavailable error, propagates unchanged to the
    caller's own failover loop (``summarizer_resolution._run_with_failover_served``)."""
    if isinstance(candidate, ApiSummarizer) and (
        fields := request_fields(candidate._protocol, spec)
    ):
        try:
            text = await candidate.complete_adjudication(
                system, prompt, max_tokens=max_tokens, extra_body=fields
            )
        except SummarizerPermanentError as exc:
            if exc.status not in (400, 422):
                raise
            logger.warn(
                "structured output schema rejected (model="
                f"{candidate._model or 'default'}, status={exc.status}), retrying prompted"
            )
            text = await candidate.complete_adjudication(system, prompt, max_tokens=max_tokens)
            return StructuredReply(text=text, mode="prompted")
        return StructuredReply(text=text, mode="schema")
    text = await candidate.complete_adjudication(system, prompt, max_tokens=max_tokens)
    return StructuredReply(text=text, mode="prompted")


__all__ = ["StructuredReply", "StructuredSpec", "complete_structured", "request_fields"]
