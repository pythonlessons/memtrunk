"""Plain utility retry policy: one candidate, one POST, no recovery."""

from .summarizer import SummarizerPermanentError

UNKNOWN_OUTCOME = "Single-attempt generation failed; its outcome may be unknown."
HEADER_NAME = "x-memtrunk-single-attempt"


class SummarizerSingleAttemptError(SummarizerPermanentError):
    """Terminal even when inference succeeded but its response or bookkeeping failed."""

    def __init__(self) -> None:
        super().__init__(UNKNOWN_OUTCOME, status=None)


def policy_headers() -> dict[str, str]:
    return {HEADER_NAME: "1", "x-memtrunk-usage-accounting": "1"}
