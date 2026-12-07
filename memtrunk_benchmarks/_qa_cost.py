"""The call and token estimate that the QA runner prints before a run. It makes no network call.

The estimate assumes four characters for each token unless the caller gives a ratio. The preflight
measures a ratio for a real endpoint. The tokenizer of a current model can give far fewer characters
for each token. Treat each range as a guide, not a bound. Memory lines in the reader prompt run from
the 25th to the 95th percentile length of the turns of the dataset. The reader answer runs from the
length of the gold answer up to its token cap.

Three more inputs change the numbers. A call overhead adds a constant number of input tokens to each
call. A thinking share raises the output of each call, so that thinking is that share of the output
tokens, up to the output limit of the call. A long-prompt size splits the calls: a call with more
input tokens than the size can have a higher price, and the table counts those calls for each end of
the range.

A consolidated run adds the summarizer calls of the memory package: one digest call for each
chunk of each session and up to two adjudicator calls for each later session of a case. The sizes
of those calls are assumptions that the notes of ``format_estimate`` name.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

CHARS_PER_TOKEN: Final = 4
ROLES: Final = ("reader", "judge", "summarizer")
DIGEST_SYSTEM_TOKENS: Final = 820
DIGEST_FRAME_TOKENS: Final = 20
KNOWN_FACTS_TOKENS: Final = 1000
DIGEST_OUTPUT: Final = (400, 2048)
DIGEST_MAX_TOKENS: Final = 4096
DIGEST_RETRY_MAX_TOKENS: Final = 8192
ENRICHMENT_BATCH: Final = 16
DIGEST_CALLS_PER_MINUTE: Final = 60
ADJUDICATOR_PROMPT_CHARS: Final = 3000 * CHARS_PER_TOKEN
ADJUDICATOR_MAX_INPUT: Final = 530 + 3000
ADJUDICATOR_MAX_OUTPUT: Final = 300
ADJUDICATOR_CALLS_PER_LATER_SESSION: Final = 2
DIGEST_CHUNK_CHARS: Final = 240_000
DIGEST_CHUNK_TURNS: Final = 120
ASSUMPTIONS: Final = (
    "  recall: about --k memories for each question; a memory line runs from the 25th to the",
    "    95th percentile length of the turns of its case",
    "  read output: from the length of the gold answer up to --reader-max-tokens",
    "  judge output: the token range of the judge of the benchmark",
    "  retries: the runner repeats a call that fails with 429, 5xx or a transport error, up to 5",
    "    times; the table counts each call once and has no retry allowance. A reply with no answer",
    "    text is billed and retried too, up to 6 attempts for one call; the table does not count",
    "    those attempts either",
)
CONSOLIDATION_NOTES: Final = (
    "consolidation sizes are assumptions, not measurements:",
    "  digest: one call for each 240,000 characters or 120 turns of a session, at least one",
    "  digest input: about 820 tokens of instructions and the transcript, plus up to 1,000 tokens",
    "    of known facts for a later session",
    f"  digest output: {DIGEST_OUTPUT[0]} to {DIGEST_MAX_TOKENS:,} tokens for each call, where",
    f"    {DIGEST_MAX_TOKENS:,} is the limit that the memory package sends for a digest call;",
    "    the thinking tokens of digest calls are inside that bound",
    f"  digest retry: a truncated digest call repeats once with up to {DIGEST_RETRY_MAX_TOKENS:,}",
    "    tokens; the table does not count that retry",
    "  adjudicator: 0 to 2 calls for each session after the first of a case (new facts and",
    "    procedures with a close stored candidate); up to 3,530 tokens in and 300 out for a call",
    f"  recall: a recalled digest line counts as {DIGEST_OUTPUT[1]:,} tokens in the upper bound of",
    "    the read stage",
)

Prices = Mapping[str, tuple[float | None, float | None]]


def tokens_of(chars: int, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    return math.ceil(chars / chars_per_token)


@dataclass(frozen=True, slots=True)
class Sizing:
    """How a role turns characters into tokens, and what each call adds beyond its text."""

    chars_per_token: float = CHARS_PER_TOKEN
    call_overhead: int = 0
    thinking_share: float = 0.0

    def tokens(self, chars: int) -> int:
        return tokens_of(chars, self.chars_per_token)

    def thinking(self, output: int, cap: int | None = None) -> int:
        """*output* answer tokens raised so that thinking is the thinking share of all output."""
        raised = math.ceil(output / (1 - self.thinking_share))
        return raised if cap is None else max(output, min(raised, cap))


@dataclass(frozen=True, slots=True)
class Basis:
    """What the estimate rests on. *source* says where the token ratio comes from."""

    reader: Sizing = Sizing()
    judge: Sizing = Sizing()
    long_prompt_tokens: int | None = None
    long_prices: Mapping[str, tuple[float | None, float | None]] = field(default_factory=dict)
    source: str = "an assumption"
    notes: tuple[str, ...] = ()

    def sizing(self, role: str | None) -> Sizing:
        return self.judge if role == "judge" else self.reader


@dataclass(frozen=True, slots=True)
class Range:
    low: int
    high: int

    def __add__(self, other: Range) -> Range:
        return Range(self.low + other.low, self.high + other.high)


@dataclass(frozen=True, slots=True)
class QuestionSize:
    question_chars: int
    gold_chars: int
    date_chars: int
    memories: int
    memory_tokens: Range


@dataclass(frozen=True, slots=True)
class SessionSize:
    chars: int
    turns: int


@dataclass(frozen=True, slots=True)
class StageEstimate:
    stage: str
    role: str | None
    llm_calls: int
    memory_calls: int
    input: Range
    output: Range
    llm_calls_low: int | None = None
    long_calls: Range = Range(0, 0)
    long_input: Range = Range(0, 0)
    long_output: Range = Range(0, 0)

    @property
    def calls_low(self) -> int:
        return self.llm_calls if self.llm_calls_low is None else self.llm_calls_low


class _Tally:
    """The calls of one stage. With a long-prompt size it also keeps the calls above that size.

    The low end and the high end of a range are two cases. Each case has its own calls above the
    size, because a call that is short in the low case can be long in the high case.
    """

    def __init__(self, long_prompt: int | None) -> None:
        self.long_prompt = long_prompt
        self.input = self.output = Range(0, 0)
        self.long_calls, self.long_input, self.long_output = ([0, 0] for _ in range(3))

    def add(self, total_in: Range, total_out: Range, calls: int = 1) -> None:
        """Add *calls* calls that have these totals. A call counts as long when the average input
        of the calls is above the long-prompt size."""
        self.input += total_in
        self.output += total_out
        if self.long_prompt is None:
            return
        for end, (tokens_in, tokens_out) in enumerate(
            ((total_in.low, total_out.low), (total_in.high, total_out.high))
        ):
            if tokens_in > self.long_prompt * calls:
                self.long_calls[end] += calls
                self.long_input[end] += tokens_in
                self.long_output[end] += tokens_out

    def stage(
        self, name: str, role: str, llm_calls: int, calls_low: int | None = None
    ) -> StageEstimate:
        return StageEstimate(
            name,
            role,
            llm_calls,
            0,
            self.input,
            self.output,
            calls_low,
            Range(*self.long_calls),
            Range(*self.long_input),
            Range(*self.long_output),
        )


def estimate(
    *,
    ingest_calls: int,
    questions: Sequence[QuestionSize],
    reader_template_chars: int,
    judge_template_chars: int,
    reader_max_tokens: int,
    judge_output: Range,
    judge_max_tokens: int | None = None,
    basis: Basis = Basis(),
) -> list[StageEstimate]:
    none = Range(0, 0)
    read, judged = _Tally(basis.long_prompt_tokens), _Tally(basis.long_prompt_tokens)
    for q in questions:
        fixed = basis.reader.tokens(reader_template_chars + q.question_chars + q.date_chars)
        overhead = basis.reader.call_overhead
        gold = basis.reader.tokens(q.gold_chars)
        answer = Range(
            basis.reader.thinking(min(max(gold, 1), reader_max_tokens), reader_max_tokens),
            reader_max_tokens,
        )
        read.add(
            Range(
                fixed + overhead + q.memories * q.memory_tokens.low,
                fixed + overhead + q.memories * q.memory_tokens.high,
            ),
            answer,
        )
        base = basis.judge.tokens(judge_template_chars + q.question_chars + q.gold_chars)
        answer_tokens = Range(min(gold, reader_max_tokens), reader_max_tokens)
        judged.add(
            Range(
                base + basis.judge.call_overhead + answer_tokens.low,
                base + basis.judge.call_overhead + answer_tokens.high,
            ),
            Range(
                basis.judge.thinking(judge_output.low, judge_max_tokens),
                basis.judge.thinking(judge_output.high, judge_max_tokens),
            ),
        )
    count = len(questions)
    return [
        StageEstimate("ingest", None, 0, ingest_calls, none, none),
        StageEstimate("recall", None, 0, count, none, none),
        read.stage("read", "reader", count),
        judged.stage("judge", "judge", count),
    ]


def digest_chunks(chars: int, turns: int) -> int:
    return max(1, -(-chars // DIGEST_CHUNK_CHARS), -(-turns // DIGEST_CHUNK_TURNS))


def consolidation(
    sessions: Sequence[SessionSize], *, cases: int, basis: Basis = Basis()
) -> list[StageEstimate]:
    """The digest and adjudicator calls of the summarizer for the sessions of *cases* cases.

    The summarizer uses the endpoint of the reader, so it takes the sizing of the reader.
    """
    size, digest = basis.reader, _Tally(basis.long_prompt_tokens)
    digest_calls = 0
    for session in sessions:
        chunks = digest_chunks(session.chars, session.turns)
        fixed = chunks * (DIGEST_SYSTEM_TOKENS + DIGEST_FRAME_TOKENS + size.call_overhead)
        transcript = size.tokens(session.chars)
        digest_calls += chunks
        digest.add(
            Range(fixed + transcript, fixed + chunks * KNOWN_FACTS_TOKENS + transcript),
            Range(
                chunks * size.thinking(DIGEST_OUTPUT[0], DIGEST_MAX_TOKENS),
                chunks * size.thinking(DIGEST_MAX_TOKENS, DIGEST_MAX_TOKENS),
            ),
            chunks,
        )
    later = max(len(sessions) - cases, 0)
    adjudicator_calls = ADJUDICATOR_CALLS_PER_LATER_SESSION * later
    adjudicator = _Tally(basis.long_prompt_tokens)
    adjudicator.add(
        Range(0, adjudicator_calls * (ADJUDICATOR_MAX_INPUT + size.call_overhead)),
        Range(0, adjudicator_calls * size.thinking(ADJUDICATOR_MAX_OUTPUT)),
        adjudicator_calls,
    )
    return [
        digest.stage("ingest:digest", "summarizer", digest_calls),
        adjudicator.stage("ingest:adjudicator", "summarizer", adjudicator_calls, 0),
    ]


def ingest_load(
    turns: int, digest_calls: int, *, consolidate: bool, hook: bool = False
) -> dict[str, float | int]:
    """The lower bounds of the work of the ingest stage that the call table does not show.

    ``memory_remember`` embeds each turn inline, so an embedder URL makes one embed call for each
    turn, one after the other. A consolidated run also enriches the captured turns in batches and
    starts digest calls at the pace ceiling of the memory package. Both counts leave out the
    time of the replies and the embeds of digests and facts. A hook run calls no
    ``memory_remember``, so its only embed calls come from the enrichment batches.
    """
    if hook:
        return {"enrichment_embed_calls": -(-turns // ENRICHMENT_BATCH)}
    if not consolidate:
        return {"embed_calls": turns}
    return {
        "embed_calls": turns,
        "enrichment_embed_calls": -(-turns // ENRICHMENT_BATCH),
        "digest_calls": digest_calls,
        "digest_hours_at_least": round(digest_calls / DIGEST_CALLS_PER_MINUTE / 60, 2),
    }


def format_ingest_load(load: Mapping[str, float | int]) -> list[str]:
    if "embed_calls" not in load:
        return [
            "ingest load, lower bounds, when an embedder URL is set:",
            f"  enrichment embed calls: {load['enrichment_embed_calls']:,}, one for each batch of"
            f" up to {ENRICHMENT_BATCH} turns, and no memory_remember call",
        ]
    lines = [
        "ingest load, lower bounds, when an embedder URL is set:",
        f"  embed calls: {load['embed_calls']:,} in sequence, one for each turn, from"
        " memory_remember",
    ]
    if "digest_calls" in load:
        lines += [
            f"  enrichment embed calls: {load['enrichment_embed_calls']:,} more, one for each"
            f" batch of up to {ENRICHMENT_BATCH} turns, and more for the digests and the facts",
            f"  digest pace: {load['digest_calls']:,} digest calls at {DIGEST_CALLS_PER_MINUTE}"
            f" call starts a minute need at least {load['digest_hours_at_least']:g} hours,"
            " from that ceiling alone",
        ]
    return lines


def stage_cost(
    item: StageEstimate, prices: Prices, long_prices: Prices | None = None
) -> tuple[float, float] | None:
    """The cost range of one stage, or None when it has no LLM role or its role has no price.

    A call above the long-prompt size uses the long price of its role when there is one. A call
    that has a long price pays it for the input and the output.
    """
    price_in, price_out = prices.get(item.role or "", (None, None))
    if price_in is None or price_out is None:
        return None
    long_in, long_out = (long_prices or {}).get(item.role or "", (None, None))
    long_in = price_in if long_in is None else long_in
    long_out = price_out if long_out is None else long_out
    ends = (
        (item.input.low, item.output.low, item.long_input.low, item.long_output.low),
        (item.input.high, item.output.high, item.long_input.high, item.long_output.high),
    )
    low, high = (
        (
            (tokens_in - long_tokens_in) * price_in
            + (tokens_out - long_tokens_out) * price_out
            + long_tokens_in * long_in
            + long_tokens_out * long_out
        )
        / 1_000_000
        for tokens_in, tokens_out, long_tokens_in, long_tokens_out in ends
    )
    return low, high


def _cost_by_role(
    items: Sequence[StageEstimate], prices: Prices, long_prices: Prices
) -> dict[str, list[float] | None]:
    """The cost range of each role that has a stage, or None for a role with no price."""
    by_role: dict[str, list[float] | None] = {}
    for role in ROLES:
        costs = [stage_cost(item, prices, long_prices) for item in items if item.role == role]
        if costs:
            by_role[role] = (
                None if None in costs else [round(sum(c[i] for c in costs if c), 4) for i in (0, 1)]
            )
    return by_role


def _long_warnings(items: Sequence[StageEstimate], basis: Basis) -> list[str]:
    """The long-prompt lines. A role with long calls and no long price gets a warning."""
    if (size := basis.long_prompt_tokens) is None:
        return []
    lines = []
    for item in items:
        if item.role and item.long_calls.high:
            lines.append(
                f"  {item.stage}: {item.long_calls.low:,} to {item.long_calls.high:,} calls "
                f"above {size:,} input tokens"
            )
    if not lines:
        return [f"long prompts: no call is estimated above {size:,} input tokens"]
    unpriced = sorted(
        {
            item.role
            for item in items
            if item.role
            and item.long_calls.high
            and None in basis.long_prices.get(item.role, (None, None))
        }
    )
    head = f"long prompts: calls estimated above {size:,} input tokens (low case to high case):"
    warning = (
        [
            f"warning: a long price is missing for {', '.join(unpriced)} (--price-in-long and "
            "--price-out-long): a provider can charge a higher price for these calls, so the "
            "cost above can be too low"
        ]
        if unpriced
        else []
    )
    return [head, *lines, *warning]


def as_dict(
    items: Sequence[StageEstimate],
    prices: Prices,
    load: Mapping[str, float | int] | None = None,
    basis: Basis = Basis(),
) -> dict[str, Any]:
    stages = {}
    for item in items:
        cost = stage_cost(item, prices, basis.long_prices)
        stages[item.stage] = {
            "role": item.role,
            "llm_calls": item.llm_calls,
            "llm_calls_low": item.calls_low,
            "memory_calls": item.memory_calls,
            "input_tokens": [item.input.low, item.input.high],
            "output_tokens": [item.output.low, item.output.high],
            "long_prompt_calls": [item.long_calls.low, item.long_calls.high],
            "cost": None if cost is None else [round(cost[0], 4), round(cost[1], 4)],
        }
    priced = [stage_cost(item, prices, basis.long_prices) for item in items if item.role]
    total = (
        None
        if not priced or None in priced
        else [
            round(sum(c[0] for c in priced if c), 4),
            round(sum(c[1] for c in priced if c), 4),
        ]
    )
    return {
        "stages": stages,
        "cost": total,
        "cost_by_role": _cost_by_role(items, prices, basis.long_prices),
        "chars_per_token": {
            "reader": basis.reader.chars_per_token,
            "judge": basis.judge.chars_per_token,
            "source": basis.source,
        },
        "call_overhead_tokens": {
            "reader": basis.reader.call_overhead,
            "judge": basis.judge.call_overhead,
        },
        "thinking_output_share": {
            "reader": basis.reader.thinking_share,
            "judge": basis.judge.thinking_share,
        },
        "long_prompt_tokens": basis.long_prompt_tokens,
        "warnings": [*_long_warnings(items, basis)] if basis.long_prompt_tokens else [],
        "notes": list(basis.notes),
        **({"ingest_load": dict(load)} if load else {}),
    }


def _token_line(basis: Basis) -> str:
    reader, judge = basis.reader, basis.judge
    ratio = (
        f"{reader.chars_per_token:g} characters for each token, for every role"
        if reader.chars_per_token == judge.chars_per_token
        else f"{reader.chars_per_token:g} characters for each token for the reader and the "
        f"summarizer, {judge.chars_per_token:g} for the judge"
    )
    extras = []
    if reader.call_overhead or judge.call_overhead:
        extras.append(
            f"{reader.call_overhead} input tokens added to each call (judge {judge.call_overhead})"
        )
    if reader.thinking_share or judge.thinking_share:
        extras.append(
            f"thinking is {reader.thinking_share:g} of the output tokens "
            f"(judge {judge.thinking_share:g}), up to the output limit of the call"
        )
    return "  tokens: " + "; ".join([f"{ratio} ({basis.source})", *extras])


def format_estimate(
    items: Sequence[StageEstimate],
    prices: Prices,
    load: Mapping[str, float | int] | None = None,
    basis: Basis = Basis(),
) -> str:
    """One line for each stage: LLM calls, memory tool calls, token ranges and the cost range."""
    report = as_dict(items, prices, load=None, basis=basis)
    stages = report["stages"]
    width = max([8, *(len(name) + 1 for name in stages)])
    ranges = {
        key: [f"{row[key][0]:,} to {row[key][1]:,}" for row in stages.values()]
        for key in ("input_tokens", "output_tokens")
    }
    in_width, out_width = (max([26, *(len(r) + 2 for r in ranges[k])]) for k in ranges)
    lines = [
        "estimate (the token counts rest on the ratio under assumptions; the tokenizer of your "
        "model gives other numbers)",
        f"{'stage':<{width}}{'role':<12}{'llm calls':>16}{'memory calls':>14}"
        f"{'input tokens':>{in_width}}{'output tokens':>{out_width}}  cost",
    ]
    for (name, row), shown_in, shown_out in zip(
        stages.items(), ranges["input_tokens"], ranges["output_tokens"], strict=True
    ):
        cost = row["cost"]
        calls = row["llm_calls"]
        shown = (
            f"{calls:,}"
            if row["llm_calls_low"] == calls
            else f"{row['llm_calls_low']:,} to {calls:,}"
        )
        lines.append(
            f"{name:<{width}}{row['role'] or '-':<12}{shown:>16}{row['memory_calls']:>14,}"
            f"{shown_in:>{in_width}}{shown_out:>{out_width}}  "
            + ("-" if cost is None else f"{cost[0]:.2f} to {cost[1]:.2f}")
        )
    total = report["cost"]
    lines.append(
        "total cost: "
        + ("no price given for a role" if total is None else f"{total[0]:.2f} to {total[1]:.2f}")
    )
    lines.extend(
        f"  {role} cost: " + ("no price" if cost is None else f"{cost[0]:.2f} to {cost[1]:.2f}")
        for role, cost in report["cost_by_role"].items()
    )
    lines.extend(report["warnings"])
    if load:
        lines.extend(format_ingest_load(load))
    lines.extend(["assumptions:", _token_line(basis), *basis.notes, *ASSUMPTIONS])
    if any(item.role == "summarizer" for item in items):
        lines.extend(CONSOLIDATION_NOTES)
    return "\n".join(lines)
