"""The cost ledger of the DolphinBench runner: prices, a durable JSONL file and a hard ceiling.

Every HTTP attempt writes one row. The ledger flushes and fsyncs a row before the call returns, so
a kill loses no finished row. A new ``Ledger`` on the same file reads every row back, so the spent
total survives a restart. A damaged row or a cut last line stops the open with an error. The
ledger never repairs a row.

Before each call the caller reserves the worst-case cost. The ledger raises ``BudgetExceeded``
before the request when the spent total, the reservations in flight and the new reservation pass
the ceiling.

A row has one of three bases. ``usage`` means the reply held usage and the cost follows the usage.
``worst_case`` means the call may have been billed but returned no usage, for example a timeout
after the request left, a reply that cannot be decoded or a 5xx status. Its cost is the reserved
worst case. ``error`` means a definite refusal, such as a 4xx status or a connection that never
opened, and costs nothing.

Known gaps. A kill between a response and its ledger row can lose that one call. A cut last line
stops the open, and a resume then needs a manual repair of the file.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Final, Self

try:
    import fcntl
except ImportError:  # no POSIX file locks on this platform: the lock is skipped
    fcntl = None  # type: ignore[assignment]

NANO: Final = 1_000_000_000
BASIS_USAGE: Final = "usage"
BASIS_WORST_CASE: Final = "worst_case"
BASIS_ERROR: Final = "error"
BASES: Final = (BASIS_USAGE, BASIS_WORST_CASE, BASIS_ERROR)
ROLES: Final = ("agent", "summarizer")


class LedgerError(Exception):
    """The ledger cannot be used. The message is safe to print.

    *partial* stays None here. A caller that holds a conversation can set it, so the evidence of
    a stop is not lost.
    """

    partial: Any = None


class UnknownModel(LedgerError):
    """The price table has no row for this model. The ledger never guesses a price."""


class BudgetExceeded(LedgerError):
    """A call would pass the hard ceiling. The request was not sent."""


@dataclass(frozen=True, slots=True)
class Price:
    """Nano USD for each token. The long tier multiplies every rate for the whole request."""

    input: int
    output: int
    cache_read: int
    cache_write: int
    long_multiplier: int = 5
    long_prompt_tokens: int = 100_000


# Haiku 5.5: 0.10 USD input and 0.50 USD output for each million tokens up to 100,000 prompt
# tokens, 0.50 and 2.50 above. The claude-api skill table cached on 2026-11-03 gave these figures
# and nobody has checked them against the provider price page. The cache prices are not verified
# either, so the table never undercounts: a cache read costs the full input price and a cache
# write costs 1.25 times the input price.
PRICES: Final = {"claude-haiku-5-5": Price(input=100, output=500, cache_read=100, cache_write=125)}


@dataclass(frozen=True, slots=True)
class Buckets:
    """The token counts of one reply. Cache tokens are not part of ``input``."""

    input: int
    output: int
    cache_read: int = 0
    cache_write: int = 0

    @property
    def prompt(self) -> int:
        return self.input + self.cache_read + self.cache_write


@dataclass(frozen=True, slots=True)
class CallIds:
    phase: str
    persona: str
    interaction: str


@dataclass(frozen=True, slots=True)
class Hold:
    """A reservation of the worst-case cost of one attempt."""

    model: str
    nano: int


@dataclass(frozen=True, slots=True)
class Reconciliation:
    """A comparison with a second ledger. A positive difference means this ledger is higher."""

    ledger_usd: float
    other_usd: float
    difference_usd: float
    tolerance_usd: float
    ledger_rows: int
    other_rows: int
    ok: bool


def price_of(model: str) -> Price:
    if (price := PRICES.get(model)) is None:
        raise UnknownModel(f"the price table has no row for the model {model!r}")
    return price


def cost_nano(model: str, buckets: Buckets) -> int:
    """The cost of one reply in nano USD."""
    price = price_of(model)
    scale = price.long_multiplier if buckets.prompt > price.long_prompt_tokens else 1
    return scale * (
        buckets.input * price.input
        + buckets.cache_read * price.cache_read
        + buckets.cache_write * price.cache_write
        + buckets.output * price.output
    )


def worst_case_nano(model: str, prompt_tokens: int, max_tokens: int) -> int:
    """The most one call can cost: every prompt token at the highest input rate, full output."""
    price = price_of(model)
    scale = price.long_multiplier if prompt_tokens > price.long_prompt_tokens else 1
    rate = max(price.input, price.cache_read, price.cache_write)
    return scale * (prompt_tokens * rate + max_tokens * price.output)


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def parse_usage(raw: Any) -> Buckets | None:
    """The token counts of a messages reply, or None when a count is missing or not valid."""
    if not isinstance(raw, Mapping):
        return None
    counts = (
        _count(raw.get("input_tokens")),
        _count(raw.get("output_tokens")),
        _count(0 if (read := raw.get("cache_read_input_tokens")) is None else read),
        _count(0 if (made := raw.get("cache_creation_input_tokens")) is None else made),
    )
    if any(count is None for count in counts):
        return None
    return Buckets(*counts)  # type: ignore[arg-type]


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Every row of a JSONL ledger. Raise LedgerError at the first damaged row."""
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    if lines[-1]:
        raise LedgerError(
            f"{path.name} line {len(lines)}: the last line has no newline (a cut write)"
        )
    rows: list[dict[str, Any]] = []
    for number, raw in enumerate(lines[:-1], 1):
        try:
            row = json.loads(raw)
        except ValueError:
            raise LedgerError(f"{path.name} line {number}: the line is not valid JSON") from None
        if not isinstance(row, dict):
            raise LedgerError(f"{path.name} line {number}: a row must be a JSON object")
        rows.append(row)
    return rows


def _build_row(
    ids: CallIds,
    *,
    model: str,
    attempt: int,
    role: str,
    status: int | None,
    basis: str,
    ms: float,
    cost: int,
    usage: Buckets | None,
    error: str | None,
) -> dict[str, Any]:
    return {
        "t": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "phase": ids.phase,
        "persona": ids.persona,
        "interaction": ids.interaction,
        "attempt": attempt,
        "model": model,
        "role": role,
        "status": status,
        "input": usage.input if usage else 0,
        "output": usage.output if usage else 0,
        "cache_read": usage.cache_read if usage else 0,
        "cache_write": usage.cache_write if usage else 0,
        "cost_nano": cost,
        "cost_usd": cost / NANO,
        "basis": basis,
        "ms": ms,
        "error": error,
    }


def append_worst_case(
    path: Path,
    ids: CallIds,
    *,
    model: str,
    prompt_tokens: int,
    max_tokens: int,
    error: str = "interrupted",
) -> dict[str, Any]:
    """Append one worst-case row for a call whose reply was never recorded, and return it.

    A kill can come after the request left and before the row of its reply. The call may have been
    billed, so the row costs the worst case for one call. The function takes the exclusive file
    lock without waiting and fsyncs the row. It raises LedgerError when another process holds the
    ledger or when the file is damaged. The attempt number is one above the highest one that the
    ledger holds for the same interaction.
    """
    cost = worst_case_nano(model, prompt_tokens, max_tokens)
    with open(path, "a", encoding="utf-8") as stream:
        if fcntl is not None:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise LedgerError("another process holds this ledger") from None
        seen = [
            row.get("attempt", 0)
            for row in read_rows(path)
            if (row.get("phase"), row.get("persona"), row.get("interaction"))
            == (ids.phase, ids.persona, ids.interaction)
        ]
        row = _build_row(
            ids,
            model=model,
            attempt=max([a for a in seen if type(a) is int], default=0) + 1,
            role="agent",
            status=None,
            basis=BASIS_WORST_CASE,
            ms=0.0,
            cost=cost,
            usage=None,
            error=error,
        )
        stream.write(
            json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    return row


def _row_nano(row: Mapping[str, Any], where: str) -> int:
    if type(nano := row.get("cost_nano")) is int and nano >= 0:
        return nano
    usd = row.get("cost_usd")
    if type(usd) in (int, float) and math.isfinite(usd) and usd >= 0:
        return round(usd * NANO)
    raise LedgerError(f"{where}: a row has no valid cost_nano or cost_usd")


class Ledger:
    """One ledger file and its hard ceiling in USD. Opening it takes an exclusive file lock."""

    def __init__(self, path: Path, *, ceiling_usd: float) -> None:
        if not math.isfinite(ceiling_usd) or ceiling_usd <= 0:
            raise ValueError("ceiling_usd must be a number above 0")
        self.path = path
        self._ceiling = round(ceiling_usd * NANO)
        self._lock = threading.Lock()
        self._held = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file: IO[str] = open(path, "a", encoding="utf-8")  # noqa: SIM115 - open until close()
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    raise LedgerError("another process holds this ledger") from None
            self._nano: Counter[str] = Counter()
            self._rows = 0
            for number, row in enumerate(read_rows(path), 1):
                phase = row.get("phase")
                if not isinstance(phase, str):
                    raise LedgerError(f"{path.name} row {number}: a row needs a string phase")
                self._nano[phase] += _row_nano(row, f"{path.name} row {number}")
                self._rows += 1
        except LedgerError:
            self._file.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._file.close()

    def total_cost_usd(self, phase: str | None = None) -> float:
        """The spent cost of one phase, or of every phase when *phase* is None."""
        with self._lock:
            return self._spent(phase) / NANO

    def _spent(self, phase: str | None) -> int:
        return sum(self._nano.values()) if phase is None else self._nano[phase]

    def rows(self) -> list[dict[str, Any]]:
        """Every row on disk."""
        return read_rows(self.path)

    @contextmanager
    def reserve(self, *, model: str, prompt_tokens: int, max_tokens: int) -> Iterator[Hold]:
        """Hold the worst-case cost of one attempt. Raise BudgetExceeded before the request."""
        need = worst_case_nano(model, prompt_tokens, max_tokens)
        with self._lock:
            spent = self._spent(None)
            if spent + self._held + need > self._ceiling:
                raise BudgetExceeded(
                    f"the ceiling of {self._ceiling / NANO:.4f} USD would pass: spent "
                    f"{spent / NANO:.4f}, in flight {self._held / NANO:.4f}, this call needs "
                    f"up to {need / NANO:.4f}"
                )
            self._held += need
        try:
            yield Hold(model, need)
        finally:
            with self._lock:
                self._held -= need

    def record(
        self,
        ids: CallIds,
        *,
        hold: Hold,
        attempt: int,
        role: str,
        status: int | None,
        basis: str,
        ms: float,
        usage: Buckets | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        """Append one row and return it. The cost follows the basis."""
        if role not in ROLES:
            raise ValueError(f"role must be one of: {', '.join(ROLES)}")
        if basis not in BASES:
            raise ValueError(f"basis must be one of: {', '.join(BASES)}")
        if basis == BASIS_USAGE:
            if usage is None:
                raise ValueError("a usage row needs the usage of the reply")
            cost = cost_nano(hold.model, usage)
        else:
            cost = hold.nano if basis == BASIS_WORST_CASE else 0
        row = _build_row(
            ids,
            model=hold.model,
            attempt=attempt,
            role=role,
            status=status,
            basis=basis,
            ms=ms,
            cost=cost,
            usage=usage,
            error=error,
        )
        line = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            self._file.write(line)
            self._file.flush()
            os.fsync(self._file.fileno())
            self._nano[ids.phase] += cost
            self._rows += 1
        return row

    def reconcile(
        self, other_rows: Iterable[Mapping[str, Any]], *, tolerance_usd: float
    ) -> Reconciliation:
        """Compare the total of this ledger with the rows of a second ledger.

        The second ledger is any JSONL ledger with ``cost_nano`` or ``cost_usd`` in each row.
        """
        others = list(other_rows)
        other = sum(_row_nano(row, f"other ledger row {n}") for n, row in enumerate(others, 1))
        with self._lock:
            mine, count = self._spent(None), self._rows
        return Reconciliation(
            ledger_usd=mine / NANO,
            other_usd=other / NANO,
            difference_usd=(mine - other) / NANO,
            tolerance_usd=tolerance_usd,
            ledger_rows=count,
            other_rows=len(others),
            ok=abs(mine - other) <= round(tolerance_usd * NANO),
        )
