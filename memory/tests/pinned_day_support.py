"""Keep the product and a test on one UTC day, so that midnight cannot split a day bucket.

The product reads the day for each spend bucket and count bucket. Midnight can fall between two
product reads, or between a product read and a read of the test. ``pinned_day`` gives all of them
one clock. That clock follows the real clock until midnight. Then it stays at the last instant of
the day on which the test starts. A product limit on this clock ends only if it ends before
midnight. The monotonic clock does not change.
"""

from __future__ import annotations

import importlib
import importlib.util
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from memtrunk_memory.repositories import attempt_fence
from memtrunk_memory.shared.platform import clock

# The test files in which two reads of the day must agree. Add each new file of this kind here. A
# file is of this kind also when only the product reads the day, two times or more.
PINNED_DAY_MODULES = frozenset({
    "test_adjudicator_charge_cancel.py",
    "test_cancelled_discard_charge.py",
    "test_claim_owner.py",
    "test_consolidation_lookahead.py",
    "test_consolidation_statement_timeout_pg.py",
    "test_digest_split_cap.py",
    "test_digest_split_cap_wait.py",
    "test_digest_summarizer_tail.py",
    "test_erase_during_model_call.py",
    "test_failed_digest_spend.py",
    "test_fallback_summarizer.py",
    "test_hook_project_fold.py",
    "test_local_consolidation.py",
    "test_local_service_launcher.py",
    "test_lookahead_early_call.py",
    "test_lookahead_known_facts.py",
    "test_mcp_and_hooks.py",
    "test_memory_dedup_adjudicator.py",
    "test_memory_dedup_sweep_cursor.py",
    "test_memory_dedup_sweep_report_reads.py",
    "test_memory_recall_stat.py",
    "test_mining_spend.py",
    "test_public_qa_consolidation.py",
})  # fmt: skip

# These files of the list above also compare the stamps of the digest queue with the day. For them
# the queue reads the pinned clock too.
PINNED_QUEUE_MODULES = frozenset({"test_digest_split_cap.py", "test_digest_split_cap_wait.py"})

# Each of these modules reads the day from its own ``datetime`` name.
_DATETIME_READERS = (
    "memtrunk_memory.hooks_cli",
    "memtrunk_memory.admin.mcp",
    "memtrunk_memory.ingestion.adjudicator",
    "memtrunk_memory.ingestion.consolidation",
    "memtrunk_memory.ingestion.dedup_sweep",
    "memtrunk_memory.ingestion.digest_charge",
    "memtrunk_memory.ingestion.mining_spend",
    "memtrunk_memory.ingestion.summarizer_resolution",
    "memtrunk_memory.repositories.recall_stat",
    "tests.dedup_sweep_support",
    "tests.test_consolidation_lookahead",
    "tests.test_failed_digest_spend",
    "tests.test_mining_spend",
)


def _pin_the_queue(monkeypatch: pytest.MonkeyPatch, test_module, day_clock) -> None:
    """Give the digest queue and the test module the stamps of *day_clock*."""

    def stamp(seconds: float = 0) -> str:
        moment = day_clock.now(UTC) + timedelta(seconds=seconds)
        return f"{moment:%Y-%m-%dT%H:%M:%S}.{moment.microsecond // 1000:03d}Z"

    jobs = importlib.import_module("memtrunk_memory.repositories.consolidation_jobs")
    consolidation = importlib.import_module("memtrunk_memory.ingestion.consolidation")
    monkeypatch.setattr(jobs, "clock", SimpleNamespace(now_iso=stamp, iso_after_seconds=stamp))
    monkeypatch.setattr(consolidation, "now_iso", stamp)
    monkeypatch.setattr(test_module, "now_iso", stamp)


@pytest.fixture
def pinned_day(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> str:
    """Give the product and the test a clock that stays on the day on which the test starts."""
    day = datetime.now(UTC).date()
    last = datetime.combine(day, datetime.max.time(), UTC)
    today, tomorrow = day.isoformat(), (day + timedelta(days=1)).isoformat()

    class DayClock(datetime):
        @classmethod
        def now(cls, tz=None):
            moment = min(datetime.now(UTC), last)
            return moment.astimezone(tz) if tz else moment.astimezone().replace(tzinfo=None)

    def now_iso() -> str:
        # Only the next day moves back, so a fake clock of a test passes through.
        stamp = clock.now_iso()
        return f"{today}T23:59:59.999Z" if stamp.startswith(tomorrow) else stamp

    def gmtime(seconds: float | None = None) -> time.struct_time:
        return time.gmtime(min(time.time(), last.timestamp()) if seconds is None else seconds)

    for name in _DATETIME_READERS:
        monkeypatch.setattr(importlib.import_module(name), "datetime", DayClock)
    if getattr(request.module, "datetime", None) is datetime:
        monkeypatch.setattr(request.module, "datetime", DayClock)
    if request.path.name in PINNED_QUEUE_MODULES:
        _pin_the_queue(monkeypatch, request.module, DayClock)
    # The attempt fence and the launcher do not read ``datetime`` for their day.
    fence_clock = SimpleNamespace(
        now_iso=now_iso, iso_after_seconds=lambda s: clock.iso_after_seconds(s)
    )
    monkeypatch.setattr(attempt_fence, "clock", fence_clock)
    # The PostgreSQL job of CI does not install the launcher. A test file that needs the launcher
    # skips there through its own ``importorskip``.
    if importlib.util.find_spec("memtrunk_launcher") is not None:
        launcher = importlib.import_module("memtrunk_launcher")
        monkeypatch.setattr(launcher, "time", SimpleNamespace(**{**vars(time), "gmtime": gmtime}))
    return today


@pytest.fixture(autouse=True)
def _pin_the_day_of_listed_modules(request: pytest.FixtureRequest) -> None:
    if request.path.name in PINNED_DAY_MODULES:
        request.getfixturevalue("pinned_day")
